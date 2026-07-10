"""Automatic Chinese Markdown report generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lidar_ins_calib.scene import GEOMETRY_FAMILY_SCENES, PLANE_GEOMETRY_SCENES, SPHERE_GEOMETRY_SCENES


def _infer_root(input_path: Path) -> Path:
    if input_path.is_dir() and input_path.name == "data":
        return input_path.parent
    if input_path.is_dir():
        return input_path
    return input_path.parent.parent if input_path.name.endswith(".csv") else input_path.parent


def _fmt(value: float, digits: int = 4) -> str:
    if not np.isfinite(value):
        return "不可用"
    return f"{value:.{digits}g}"


def _row(summary: pd.DataFrame, experiment: str, level: object | None = None) -> pd.Series | None:
    data = summary.loc[summary["experiment"] == experiment].copy()
    if data.empty:
        return None
    if level is None:
        return data.iloc[0]
    level_text = str(level)
    matched = data.loc[data["level"].astype(str) == level_text]
    if matched.empty:
        numeric = pd.to_numeric(data["level"], errors="coerce")
        try:
            matched = data.loc[np.isclose(numeric, float(level))]
        except (TypeError, ValueError):
            matched = data.iloc[0:0]
    return matched.iloc[0] if not matched.empty else None


def _best_worst(summary: pd.DataFrame, experiment: str, metric: str) -> tuple[pd.Series | None, pd.Series | None]:
    data = summary.loc[summary["experiment"] == experiment].copy()
    if data.empty:
        return None, None
    return data.loc[data[metric].idxmin()], data.loc[data[metric].idxmax()]


def _ordered(summary: pd.DataFrame, experiment: str, order: tuple[str, ...]) -> pd.DataFrame:
    data = summary.loc[summary["experiment"] == experiment].copy()
    if data.empty:
        return data
    data["level"] = data["level"].astype(str)
    rank = {level: index for index, level in enumerate(order)}
    data["order"] = data["level"].map(rank)
    return data.loc[data["order"].notna()].sort_values("order")


def _family_name(scene: str) -> str:
    if scene.startswith("plane_"):
        return "纯平面"
    if scene.startswith("sphere_"):
        return "纯球靶"
    return "混合目标"


def _change_text(start: pd.Series | None, end: pd.Series | None, label: str) -> str:
    if start is None or end is None:
        return f"{label}：数据不足，无法计算变化。"
    rot0 = float(start["rotation_error_mean_deg"])
    rot1 = float(end["rotation_error_mean_deg"])
    trans0 = float(start["translation_error_mean_mm"])
    trans1 = float(end["translation_error_mean_mm"])
    rot_delta = (rot1 - rot0) / rot0 * 100.0 if rot0 > 0 else np.nan
    trans_delta = (trans1 - trans0) / trans0 * 100.0 if trans0 > 0 else np.nan
    return (
        f"{label}：旋转误差均值由 {_fmt(rot0)} deg 变为 {_fmt(rot1)} deg，变化 {_fmt(rot_delta)}%；"
        f"平移误差均值由 {_fmt(trans0)} mm 变为 {_fmt(trans1)} mm，变化 {_fmt(trans_delta)}%。"
    )


def _stable_sphere_text(sphere_data: pd.DataFrame) -> str:
    if sphere_data.empty:
        return "纯球靶实验数据缺失，无法判断稳定可观测所需球靶数量。"
    stable = sphere_data.loc[
        (sphere_data["success_rate"] >= 0.8)
        & (sphere_data["degenerate_rate"] <= 0.2)
        & (sphere_data["full_rank_rate"] >= 0.8)
    ]
    if stable.empty:
        return (
            "在本次运行的纯球靶场景中，尚未出现同时满足综合成功率不低于 80%、退化率不高于 20%、"
            "雅可比满秩比例不低于 80% 的场景。"
        )
    first = stable.iloc[0]
    return (
        f"纯球靶场景中，最先达到上述稳定可观测判据的是 `{first['level']}`："
        f"综合成功率 {_fmt(first['success_rate'] * 100)}%，退化率 {_fmt(first['degenerate_rate'] * 100)}%，"
        f"满秩比例 {_fmt(first['full_rank_rate'] * 100)}%。"
    )


def _best_family_text(family_data: pd.DataFrame) -> tuple[str, pd.Series | None]:
    if family_data.empty:
        return "几何族对比实验数据缺失，无法比较纯平面、纯球靶和混合目标。", None
    data = family_data.copy()
    rot_scale = max(float(data["rotation_error_mean_deg"].median()), 1.0e-12)
    trans_scale = max(float(data["translation_error_mean_mm"].median()), 1.0e-12)
    data["score"] = (
        (1.0 - data["success_rate"]) * 100.0
        + data["degenerate_rate"] * 100.0
        + (1.0 - data["full_rank_rate"]) * 50.0
        + data["rotation_error_mean_deg"] / rot_scale
        + data["translation_error_mean_mm"] / trans_scale
    )
    best = data.loc[data["score"].idxmin()]
    parts = []
    for family in ("纯平面", "纯球靶", "混合目标"):
        family_rows = data.loc[data["level"].map(_family_name) == family]
        if family_rows.empty:
            continue
        row = family_rows.loc[family_rows["score"].idxmin()]
        parts.append(
            f"{family}最佳为 `{row['level']}`，旋转 {_fmt(row['rotation_error_mean_deg'])} deg，"
            f"平移 {_fmt(row['translation_error_mean_mm'])} mm，退化率 {_fmt(row['degenerate_rate'] * 100)}%"
        )
    return (
        "；".join(parts)
        + f"。综合稳定性、满秩比例和误差后，本次几何族最佳为 `{best['level']}`。"
    ), best


def _diminishing_return_text(data: pd.DataFrame, label: str) -> str:
    if len(data) < 2:
        return f"{label}：数据不足，无法判断收益递减。"
    notes = []
    prev = data.iloc[0]
    for _, row in data.iloc[1:].iterrows():
        rot0 = float(prev["rotation_error_mean_deg"])
        rot1 = float(row["rotation_error_mean_deg"])
        trans0 = float(prev["translation_error_mean_mm"])
        trans1 = float(row["translation_error_mean_mm"])
        rot_gain = (rot0 - rot1) / rot0 * 100.0 if rot0 > 0 else np.nan
        trans_gain = (trans0 - trans1) / trans0 * 100.0 if trans0 > 0 else np.nan
        if np.isfinite(rot_gain) and np.isfinite(trans_gain) and rot_gain < 10.0 and trans_gain < 10.0:
            notes.append(f"`{prev['level']}` 到 `{row['level']}`")
        prev = row
    if not notes:
        return f"{label}：相邻场景未同时出现旋转和平移误差改善均低于 10% 的明确收益递减段。"
    return f"{label}：{', '.join(notes)} 的旋转和平移误差改善均低于 10%，可视为本次运行中的可能收益递减段。"


def _geometry_extension_section(summary: pd.DataFrame, trials: pd.DataFrame) -> list[str]:
    plane_data = _ordered(summary, "plane_geometry", PLANE_GEOMETRY_SCENES)
    sphere_data = _ordered(summary, "sphere_geometry", SPHERE_GEOMETRY_SCENES)
    family_data = _ordered(summary, "geometry_family", GEOMETRY_FAMILY_SCENES)
    frames = [frame for frame in [plane_data, sphere_data, family_data] if not frame.empty]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    lines = ["## 12. 标定场几何结构扩展实验", ""]
    if combined.empty:
        lines.extend(
            [
                "本次运行未包含新增几何实验数据。",
                "",
                "![平面数量与精度](figures/11_plane_geometry_accuracy.png)",
                "",
                "![球靶数量与精度](figures/12_sphere_geometry_accuracy.png)",
                "",
            ]
        )
        return lines

    lines.extend(
        [
            "新增几何实验使用固定每帧总观测点数和配对 Monte Carlo 种子，以隔离几何结构影响。优化器返回 success 不直接等同于有效标定，以下结论同时引用误差、退化率、雅可比秩、条件数和最小奇异值。",
            "",
            "| 实验 | 场景 | 平面数 | 独立法向 | 球靶数 | 目标数 | 每帧点数 | 成功率 | 退化率 | 秩中位数 | 条件数中位数 | 最小奇异值中位数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in combined.itertuples():
        lines.append(
            f"| {row.experiment} | `{row.level}` | {int(row.plane_count)} | {int(row.unique_plane_normal_count)} | "
            f"{int(row.sphere_count)} | {int(row.target_count)} | {int(row.points_per_frame)} | "
            f"{_fmt(row.success_rate * 100)}% | {_fmt(row.degenerate_rate * 100)}% | {_fmt(row.jacobian_rank_median)} | "
            f"{_fmt(row.condition_number_median)} | {_fmt(row.min_singular_value_median)} |"
        )
    lines.append("")

    p1 = _row(summary, "plane_geometry", "plane_1_front")
    p3 = _row(summary, "plane_geometry", "plane_3_orthogonal")
    p6 = _row(summary, "plane_geometry", "plane_6_room")
    p8 = _row(summary, "plane_geometry", "plane_8_diverse")
    lines.append(_change_text(p1, p3, "从单平面增加到三个独立正交法向"))
    lines.append(_change_text(p3, p6, "在三个正交平面基础上继续加入平行房间平面"))
    lines.append(_change_text(p6, p8, "在六平面房间基础上加入两个倾斜平面"))
    lines.append(_stable_sphere_text(sphere_data))
    best_text, best = _best_family_text(family_data)
    lines.append(best_text)

    baseline = _row(summary, "geometry_family", "plane_3_orthogonal")
    if baseline is None:
        baseline = p3
    if best is not None and baseline is not None:
        rot_base = float(baseline["rotation_error_mean_deg"])
        trans_base = float(baseline["translation_error_mean_mm"])
        rot_gain = (rot_base - float(best["rotation_error_mean_deg"])) / rot_base * 100.0 if rot_base > 0 else np.nan
        trans_gain = (trans_base - float(best["translation_error_mean_mm"])) / trans_base * 100.0 if trans_base > 0 else np.nan
        lines.append(
            f"最佳场景 `{best['level']}` 相对三正交平面基准的旋转误差改善 {_fmt(rot_gain)}%，"
            f"平移误差改善 {_fmt(trans_gain)}%。"
        )

    lines.append(_diminishing_return_text(plane_data, "平面数量实验"))
    lines.append(_diminishing_return_text(sphere_data, "球靶数量实验"))
    if not family_data.empty:
        runtime_best = family_data.loc[family_data["runtime_mean_s"].idxmin()]
        accuracy_best = family_data.loc[family_data["translation_error_mean_mm"].idxmin()]
        lines.append(
            f"计算量权衡方面，`{runtime_best['level']}` 平均运行时间最低，为 {_fmt(runtime_best['runtime_mean_s'])} s；"
            f"平移误差均值最低的是 `{accuracy_best['level']}`，为 {_fmt(accuracy_best['translation_error_mean_mm'])} mm。"
        )
    lines.extend(
        [
            "",
            "![平面数量与精度](figures/11_plane_geometry_accuracy.png)",
            "",
            "![球靶数量与精度](figures/12_sphere_geometry_accuracy.png)",
            "",
            "![几何结构可观测性](figures/13_geometry_observability.png)",
            "",
            "![三类目标场景综合对比](figures/14_geometry_family_comparison.png)",
            "",
            "![场景几何示意图](figures/15_geometry_scene_layouts.png)",
            "",
            "![分量误差图](figures/16_geometry_component_errors.png)",
            "",
            "箱线图使用 `geometry_family` 的逐次 Monte Carlo 试验数据，而不是分组均值；箱体表示四分位区间，中线表示中位数，须线和异常值共同反映结果离散性和稳定性。",
            "",
            "### 不同场景旋转误差分布",
            "",
            "![不同场景旋转误差箱线图](figures/17_geometry_rotation_error_boxplot.png)",
            "",
            "### 不同场景平移误差分布",
            "",
            "![不同场景平移误差箱线图](figures/18_geometry_translation_error_boxplot.png)",
            "",
            "本扩展实验的局限性包括：当前仍使用已知目标关联；球靶点采用理想球面采样；暂未模拟遮挡、可见半球、反射率和目标提取误差；本实验主要分析理想数据关联条件下的几何可观测性；固定总点数实验用于隔离几何结构影响，不完全等同于真实场景中目标越多、点数也越多的情况。",
            "",
        ]
    )
    _ = trials  # keep the signature ready for future paired-statistical text.
    return lines


def _time_threshold(summary: pd.DataFrame) -> str:
    data = summary.loc[summary["experiment"] == "time_offset"].copy()
    if data.empty:
        return "时间偏差实验数据缺失，无法判断阈值。"
    data["level_numeric"] = pd.to_numeric(data["level"], errors="coerce").abs()
    zero = _row(summary, "time_offset", 0)
    if zero is None:
        return "未找到 0 ms 基准时间偏差。"
    baseline = float(zero["translation_error_mean_mm"])
    threshold = max(baseline * 2.0, baseline + 1.0)
    changed = data.loc[data["translation_error_mean_mm"] >= threshold].sort_values("level_numeric")
    if changed.empty:
        return f"在最大 {data['level_numeric'].max():.3g} ms 时间偏差范围内，杆臂误差均值尚未达到 0 ms 基准的两倍或增加 1 mm。"
    first = changed.iloc[0]
    return (
        f"当时间偏差绝对值达到约 {first['level_numeric']:.3g} ms 时，杆臂误差均值达到 "
        f"{first['translation_error_mean_mm']:.4g} mm，已明显高于 0 ms 基准 {baseline:.4g} mm。"
    )


def generate_report(input_path: str | Path) -> Path:
    """Generate outputs/<run>/report.md from CSV results."""

    root = _infer_root(Path(input_path))
    trials = pd.read_csv(root / "data" / "trials.csv")
    summary = pd.read_csv(root / "data" / "summary.csv")

    ideal = _row(summary, "ideal")
    lidar20 = _row(summary, "lidar_range_noise", 20)
    att010 = _row(summary, "ins_attitude_noise", 0.1)
    pos100 = _row(summary, "ins_position_noise", 100)
    motion_best, motion_worst = _best_worst(summary, "motion_excitation", "translation_error_mean_mm")
    scene_best, scene_worst = _best_worst(summary, "scene_geometry", "condition_number_median")
    single_plane = _row(summary, "scene_geometry", "single_plane")
    strong = _row(summary, "motion_excitation", "strong_6dof")
    sea = _row(summary, "motion_excitation", "sea_state_2")

    lines = [
        "# LiDAR-INS空间外参标定仿真报告",
        "",
        "## 1. 仿真目的",
        "",
        "本仿真用于评估 LiDAR 测距噪声、INS 姿态噪声、INS 位置噪声、运动激励、标定场几何结构以及 LiDAR-INS 时间偏差对六自由度空间外参估计精度和可观测性的影响。所有结论均由本次运行生成的 CSV 结果自动统计得到。",
        "",
        "## 2. 坐标系与外参定义",
        "",
        "采用世界坐标系 W、INS 坐标系 I 和 LiDAR 坐标系 L。外参为 LiDAR 到 INS 的主动旋转 `R_IL` 和杆臂 `t_IL`，列向量约定为 `p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI`。内部优化变量为三维旋转向量和三维杆臂，不直接优化欧拉角。",
        "",
        "## 3. 场景与轨迹设置",
        "",
        "场景包含单平面、两个正交平面、三个正交平面以及多平面球靶组合。轨迹包含静止、纯平移、单轴旋转、三轴旋转、强六自由度运动和接近海况二级的弱六自由度运动。INS 真值采样为 200 Hz，LiDAR 帧率为 20 Hz。",
        "",
        "![场景与轨迹](figures/01_scene_and_trajectory.png)",
        "",
        "## 4. 标定方法",
        "",
        "每个 LiDAR 点保留已知平面或球靶关联。优化器使用 `scipy.optimize.least_squares` 最小化点到平面残差和球靶径向残差，并在最终雅可比上计算秩、奇异值、信息矩阵特征值、条件数和参数相关系数。",
        "",
        "## 5. 实验参数",
        "",
        f"本次运行共完成 {len(trials)} 次试验，统计分组 {len(summary)} 个。成功率按优化器成功且可观测性未标记退化共同判断。",
        "",
        "## 6. 理想正确性验证",
        "",
    ]

    if ideal is not None:
        lines.append(
            f"理想条件下旋转误差均值为 {_fmt(ideal['rotation_error_mean_deg'], 6)} deg，杆臂误差均值为 "
            f"{_fmt(ideal['translation_error_mean_mm'], 6)} mm，点到目标残差 RMSE 均值为 {_fmt(ideal['rmse_mean_mm'], 6)} mm，"
            f"成功率为 {_fmt(ideal['success_rate'] * 100, 4)}%。"
        )
    else:
        lines.append("理想实验数据缺失。")
    lines.extend(["", "![理想收敛](figures/02_ideal_convergence.png)", ""])

    lines.extend(["## 7. LiDAR噪声影响", ""])
    if lidar20 is not None:
        lines.append(
            f"在 20 mm 测距噪声下，旋转误差均值为 {_fmt(lidar20['rotation_error_mean_deg'])} deg，"
            f"杆臂误差均值为 {_fmt(lidar20['translation_error_mean_mm'])} mm，杆臂误差 95% 分位数为 "
            f"{_fmt(lidar20['translation_error_p95_mm'])} mm。"
        )
    lines.extend(["", "![LiDAR测距噪声](figures/03_lidar_range_noise.png)", ""])

    lines.extend(["## 8. INS姿态噪声影响", ""])
    if att010 is not None:
        lines.append(
            f"在 0.10 deg INS 姿态噪声下，旋转误差均值为 {_fmt(att010['rotation_error_mean_deg'])} deg，"
            f"标准差为 {_fmt(att010['rotation_error_std_deg'])} deg，杆臂误差 95% 分位数为 {_fmt(att010['translation_error_p95_mm'])} mm。"
        )
    lines.extend(["", "![INS姿态噪声](figures/04_ins_attitude_noise.png)", ""])

    lines.extend(["## 9. INS位置噪声影响", ""])
    if pos100 is not None:
        lines.append(
            f"在 100 mm INS 位置噪声下，杆臂误差均值为 {_fmt(pos100['translation_error_mean_mm'])} mm，"
            f"中位数为 {_fmt(pos100['translation_error_median_mm'])} mm，95% 分位数为 {_fmt(pos100['translation_error_p95_mm'])} mm。"
        )
    lines.extend(["", "![INS位置噪声](figures/05_ins_position_noise.png)", ""])

    lines.extend(["## 10. 运动激励与可观测性", ""])
    if motion_best is not None and motion_worst is not None:
        lines.append(
            f"按杆臂误差均值排序，最佳运动为 `{motion_best['level']}`，均值 {_fmt(motion_best['translation_error_mean_mm'])} mm；"
            f"最差运动为 `{motion_worst['level']}`，均值 {_fmt(motion_worst['translation_error_mean_mm'])} mm。"
        )
    if strong is not None and sea is not None:
        lines.append(
            f"强六自由度轨迹杆臂误差均值为 {_fmt(strong['translation_error_mean_mm'])} mm，海况二级轨迹为 "
            f"{_fmt(sea['translation_error_mean_mm'])} mm；二者条件数中位数分别为 {_fmt(strong['condition_number_median'])} 和 "
            f"{_fmt(sea['condition_number_median'])}。"
        )
    lines.extend(
        [
            "",
            "![运动激励对比](figures/06_motion_excitation_comparison.png)",
            "",
            "![可观测性对比](figures/07_observability_comparison.png)",
            "",
        ]
    )

    lines.extend(["## 11. 标定场几何影响", ""])
    if scene_best is not None and scene_worst is not None:
        lines.append(
            f"按条件数中位数排序，几何条件最好的是 `{scene_best['level']}`，条件数中位数 {_fmt(scene_best['condition_number_median'])}；"
            f"最弱的是 `{scene_worst['level']}`，条件数中位数 {_fmt(scene_worst['condition_number_median'])}。"
        )
    if single_plane is not None:
        lines.append(
            f"单平面场景退化率为 {_fmt(single_plane['degenerate_rate'] * 100)}%，雅可比最小奇异值中位数为 "
            f"{_fmt(single_plane['min_singular_value_median'])}。"
        )
    lines.extend(["", "![参数相关性](figures/09_parameter_correlation.png)", ""])

    lines.extend(_geometry_extension_section(summary, trials))

    lines.extend(["## 13. 时间偏差与空间外参耦合", ""])
    lines.append(_time_threshold(summary))
    time_data = summary.loc[summary["experiment"] == "time_offset"].copy()
    if not time_data.empty:
        neg = time_data.loc[pd.to_numeric(time_data["level"], errors="coerce") < 0, "translation_error_mean_mm"].mean()
        pos = time_data.loc[pd.to_numeric(time_data["level"], errors="coerce") > 0, "translation_error_mean_mm"].mean()
        lines.append(f"负时间偏差平均杆臂误差为 {_fmt(neg)} mm，正时间偏差平均杆臂误差为 {_fmt(pos)} mm，可用于判断正负偏差是否近似对称。")
    lines.extend(["", "![时间偏差耦合](figures/08_time_offset_coupling.png)", ""])

    lines.extend(["## 13. 主要定量结论", ""])
    bullets = []
    if ideal is not None:
        bullets.append(f"理想条件旋转误差均值 {_fmt(ideal['rotation_error_mean_deg'], 6)} deg，杆臂误差均值 {_fmt(ideal['translation_error_mean_mm'], 6)} mm。")
    if lidar20 is not None:
        bullets.append(f"20 mm LiDAR 测距噪声下杆臂误差 95% 分位数 {_fmt(lidar20['translation_error_p95_mm'])} mm。")
    if motion_best is not None and motion_worst is not None:
        bullets.append(f"运动激励最佳/最差分别为 `{motion_best['level']}` / `{motion_worst['level']}`。")
    if single_plane is not None:
        bullets.append(f"单平面退化率 {_fmt(single_plane['degenerate_rate'] * 100)}%，说明仅看优化器 success 不足以判断有效标定。")
    for bullet in bullets:
        lines.append(f"- {bullet}")
    lines.extend(["", "![点云标定前后对比](figures/10_pointcloud_before_after.png)", ""])

    lines.extend(
        [
            "## 15. 仿真局限性",
            "",
            "第一版使用已知数据关联，没有混入 ICP 匹配误差；时间偏差只作为注入误差，没有联合估计时间偏差；传感器噪声为参数化模型，未覆盖所有真实 LiDAR 扫描模式、遮挡和反射率影响。几何扩展实验进一步使用理想球面采样和固定总点数设置，主要服务于理想数据关联条件下的可观测性分析。",
            "",
            "## 16. 后续真实实验建议",
            "",
            "建议在真实系统中优先保证多方向旋转激励和多几何结构标定场，采集时记录高精度时间同步信息，并在标定后同时检查残差、信息矩阵条件数、最小奇异值和参数相关性，而不是仅依赖优化器收敛标志。",
            "",
        ]
    )

    path = root / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
