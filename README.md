# LiDAR-INS空间外参标定仿真项目

本项目使用 Python 实现 LiDAR-INS 六自由度空间外参标定仿真，自动运行多组变参数 Monte Carlo 实验，并输出逐次 CSV、统计 CSV、PNG 图和中文 Markdown 报告。

## 安装

```bash
uv sync
```

或：

```bash
pip install -e .
```

## 运行

快速检查：

```bash
python -m lidar_ins_calib.cli run --profile smoke
```

标准实验：

```bash
python -m lidar_ins_calib.cli run --profile standard
```

单独运行时间偏差实验：

```bash
python -m lidar_ins_calib.cli experiment --name time_offset --profile standard
```

单独运行标定场几何扩展实验：

```bash
python -m lidar_ins_calib.cli experiment --name plane_geometry --profile smoke
python -m lidar_ins_calib.cli experiment --name sphere_geometry --profile smoke
python -m lidar_ins_calib.cli experiment --name geometry_family --profile smoke
```

根据已有 CSV 重新绘图：

```bash
python -m lidar_ins_calib.cli plot --input outputs/latest/data/trials.csv
```

生成误差-噪声箱线图与三轴折线图：

```bash
python -m lidar_ins_calib.cli noise-plots --input outputs/latest/data/trials.csv
```

根据已有结果重新生成报告：

```bash
python -m lidar_ins_calib.cli report --input outputs/latest/data
```

## 输出

每次完整运行会生成 `outputs/<时间戳配置名>/`，并复制到稳定入口 `outputs/latest/`。主要文件包括：

- `outputs/latest/data/trials.csv`
- `outputs/latest/data/summary.csv`
- `outputs/latest/figures/*.png`
- `outputs/latest/report.md`
- `outputs/latest/config.yaml`
- `outputs/latest/metadata.json`
- `outputs/latest/failures.csv`

## 测试

```bash
pytest
```

测试覆盖坐标变换、随机种子可复现、理想条件外参恢复、实验数量、CSV 有效性、图片与报告生成，以及新增几何场景、等总点数采样、配对 Monte Carlo 种子和退化记录。
