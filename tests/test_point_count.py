import numpy as np

from spatial_sync.config import resolve_config
from spatial_sync.observability import analyze_observability
from spatial_sync.point_count import nested_stratified_indices, subset_dataset, targets_for_mode
from spatial_sync.simulation import simulate_dataset


def _full_dataset():
    cfg = resolve_config("configs/experiments/point_count_sensitivity_low_range.yaml")
    spec = cfg["experiment"]["point_count_sensitivity_low_range"]
    cfg["targets"] = targets_for_mode("plane", "minimal_point_limit", spec)
    cfg["dataset"]["retained_points"] = 0
    return cfg, simulate_dataset(cfg, cfg["seed"])


def test_nested_sampling_is_reproducible_balanced_and_nested():
    cfg, data = _full_dataset()
    ids = ["t1", "t2", "t3", "t4"]
    a, audit_a = nested_stratified_indices(data, 4, base_seed=cfg["seed"], trial=0, target_type="plane", mode="minimal_point_limit", active_ids=ids)
    b, audit_b = nested_stratified_indices(data, 12, base_seed=cfg["seed"], trial=0, target_type="plane", mode="minimal_point_limit", active_ids=ids)
    again, _ = nested_stratified_indices(data, 4, base_seed=cfg["seed"], trial=0, target_type="plane", mode="minimal_point_limit", active_ids=ids)
    assert np.array_equal(a, again)
    assert set(a).issubset(set(b))
    assert audit_a["observed_target_count"] == 4
    assert sum(audit_b["quotas"].values()) == 12
    assert subset_dataset(data, a).retained_point_count == 4


def test_raw_jacobian_rank_and_dimensions_are_recorded():
    cfg = resolve_config("configs/experiments/point_count_sensitivity_low_range.yaml")
    result = analyze_observability(np.zeros((4, 6)), cfg)
    assert result.jacobian_rows == 4 and result.jacobian_columns == 6
    assert result.rank == 0 and result.rank_threshold == cfg["observability"]["rank_tolerance"]
    assert result.degenerate
