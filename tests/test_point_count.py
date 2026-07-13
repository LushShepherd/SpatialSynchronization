import json

import numpy as np

from spatial_sync.config import resolve_config
from spatial_sync.point_count import nested_stratified_indices, subset_dataset, targets_for_layout
from spatial_sync.simulation import simulate_dataset


def _full_dataset(layout="minimal_layout"):
    cfg = resolve_config("configs/experiments/points_per_target_sensitivity.yaml")
    spec = cfg["experiment"]["points_per_target_sensitivity"]
    cfg["targets"] = targets_for_layout("plane", layout, spec)
    cfg["dataset"]["retained_points"] = 0
    return cfg, spec, simulate_dataset(cfg, cfg["seed"])


def test_four_targets_four_each_is_sixteen_and_nested():
    cfg, _, data = _full_dataset()
    ids = ["t1", "t2", "t3", "t4"]
    four, audit4 = nested_stratified_indices(data, 4, base_seed=cfg["seed"], trial=0, target_type="plane", layout_id="minimal_layout", active_ids=ids)
    five, audit5 = nested_stratified_indices(data, 5, base_seed=cfg["seed"], trial=0, target_type="plane", layout_id="minimal_layout", active_ids=ids)
    assert audit4["sampling_valid"] and audit4["total_points_actual"] == 16
    assert all(v == 4 for v in audit4["per_target_point_counts"].values())
    assert set(four).issubset(five) and len(five) == 20
    assert subset_dataset(data, four).retained_point_count == 16


def test_eight_targets_four_each_is_thirty_two():
    cfg, _, data = _full_dataset("full_layout")
    ids = [f"t{i}" for i in range(1, 9)]
    _, audit = nested_stratified_indices(data, 4, base_seed=cfg["seed"], trial=0, target_type="plane", layout_id="full_layout", active_ids=ids)
    assert audit["sampling_valid"] and audit["total_points_expected"] == audit["total_points_actual"] == 32
    assert all(v == 4 for v in audit["per_target_point_counts"].values())


def test_insufficient_target_never_borrows_from_another_target():
    cfg, _, data = _full_dataset()
    ids = ["t1", "t2", "t3", "t4"]
    # Request more than at least one target owns; no partial/global sample is allowed.
    _, audit = nested_stratified_indices(data, data.natural_hit_count + 1, base_seed=cfg["seed"], trial=0, target_type="plane", layout_id="minimal_layout", active_ids=ids)
    assert not audit["sampling_valid"]
    assert audit["total_points_actual"] == 0 and audit["insufficient_targets"]
    assert json.loads(json.dumps(audit["per_target_point_counts"])) == {tid: 0 for tid in ids}
