from spatial_sync.config import resolve_config
import json

import pandas as pd
import pytest

from spatial_sync.phase1 import CENTERS, NORMALS, _targets, conditions, finalize_phase1, pilot_point_budgets, run_phase1
from spatial_sync.simulation import simulate_dataset


def test_phase1_matrix_and_diameter_conversion():
    cfg = resolve_config('configs/experiments/geometry_screening_phase1.yaml')
    spec = cfg['experiment']['phase1_geometry']
    assert spec['counts'] == list(range(3, 13))
    assert spec['sizes_m'] == [0.25, .5, .75, 1., 1.25, 1.5, 1.75, 2.]
    # 3 type + 20 count + 16 size conditions, each in two fair modes.
    assert len(conditions(spec)) == 78
    assert spec['equal_valid_points']['strategy'] == 'group_adaptive'
    scene = _targets('sphere_only', 6, 1.0)
    assert {x['radius_m'] for x in scene['spheres']} == {0.5}


def test_phase1_nested_layout_and_shared_centers():
    assert len(CENTERS) == len(NORMALS) == 12
    assert _targets('plane_only', 6, 1.0)['planes'][0]['center_m'] == _targets('sphere_only', 6, 1.0)['spheres'][0]['center_m']
    assert len(_targets('plane_only', 3, 1.0)['planes']) == 3
    assert len(_targets('plane_only', 12, 1.0)['planes']) == 12


def test_phase1_single_condition_bilingual_outputs(tmp_path):
    cfg = resolve_config('configs/experiments/geometry_screening_phase1.yaml')
    cfg['experiment']['phase1_geometry']['counts'] = [3]
    cfg['experiment']['phase1_geometry']['comparison_modes'] = ['same_scans']
    output = run_phase1(cfg, selected='count', trials=1, run_dir=tmp_path / 'phase1')
    assert (output / 'raw_trials.csv').exists()
    assert (output / 'geometry_screening_phase1_zh.md').exists()
    assert (output / 'figures' / 'rotation_error_deg_same_scans_en.png').exists()


def _small_config():
    cfg = resolve_config('configs/experiments/geometry_screening_phase1.yaml')
    cfg['experiment']['phase1_geometry']['counts'] = [3]
    cfg['experiment']['phase1_geometry']['comparison_modes'] = ['same_scans']
    cfg['experiment']['phase1_geometry']['target_types'] = ['plane_only']
    return cfg


def test_phase1_checkpoints_resume_and_finalize(tmp_path):
    root = tmp_path / 'checkpoint'
    cfg = _small_config()
    with pytest.raises(KeyboardInterrupt):
        run_phase1(cfg, selected='type', trials=2, run_dir=root, finalize=False, stop_after=1)
    raw = pd.read_csv(root / 'raw_trials.csv')
    assert len(raw) == 1
    assert json.loads((root / 'progress.json').read_text(encoding='utf-8'))['status'] == 'interrupted'
    run_phase1(cfg, selected='type', trials=2, run_dir=root, resume=True)
    raw = pd.read_csv(root / 'raw_trials.csv')
    assert len(raw) == 2
    assert not raw.duplicated(['experiment', 'level', 'comparison_mode', 'trial']).any()
    assert json.loads((root / 'progress.json').read_text(encoding='utf-8'))['status'] == 'completed'
    assert finalize_phase1(root).exists()


def test_adaptive_budget_is_fixed_within_a_group_and_excludes_unobservable():
    cfg = _small_config()
    cfg['experiment']['phase1_geometry']['comparison_modes'] = ['equal_valid_points']
    cfg['experiment']['phase1_geometry']['equal_valid_points']['pilot_trials'] = 1
    budgets, audit = pilot_point_budgets(cfg, conditions(cfg['experiment']['phase1_geometry'], 'count'))
    assert audit['selected_group_budget'].notna().all()
    for (_experiment, _group), info in budgets.items():
        assert info['budget'] % 5 == 0
        assert info['minimum_solver_points'] == cfg['dataset']['min_valid_points']
