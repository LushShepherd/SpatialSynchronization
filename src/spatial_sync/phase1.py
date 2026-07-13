"""Reproducible first-stage calibration-field geometry screening."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd

from spatial_sync.config import create_run_directory, provenance, update_latest, write_json, write_yaml
from spatial_sync.experiments import _initial_extrinsic
from spatial_sync.metrics import summarize_trials, trial_metrics_row
from spatial_sync.observability import analyze_observability
from spatial_sync.optimizer import calibrate_extrinsic
from spatial_sync.simulation import simulate_dataset

# Deterministic maximin-like progressive order: first three span x/y/z normals.
CENTERS = [[8,-1.8,0.5],[7.2,1.8,2.4],[9,0,0.0],[7,-2.2,2.7],[9,2.2,2.7],[8,0,3.4],[6.8,0,1.3],[9.2,-2,1.4],[7.5,2.3,0.2],[8.7,-1.4,3.0],[6.9,1.3,3.1],[9.3,1.0,0.5]]
NORMALS = [[-1,0,0],[0,-1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,1]]

def _targets(kind: str, count: int, size: float) -> dict:
    planes=[]; spheres=[]
    for i,(center,normal) in enumerate(zip(CENTERS[:count], NORMALS[:count], strict=True)):
        if kind == 'sphere_only' or (kind == 'mixed_equal' and i >= count//2):
            spheres.append({'id':f't{i+1}','center_m':center,'radius_m':size/2})
        else:
            planes.append({'id':f't{i+1}','center_m':center,'normal':normal,'width_m':size,'height_m':size})
    return {'scene_name':kind,'planes':planes,'spheres':spheres,'feature_size_m':size,'sphere_size_interpretation':'diameter'}

def conditions(spec: dict, selected: str | None=None, modes: list[str] | None=None):
    modes=modes or spec['comparison_modes']
    out=[]
    if selected in (None,'type'):
        out += [('target_type',x,6,1.0,m) for m in modes for x in spec['target_types']]
    if selected in (None,'count'):
        out += [('target_count',f'{x}_plane',x,1.0,m) for m in modes for x in spec['counts']]
        out += [('target_count',f'{x}_sphere',x,1.0,m) for m in modes for x in spec['counts']]
    if selected in (None,'size'):
        out += [('target_size',f'{x:g}_plane',6,x,m) for m in modes for x in spec['sizes_m']]
        out += [('target_size',f'{x:g}_sphere',6,x,m) for m in modes for x in spec['sizes_m']]
    return out

def run_phase1(config:dict, *, selected:str|None=None, trials:int|None=None, modes:list[str]|None=None, run_dir:Path|None=None, resume=False)->Path:
    spec=config['experiment']['phase1_geometry']; n=int(trials or spec['trials_per_condition']); root=run_dir or create_run_directory(config,'geometry_screening_phase1')
    root.mkdir(parents=True,exist_ok=True); rows=[]; done=set()
    raw=root/'raw_trials.csv'
    if resume and raw.exists():
        old=pd.read_csv(raw); rows=old.to_dict('records'); done=set(zip(old.experiment,old.level,old.comparison_mode,old.trial))
    layout=[]
    for exp,label,count,size,mode in conditions(spec,selected,modes):
        kind = 'plane_only' if label.endswith('_plane') else 'sphere_only' if label.endswith('_sphere') else label
        for trial in range(n):
            if (exp,label,mode,trial) in done: continue
            cfg=deepcopy(config); cfg['targets']=_targets(kind,count,size); cfg['dataset']['retained_points']=int(spec['equal_valid_points']) if mode=='equal_valid_points' else int(config['dataset']['retained_points'])
            seed=int(config['seed'])+1009*trial  # paired across every condition
            data=simulate_dataset(cfg,seed,collect_records=not rows)
            result=calibrate_extrinsic(data,_initial_extrinsic(cfg,data.true_extrinsic,seed),cfg)
            row=trial_metrics_row(exp,'condition',label,trial,seed,data,result,analyze_observability(result.jacobian,cfg))
            row.update({'comparison_mode':mode,'target_type':kind,'target_count':count,'plane_size_m':size if kind!='sphere_only' else 0.0,'sphere_diameter_m':size if kind!='plane_only' else 0.0,'sphere_radius_m':size/2 if kind!='plane_only' else 0.0,'fair_point_budget':int(spec['equal_valid_points']) if mode=='equal_valid_points' else 0,'fair_budget_satisfied': mode!='equal_valid_points' or data.natural_hit_count>=int(spec['equal_valid_points'])})
            if mode=='equal_valid_points' and not row['fair_budget_satisfied']:
                row['success']=False; row['message']=str(row['message'])+'; insufficient_points_for_fair_budget'
            rows.append(row)
        layout += [{'progressive_index':i+1,'center_m':c,'normal':v} for i,(c,v) in enumerate(zip(CENTERS,NORMALS,strict=True))]
    df=pd.DataFrame(rows); df.to_csv(raw,index=False,encoding='utf-8'); df.to_csv(root/'trials.csv',index=False,encoding='utf-8')
    summary=summarize_trials(df); summary.to_csv(root/'summary_statistics.csv',index=False,encoding='utf-8'); summary.to_csv(root/'summaries.csv',index=False,encoding='utf-8')
    df.loc[~df.success].to_csv(root/'failure_records.csv',index=False,encoding='utf-8'); df.loc[~df.success].to_csv(root/'failures.csv',index=False,encoding='utf-8')
    pd.DataFrame(layout).drop_duplicates('progressive_index').to_csv(root/'target_layout.csv',index=False,encoding='utf-8')
    write_yaml(root/'experiment_config.yaml',config); write_json(root/'provenance.json',provenance(config)); (root/'environment_info.txt').write_text(json.dumps(provenance(config),ensure_ascii=False,indent=2),encoding='utf-8')
    from spatial_sync.phase1_outputs import generate_phase1_outputs
    generate_phase1_outputs(root); return update_latest(root)
