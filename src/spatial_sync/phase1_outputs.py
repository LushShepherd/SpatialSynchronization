"""Compact bilingual publication outputs for phase-1 runs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def generate_phase1_outputs(root:Path):
    trials=pd.read_csv(root/'trials.csv'); figs=root/'figures'; figs.mkdir(exist_ok=True)
    for lang in ('en','zh'):
        family=['Times New Roman'] if lang=='en' else ['SimHei','Times New Roman']
        plt.rcParams.update({'font.family':family,'font.size':18})
        for mode in trials.comparison_mode.unique():
            d=trials[trials.comparison_mode==mode]
            for metric,color,unit in [('rotation_error_deg','tab:blue','deg'),('translation_error_mm','tab:orange','mm'),('natural_hit_count','tab:green','points'),('scaled_condition_number','tab:gray','')]:
                fig,ax=plt.subplots(figsize=(6,6)); groups=list(dict.fromkeys(d.level.astype(str))); ax.boxplot([d[d.level.astype(str)==g][metric] for g in groups],tick_labels=groups,patch_artist=True,boxprops={'facecolor':color,'alpha':.3}); ax.set_xlabel('条件' if lang=='zh' else 'Condition'); ax.set_ylabel(({'rotation_error_deg':'旋转误差','translation_error_mm':'平移误差','natural_hit_count':'有效点数','scaled_condition_number':'缩放条件数'}[metric] if lang=='zh' else metric.replace('_',' '))+(f' ({unit})' if unit else '')); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(figs/f'{metric}_{mode}_{lang}.png',dpi=300,bbox_inches='tight'); fig.savefig(figs/f'{metric}_{mode}_{lang}.pdf',bbox_inches='tight'); plt.close(fig)
    for lang,title in [('en','Phase-1 Calibration-field Geometry Screening'),('zh','第一阶段标定场几何筛选实验')]:
        lines=[f'# {title}','',f'- Trials: {len(trials)}','- Results are generated from paired seeds; equal-valid-points uses deterministic post-intersection subsampling.','', '## Layout','', 'The 12 fixed centers and normal sequence are in `target_layout.csv`.','', '## Results','']
        for row in pd.read_csv(root/'summary_statistics.csv').itertuples(): lines.append(f'- {row.experiment} {row.level}: median rotation {row.rotation_error_deg_median:.4g} deg; median translation {row.translation_error_mm_median:.4g} mm; failures {row.failed_trial_count}/{row.trial_count}.')
        (root/f'geometry_screening_phase1_{lang}.md').write_text('\n'.join(lines),encoding='utf-8')
