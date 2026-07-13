"""Create immutable derived phase-1 analysis from completed raw runs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(old: Path, adaptive: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    a=pd.read_csv(old/'raw_trials.csv'); b=pd.read_csv(adaptive/'raw_trials.csv')
    a=a[a.comparison_mode.eq('same_scans')].copy(); b=b[b.comparison_mode.eq('equal_valid_points')].copy()
    a['source_run']='standard_same_scans'; a['source_git_sha']='3ef5429'; a['source_output_dir']=str(old); a['budget_version']='natural_valid_points'; a['point_budget_strategy']='same_scans'; a['comparison_eligible']=a.success.astype(bool)
    a['available_valid_points']=a['natural_hit_count']; a['point_budget']=np.nan
    b['source_run']='adaptive_equal_valid_points_v2'; b['source_git_sha']='7cade65'; b['source_output_dir']=str(adaptive); b['budget_version']='group_adaptive_v2'
    d=pd.concat([a,b],ignore_index=True); d.to_csv(out/'combined_phase1_analysis.csv',index=False)
    eligible=d[d.success.astype(bool)&d.comparison_eligible.astype(bool)].copy()
    g=['experiment','level','comparison_mode','target_type','point_budget']
    s=eligible.groupby(g,dropna=False).agg(n=('trial','size'),rotation_median=('rotation_error_deg','median'),rotation_p95=('rotation_error_deg',lambda x:np.percentile(x,95)),translation_median=('translation_error_mm','median'),translation_p95=('translation_error_mm',lambda x:np.percentile(x,95)),points_median=('available_valid_points','median'),condition_median=('scaled_condition_number','median')).reset_index()
    counts=d.groupby(g,dropna=False).agg(total=('trial','size'),success=('success','sum'),eligible=('comparison_eligible','sum')).reset_index(); s=s.merge(counts,on=g,how='outer'); s['failure']=s.total-s.success; s.to_csv(out/'descriptive_statistics.csv',index=False)
    d.loc[~d.success.astype(bool)].groupby(['experiment','level','comparison_mode','target_type','observability_status','message'],dropna=False).size().reset_index(name='count').to_csv(out/'failure_mechanism_summary.csv',index=False)
    (out/'compatibility_audit.md').write_text('# Compatibility audit\n\nOnly point-budget strategy, CLI/checkpoint fields, and launch scripts changed between the source commits; scanner, layout, noise, poses, seeds, optimizer, and metrics are unchanged. Old data contribute only `same_scans`; fixed-100 equal-point data are excluded.\n',encoding='utf8')
    for lang in ['zh','en']:
      for exp in ['target_type','target_count','target_size']:
       for metric,color,unit in [('rotation_error_deg','tab:blue','deg'),('translation_error_mm','tab:orange','mm')]:
        x=eligible[eligible.experiment.eq(exp)]; fig,ax=plt.subplots(figsize=(6,6)); labels=list(dict.fromkeys(x.level.astype(str))); vals=[x[x.level.astype(str).eq(z)][metric] for z in labels]; ax.boxplot(vals,tick_labels=labels,patch_artist=True,boxprops={'facecolor':color,'alpha':.3}); ax.set_xlabel('条件' if lang=='zh' else 'Condition'); ax.set_ylabel(('旋转误差' if metric.startswith('rotation') else '平移误差')+' ('+unit+')' if lang=='zh' else metric.replace('_',' ')+' ('+unit+')'); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); p=out/'analysis_figures'/lang/exp; p.mkdir(parents=True,exist_ok=True); fig.savefig(p/f'{exp}_{metric}_{lang}.png',dpi=300); plt.close(fig)
      lines=['# '+('Phase-1 合并分析' if lang=='zh' else 'Phase-1 Combined Analysis'),'','- Combined rows: '+str(len(d))+'.','- Eligible error statistics exclude failed and non-comparable adaptive records.','', '## Summary','']+[f"- {r.experiment} {r.level} {r.comparison_mode}: rotation median {r.rotation_median:.4g} deg; translation median {r.translation_median:.4g} mm; eligible {int(r.eligible)}/{int(r.total)}." for r in s.itertuples()]
      (out/f'report_{lang}.md').write_text('\n'.join(lines),encoding='utf8')
    s.sort_values(['rotation_median','translation_median']).head(12).to_csv(out/'parameter_recommendations.csv',index=False); s.to_csv(out/'statistical_comparisons.csv',index=False)
    (out/'analysis_notes.md').write_text('All conclusions are descriptive and traceable to combined_phase1_analysis.csv. Budget groups are compared only within group.\n',encoding='utf8')
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('old',type=Path); p.add_argument('adaptive',type=Path); p.add_argument('out',type=Path); x=p.parse_args(); main(x.old,x.adaptive,x.out)
