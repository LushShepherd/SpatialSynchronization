"""Render final-result-only boxplots; never runs simulation or writes raw data."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

def main():
    p=argparse.ArgumentParser(); p.add_argument("root", type=Path); a=p.parse_args()
    raw=pd.read_csv(a.root/"raw"/"trials.csv")
    required={"target_type","layout_id","target_count","points_per_target","rotation_error_deg","translation_error_mm"}
    missing=required-set(raw.columns)
    if missing: raise ValueError(f"Missing fields: {sorted(missing)}")
    for f in (Path("C:/Windows/Fonts/simhei.ttf"),Path("C:/Windows/Fonts/times.ttf")):
        if f.exists(): font_manager.fontManager.addfont(str(f))
    for lang,font,xlabel in (("zh","SimHei","每靶标有效点数"),("en","Times New Roman","Valid Points per Target")):
      out=a.root/"figures"/"boxplots_only"/lang; out.mkdir(parents=True,exist_ok=True)
      for kind in ("plane","sphere"):
       for layout in ("minimal_layout","full_layout"):
        part=raw[(raw.target_type==kind)&(raw.layout_id==layout)&raw.accuracy_success.fillna(False)]
        for field,unit,color,name in (("rotation_error_deg","deg","tab:blue","rotation"),("translation_error_mm","mm","tab:orange","translation")):
          groups=[g[field].dropna().values for _,g in part.groupby("points_per_target",sort=True)]; labels=[str(x) for x in sorted(part.points_per_target.unique())]
          fig,ax=plt.subplots(figsize=(7,7)); bp=ax.boxplot(groups,patch_artist=True,labels=labels,showfliers=False)
          for b in bp["boxes"]: b.set_facecolor(color)
          ax.set(xlabel=xlabel,ylabel=(f"{name.title()} error ({unit})" if lang=="en" else f"{'总旋转' if name=='rotation' else '总平移'}误差 ({unit})")); ax.tick_params(axis="x",labelrotation=90); plt.rcParams["font.family"]=font; fig.tight_layout()
          base=out/f"{kind}_{layout}_{name}_{lang}"; fig.savefig(base.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(base.with_suffix(".pdf"),bbox_inches="tight"); plt.close(fig)
if __name__=="__main__": main()
