#!/usr/bin/env python3
import hashlib, json, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(os.environ.get("DIP_GAIT_ROOT", Path(__file__).resolve().parents[1]))
BASE = ROOT / "results/leakfree_2026-12"
OUT = BASE / "gait_subscales"
plan = OUT / "item_selection.md"
assert plan.exists()

c = pd.read_csv(BASE / "cohort_locked_111.csv")
p = c[c.y_dip == 1].copy().reset_index(drop=True)
assert len(p) == 81 and p.study_uid.is_unique

# Read only study identifier and clinical scale columns from the raw workbook.
raw = pd.read_excel(ROOT / "data/clinical.xlsx", sheet_name="實驗組", header=None,
                    usecols=[1] + list(range(44, 67)) + list(range(68, 77)))
headers = raw.iloc[0].tolist()
gcols = [j for j in raw.columns if str(raw.at[0, j]).startswith("GASS_")]
r = raw.iloc[2:].copy()
r[1] = pd.to_numeric(r[1], errors="coerce")
r = r[r[1].notna()].copy()
r["study_uid"] = [f"P_{int(v):03d}" for v in r[1]]
r = r.set_index("study_uid")
assert r.index.is_unique

def decode(v):
    if pd.isna(v):
        return np.nan, np.nan
    iv = float(v)
    if iv in (1, 2, 3, 4):
        return iv - 1, 0.0
    if iv in (25, 35, 45):
        return float(int(iv) // 10 - 1), 1.0
    if iv == 5:
        return np.nan, 1.0
    raise ValueError("Unexpected GASS code")

g = pd.DataFrame(index=p.study_uid)
distress = pd.DataFrame(index=p.study_uid)
gmap = {}
for j in gcols:
    h = str(raw.at[0, j])
    vals = [decode(v) for v in r[j].reindex(p.study_uid)]
    key = "g" + h.replace("GASS_", "").replace("(", "").replace(")", "")
    g[key] = [v[0] for v in vals]
    distress[key] = [v[1] for v in vals]
    gmap[key] = h

d = p[["study_uid", "age", "sex"]].copy().set_index("study_uid")
d["DIEPSS_gait"] = p.set_index("study_uid")["DIEPSS_gait"]
pi = p.set_index("study_uid")
d["DIEPSS_parkinsonian"] = pi[["DIEPSS_gait", "DIEPSS_bradykinesia", "DIEPSS_rigidity", "DIEPSS_tremor"]].sum(axis=1, min_count=4)
d["GASS_9"] = g["g9"]
d["GASS_parkinsonian"] = g[["g5", "g6", "g9"]].sum(axis=1, min_count=3)
d["DIEPSS_bradykinesia"] = pi["DIEPSS_bradykinesia"]
d["DIEPSS_rigidity"] = pi["DIEPSS_rigidity"]
d["DIEPSS_tremor"] = pi["DIEPSS_tremor"]
d["GASS_5"] = g["g5"]
d["GASS_6"] = g["g6"]
d["GASS_7"] = g["g7"]
d["GASS_expanded"] = g[["g5", "g6", "g7", "g9"]].sum(axis=1, min_count=4)
d["DIEPSS_total"] = pi["DIEPSS_total"]
d["DIEPSS_global"] = pi["DIEPSS_global"]
audit = pd.read_csv(BASE / "gass_decoded_audit.csv").set_index("study_uid")
d["GASS_total"] = audit["GASS_total_decoded_0to3"].reindex(d.index)
d["GASS_motor_prev"] = audit["GASS_motor_decoded"].reindex(d.index)

# Check decoding against previous audit.
chk_total = g.sum(axis=1, min_count=1)
for a, b in [(chk_total, d.GASS_total), (g[[f"g{i}" for i in range(5, 11)]].sum(axis=1, min_count=1), d.GASS_motor_prev)]:
    assert np.allclose(a.fillna(-999), b.fillna(-999))

sp = pd.read_csv(BASE / "spatiotemporal_parameters_111.csv")
spcols = sp.feature.tolist()
zh = {
"cadence_spm":"步頻", "step_time_asym":"步時不對稱", "enbloc_duration_s":"轉身時間",
"arm_swing_rom":"擺臂幅度", "arm_swing_asym":"擺臂不對稱", "step_width_norm":"步寬",
"ankle_vert_rom":"腳踝垂直活動", "knee_asym":"膝關節活動不對稱", "hip_sway_norm":"髖部左右擺動",
"trunk_var":"軀幹姿勢變異", "path_smoothness":"軌跡平滑度代理指標", "enbloc_steps_proxy":"轉身步數代理指標",
"enbloc_path_efficiency":"轉身路徑效率", "enbloc_peak_yaw_rate":"轉身峰值角速度",
"enbloc_trunk_yaw_coupling":"轉身軀幹同步程度",
"fused_oof":"融合模型機率", "skeleton_oof":"純骨架模型機率", "norm_rms_z":"常模偏離分數"}
for k in spcols:
    d[k] = pi[k]
for name, fn, col in [
    ("fused_oof","imcdf_rf_loso.csv","y_prob_raw"),
    ("skeleton_oof","ablation_skeleton_dual_rf_loso.csv","y_prob_raw"),
    ("norm_rms_z","normative_kinematic_dip_no_qc.csv","norm_rms_z")]:
    o = pd.read_csv(BASE / "oof" / fn).set_index("study_uid")
    assert o.index.is_unique
    d[name] = o[col].reindex(d.index)
models = ["fused_oof", "skeleton_oof", "norm_rms_z"]
measures = spcols + models

groups = {
 ("DIEPSS","main"):["DIEPSS_gait","DIEPSS_parkinsonian"],
 ("GASS","main"):["GASS_9","GASS_parkinsonian"],
 ("DIEPSS","exploratory"):["DIEPSS_bradykinesia","DIEPSS_rigidity","DIEPSS_tremor"],
 ("GASS","exploratory"):["GASS_5","GASS_6","GASS_7","GASS_expanded"],
 ("DIEPSS","comparator"):["DIEPSS_total","DIEPSS_global"],
 ("GASS","comparator"):["GASS_total","GASS_motor_prev"],
}
labels = {
"DIEPSS_gait":"DIEPSS 步態（1）",
"DIEPSS_parkinsonian":"DIEPSS 巴金森症組合（1+2+4+5）",
"GASS_9":"GASS 動作或行走變慢（9）",
"GASS_parkinsonian":"GASS 巴金森症組合（5+6+9）",
"DIEPSS_bradykinesia":"DIEPSS 運動遲緩（2）",
"DIEPSS_rigidity":"DIEPSS 肌肉僵硬（4）",
"DIEPSS_tremor":"DIEPSS 顫抖（5）",
"GASS_5":"GASS 肌肉緊繃或抽搐（5）",
"GASS_6":"GASS 手或手臂顫抖（6）",
"GASS_7":"GASS 腿部不安或坐不住（7）",
"GASS_expanded":"GASS 擴充分數（5+6+7+9）",
"DIEPSS_total":"DIEPSS 總分",
"DIEPSS_global":"DIEPSS 整體嚴重度",
"GASS_total":"GASS 總分",
"GASS_motor_prev":"先前 GASS 動作分數（5至10）"}
scales = [s for v in groups.values() for s in v]

def bh(ps):
    ps = np.asarray(ps, dtype=float)
    q = np.full(len(ps), np.nan)
    ok = np.isfinite(ps)
    if ok.any():
        q[ok] = stats.false_discovery_control(ps[ok], method="bh")
    return q

def corr(df, x, y, adjustment="unadjusted"):
    cov = {"unadjusted":[], "age":["age"], "age_sex":["age","sex"]}[adjustment]
    s = df[[x,y]+cov].replace([np.inf,-np.inf],np.nan).dropna()
    n = len(s)
    if n < 10 or s[x].nunique() < 2 or s[y].nunique() < 2:
        return n, np.nan, np.nan
    rx = stats.rankdata(s[x].to_numpy(float))
    ry = stats.rankdata(s[y].to_numpy(float))
    if not cov:
        res = stats.spearmanr(s[x], s[y])
        return n, float(res.statistic), float(res.pvalue)
    cols = [np.ones(n)]
    for k in cov:
        cols.append(stats.rankdata(s[k].to_numpy(float)) if k == "age" else s[k].to_numpy(float))
    Z = np.column_stack(cols)
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    rho = float(np.corrcoef(ex, ey)[0,1])
    df_ = n - 2 - len(cov)
    t = rho * np.sqrt(df_ / max(1e-15, 1-rho*rho))
    return n, rho, float(2*stats.t.sf(abs(t), df_))

rows=[]
for (inst, tier), ss in groups.items():
  for adj in ["unadjusted","age","age_sex"]:
    for s in ss:
      for m in measures:
        n,rho,pv=corr(d,s,m,adj)
        mf="spatiotemporal" if m in spcols else "model"
        rows.append(dict(instrument=inst,tier=tier,adjustment=adj,measure_family=mf,
                         family=f"{inst}|{tier}|{mf}|{adj}",scale=s,measure=m,n=n,rho=rho,p=pv))
res=pd.DataFrame(rows)
res["q_bh"]=np.nan
res["family_tests"]=0
for f, idx in res.groupby("family").groups.items():
    res.loc[idx,"q_bh"]=bh(res.loc[idx,"p"])
    res.loc[idx,"family_tests"]=int(res.loc[idx,"p"].notna().sum())
res["q_bh_main_combined"]=np.nan
for adj in res.adjustment.unique():
    idx=res.index[(res.tier=="main") & (res.adjustment==adj)]
    res.loc[idx,"q_bh_main_combined"]=bh(res.loc[idx,"p"])
res.to_csv(OUT/"correlations_all.csv",index=False,encoding="utf-8-sig")
res[res.tier.isin(["main","exploratory"])].to_csv(OUT/"correlations_subscales.csv",index=False,encoding="utf-8-sig")

# Binary DIEPSS gait comparison.
d["DIEPSS_gait_binary"]=np.where(d.DIEPSS_gait.isna(),np.nan,(d.DIEPSS_gait>=1).astype(float))
br=[]
for m in measures:
    s=d[["DIEPSS_gait_binary",m]].dropna()
    a=s.loc[s.DIEPSS_gait_binary==0,m].to_numpy(float)
    b=s.loc[s.DIEPSS_gait_binary==1,m].to_numpy(float)
    u=stats.mannwhitneyu(b,a,alternative="two-sided")
    n1,_,p1=corr(d,"DIEPSS_gait_binary",m,"age")
    n2,r2,p2=corr(d,"DIEPSS_gait_binary",m,"age_sex")
    n1,r1,p1=corr(d,"DIEPSS_gait_binary",m,"age")
    br.append(dict(measure=m,measure_family="spatiotemporal" if m in spcols else "model",
        n_zero=len(a),n_positive=len(b),
        median_zero=np.median(a),q1_zero=np.percentile(a,25),q3_zero=np.percentile(a,75),
        median_positive=np.median(b),q1_positive=np.percentile(b,25),q3_positive=np.percentile(b,75),
        mean_zero=a.mean(),mean_positive=b.mean(),U=float(u.statistic),
        rank_biserial=float(2*u.statistic/(len(a)*len(b))-1),p=float(u.pvalue),
        partial_rho_age=r1,p_age=p1,partial_rho_age_sex=r2,p_age_sex=p2))
binary=pd.DataFrame(br)
for f in binary.measure_family.unique():
    idx=binary.index[binary.measure_family==f]
    for pc,qc in [("p","q_bh"),("p_age","q_age"),("p_age_sex","q_age_sex")]:
        binary.loc[idx,qc]=bh(binary.loc[idx,pc])
binary.to_csv(OUT/"diepss_gait_binary_comparison.csv",index=False,encoding="utf-8-sig")

# Matched-sample comparison with totals.
pairs=[("DIEPSS_gait","DIEPSS_total"),("DIEPSS_parkinsonian","DIEPSS_total"),
       ("DIEPSS_gait","DIEPSS_global"),
       ("GASS_9","GASS_total"),("GASS_parkinsonian","GASS_total"),
       ("GASS_parkinsonian","GASS_motor_prev")]
cr=[]
for s,t in pairs:
 for adj in ["unadjusted","age","age_sex"]:
  for m in measures:
    cov={"unadjusted":[],"age":["age"],"age_sex":["age","sex"]}[adj]
    sub=d[[s,t,m]+[k for k in ["age","sex"] if k in cov]].dropna()
    # use same indices; corr expects age/sex only when adjusted
    dfsub=d.loc[sub.index]
    n,rs,ps=corr(dfsub,s,m,adj)
    n2,rt,pt=corr(dfsub,t,m,adj)
    cr.append(dict(subscale=s,comparator=t,adjustment=adj,measure_family="spatiotemporal" if m in spcols else "model",
                   measure=m,n=n,rho_subscale=rs,p_subscale=ps,rho_comparator=rt,p_comparator=pt,
                   abs_diff=abs(rs)-abs(rt)))
comp=pd.DataFrame(cr)
comp["q_subscale"]=np.nan; comp["q_comparator"]=np.nan
for _,idx in comp.groupby(["subscale","comparator","adjustment","measure_family"]).groups.items():
    comp.loc[idx,"q_subscale"]=bh(comp.loc[idx,"p_subscale"])
    comp.loc[idx,"q_comparator"]=bh(comp.loc[idx,"p_comparator"])
comp.to_csv(OUT/"comparison_with_totals_matched.csv",index=False,encoding="utf-8-sig")

summ=[]
for (s,t,adj),v in comp.groupby(["subscale","comparator","adjustment"],sort=False):
 for mf in ["all","spatiotemporal","model"]:
    w=v if mf=="all" else v[v.measure_family==mf]
    summ.append(dict(subscale=s,comparator=t,adjustment=adj,measures=mf,tests=len(w),
       median_abs_rho_subscale=w.rho_subscale.abs().median(),
       median_abs_rho_comparator=w.rho_comparator.abs().median(),
       max_abs_rho_subscale=w.rho_subscale.abs().max(),
       max_abs_rho_comparator=w.rho_comparator.abs().max(),
       n_subscale_larger=int((w.abs_diff>0).sum()),
       nominal_p05_subscale=int((w.p_subscale<.05).sum()),
       nominal_p05_comparator=int((w.p_comparator<.05).sum()),
       fdr05_subscale=int((w.q_subscale<.05).sum()),
       fdr05_comparator=int((w.q_comparator<.05).sum())))
summary=pd.DataFrame(summ)
summary.to_csv(OUT/"comparison_summary.csv",index=False,encoding="utf-8-sig")

desc=[]
for s in scales:
 v=d[s].dropna()
 na,ra,pa=corr(d,s,"age")
 row=dict(scale=s,label=labels[s],n=len(v),missing=int(d[s].isna().sum()),mean=v.mean(),sd=v.std(),
          median=v.median(),q1=v.quantile(.25),q3=v.quantile(.75),min=v.min(),max=v.max(),
          n_zero=int((v==0).sum()),rho_age=ra,p_age=pa)
 if s in ["GASS_9","GASS_parkinsonian","GASS_5","GASS_6","GASS_7","GASS_expanded"]:
    items={"GASS_9":["g9"],"GASS_parkinsonian":["g5","g6","g9"],"GASS_5":["g5"],"GASS_6":["g6"],"GASS_7":["g7"],"GASS_expanded":["g5","g6","g7","g9"]}[s]
    ds=distress.loc[d[s].notna(),items]
    row["patients_with_distress"]=int((ds==1).any(axis=1).sum())
 desc.append(row)
des=pd.DataFrame(desc)
des.to_csv(OUT/"scale_descriptives.csv",index=False,encoding="utf-8-sig")

inter=[]
for i,s in enumerate(scales):
 for t in scales[i+1:]:
    n,rho,pv=corr(d,s,t)
    inter.append(dict(scale_1=s,scale_2=t,n=n,rho=rho,p=pv))
inter=pd.DataFrame(inter); inter["q_bh"]=bh(inter.p)
inter.to_csv(OUT/"interscale_correlations.csv",index=False,encoding="utf-8-sig")

# Previously stored results, transcribed for traceability.
prev=[]
for _,row in sp.iterrows():
 for s,k in [("DIEPSS_gait","diepss_gait"),("DIEPSS_bradykinesia","diepss_brady"),("DIEPSS_total","diepss_total")]:
    prev.append(dict(scale=s,measure=row.feature,n=np.nan,rho=row[f"rho_{k}"],p=row[f"p_{k}"],q=np.nan,source="spatiotemporal_parameters_111.csv"))
lit=json.loads((BASE/"literature_analyses_summary.json").read_text())
def walk(o,path=""):
 if isinstance(o,dict):
   for k,v in o.items(): walk(v,path+"/"+str(k))
walk(lit)
nm=lit.get("normative",{})
if "kinematic_dip_no_qc" in nm:
 for s,v in nm["kinematic_dip_no_qc"]["norm_rms_z"]["diepss_corrs"].items():
   prev.append(dict(scale=s,measure="norm_rms_z",n=v["n"],rho=v["rho"],p=v["p"],q=np.nan,source="literature_analyses_summary.json"))
gi=pd.read_csv(BASE/"gass_item_correlations_exploratory.csv")
gm={"GASS_5_muscle":"GASS_5","GASS_6_tremor":"GASS_6","GASS_7_restless_legs":"GASS_7","GASS_9_slow_walk":"GASS_9","GASS_motor_decoded":"GASS_motor_prev","GASS_total_decoded_0to3":"GASS_total"}
for _,row in gi.iterrows():
 if row["item"] in gm:
   prev.append(dict(scale=gm[row["item"]],measure={"imcdf":"fused_oof","skeleton_dual":"skeleton_oof","norm_rms_z":"norm_rms_z"}[row.score],
                    n=row.n,rho=row.rho,p=row.p,q=row.q_bh,source="gass_item_correlations_exploratory.csv"))
pd.DataFrame(prev).to_csv(OUT/"previous_results.csv",index=False,encoding="utf-8-sig")

d.reset_index().to_csv(OUT/"analysis_data_deidentified.csv",index=False,encoding="utf-8-sig")

# Heatmap
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").exists() else None
plt.rcParams["font.sans-serif"]=["Noto Sans CJK TC","Noto Sans CJK JP","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
hs=["DIEPSS_gait","DIEPSS_parkinsonian","DIEPSS_total","DIEPSS_global","GASS_9","GASS_parkinsonian","GASS_total","GASS_motor_prev"]
short={"DIEPSS_gait":"DIEPSS\n步態","DIEPSS_parkinsonian":"DIEPSS\n巴金森組合","DIEPSS_total":"DIEPSS\n總分","DIEPSS_global":"DIEPSS\n整體嚴重度",
"GASS_9":"GASS\n第9題","GASS_parkinsonian":"GASS\n5+6+9","GASS_total":"GASS\n總分","GASS_motor_prev":"先前GASS\n5至10"}
fig,axes=plt.subplots(1,2,figsize=(17,11),sharey=True)
for ax,adj,title in zip(axes,["unadjusted","age_sex"],["A. 未校正 Spearman 相關","B. 控制年齡與性別的偏相關"]):
 sub=res[res.adjustment==adj].set_index(["measure","scale"])
 M=np.array([[sub.loc[(m,s),"rho"] for s in hs] for m in measures],float)
 Q=np.array([[sub.loc[(m,s),"q_bh"] for s in hs] for m in measures],float)
 P=np.array([[sub.loc[(m,s),"p"] for s in hs] for m in measures],float)
 im=ax.imshow(M,cmap="RdBu_r",vmin=-.6,vmax=.6,aspect="auto")
 for i in range(len(measures)):
  for j in range(len(hs)):
   mark="*" if Q[i,j]<.05 else ("†" if P[i,j]<.05 else "")
   ax.text(j,i,f"{M[i,j]:.2f}{mark}",ha="center",va="center",fontsize=9,
           color="white" if abs(M[i,j])>.45 else "black",fontweight="bold" if mark=="*" else "normal")
 ax.axhline(len(spcols)-.5,color="black",lw=1.5)
 ax.axvline(3.5,color="black",lw=1.5)
 ax.set_xticks(range(len(hs)))
 ax.set_xticklabels([short[s].replace("\\n","\n") for s in hs],fontsize=10)
 ax.set_yticks(range(len(measures)))
 ax.set_yticklabels([zh[m] for m in measures],fontsize=11)
 ax.set_title(title,fontsize=14,pad=12)
fig.suptitle("藥物性巴金森症病人：步態相關量表分項與影像測量指標",fontsize=16,y=.995)
fig.tight_layout(rect=[0,.055,.93,.97])
cb=fig.add_axes([.94,.2,.013,.6])
fig.colorbar(im,cax=cb,label="相關係數")
fig.text(.01,.012,"* BH-FDR q < 0.05；† 僅未校正 p < 0.05。FDR 依量表、測量類型及控制方式分家族校正。色階超出 ±0.60 時以端點顏色顯示。",fontsize=10)
fig.savefig(OUT/"heatmap_gait_subscales.png",dpi=200)
fig.savefig(OUT/"heatmap_gait_subscales.pdf")
print("plan sha256",hashlib.sha256(plan.read_bytes()).hexdigest())
print("done")
