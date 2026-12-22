"""Revision analyses on the 54-value doped-ZnO benchmark (reviewer requests R2-5,7,8,9,10; R3-1,2,7).
Input: literature_validation_predictions.csv (columns dopant,x,Eg_exp_eV,Eg_undoped_same_paper_eV,method,DOI,notes,confidence,Eg_pred)
"""
import numpy as np, pandas as pd, json
from scipy.stats import spearmanr, kendalltau
rng=np.random.default_rng(42)
d=pd.read_csv('literature_validation_predictions.csv'); d['err']=d.Eg_pred-d.Eg_exp_eV
papers=d.DOI.fillna('nodoi_'+d.notes.fillna('').str[:30]).astype('category').cat.codes.values
d['paper']=papers; P=np.unique(papers); B=2000
ZNO=3.1200  # final model's own prediction for pure ZnO (Part H)
out={}
def cl_boot(fn,idx_groups=None):
    vals=[]
    for _ in range(B):
        sel=rng.choice(P,len(P),replace=True)
        rows=np.concatenate([np.where(papers==p)[0] for p in sel]); vals.append(fn(rows))
    return np.nanpercentile(vals,[2.5,97.5])
y=d.Eg_exp_eV.values; p=d.Eg_pred.values
# ---- 1. all baselines: MAE, RMSE, bias with paper-cluster CIs
lopo=np.array([y[papers!=k].mean() for k in papers])
preds={'Model as trained':p,'Constant = benchmark mean (oracle)':np.full(len(y),y.mean()),
 'Constant, leave-one-paper-out':lopo,'Constant = model ZnO prediction (3.12)':np.full(len(y),ZNO),
 'Constant = accepted ZnO gap (3.37)':np.full(len(y),3.37),'Model, bias removed (oracle)':p-(p-y).mean()}
rows=[]
for k,v in preds.items():
    e=v-y; f=lambda r,v=v:np.abs(v[r]-y[r]).mean(); g=lambda r,v=v:np.sqrt(((v[r]-y[r])**2).mean()); h=lambda r,v=v:(v[r]-y[r]).mean()
    rows.append(dict(predictor=k,MAE=np.abs(e).mean(),MAE_lo_hi=tuple(np.round(cl_boot(f),3)),RMSE=np.sqrt((e**2).mean()),RMSE_lo_hi=tuple(np.round(cl_boot(g),3)),bias=e.mean(),bias_lo_hi=tuple(np.round(cl_boot(h),3))))
base=pd.DataFrame(rows).round(3); base.to_csv('R_baselines_full.csv',index=False)
dm=lambda r:np.abs(p[r]-y[r]).mean()-np.abs(lopo[r]-y[r]).mean()
out['paired_MAE_model_minus_LOPO']=dict(value=float(dm(np.arange(len(y)))),ci=cl_boot(dm).round(3).tolist())
# ---- 2. dopant-level and hierarchical analyses
g=d.groupby('dopant').agg(n=('x','size'),papers=('paper','nunique'),exp=('Eg_exp_eV','mean'),pred=('Eg_pred','mean')).reset_index()
rho,pv=spearmanr(g.exp,g.pred); tau,tp=kendalltau(g.exp,g.pred)
out['dopant_level']=dict(n_dopants=len(g),spearman=float(rho),p=float(pv),kendall=float(tau),kendall_p=float(tp))
# permutation CI for dopant-level rho with dopant means weighted equally; bootstrap over papers
def dop_rho(rows):
    s=d.iloc[rows].groupby('dopant').agg(e=('Eg_exp_eV','mean'),q=('Eg_pred','mean'));
    return spearmanr(s.e,s.q)[0] if len(s)>3 else np.nan
out['dopant_level']['spearman_ci_paper_bootstrap']=cl_boot(dop_rho).round(2).tolist()
g['mean_err']=g.pred-g.exp; g.round(3).to_csv('R_dopant_level.csv',index=False)
# within-paper (paper-centred) correlation: removes between-paper offsets (lab/method effects)
d['y_c']=d.Eg_exp_eV-d.groupby('paper').Eg_exp_eV.transform('mean'); d['p_c']=d.Eg_pred-d.groupby('paper').Eg_pred.transform('mean')
multi=d.groupby('paper').x.transform('nunique')>1
r2,p2=spearmanr(d.y_c[multi],d.p_c[multi]); out['within_paper_centred']=dict(n=int(multi.sum()),spearman=float(r2),p=float(p2))
# variance decomposition of the errors and of published gaps
def decomp(col):
    tot=d[col].var(ddof=0); within=d.groupby('paper')[col].transform(lambda s:s-s.mean()).var(ddof=0); return dict(total_var=float(tot),within_paper_share=float(within/tot))
out['variance_decomp']={'published_gap':decomp('Eg_exp_eV'),'model_error':decomp('err')}
# ---- 3. shift direction (47 rows with same-paper undoped gap)
s=d[d.Eg_undoped_same_paper_eV.notna()].copy(); s['dpub']=s.Eg_exp_eV-s.Eg_undoped_same_paper_eV; s['dpred']=s.Eg_pred-ZNO
def cm(thr):
    ss=s[s.dpub.abs()>thr] if thr else s
    pos=ss.dpub<0; pp=ss.dpred<0
    TP=(pos&pp).sum();FN=(pos&~pp).sum();TN=(~pos&~pp).sum();FP=(~pos&pp).sum()
    sens=TP/(TP+FN) if TP+FN else np.nan; spec=TN/(TN+FP) if TN+FP else np.nan
    return dict(threshold_eV=thr,n=len(ss),narrow_published=int(pos.sum()),widen_published=int((~pos).sum()),TP=int(TP),FN=int(FN),TN=int(TN),FP=int(FP),accuracy=(TP+TN)/len(ss),majority_baseline=max(pos.mean(),1-pos.mean()),sensitivity_narrowing=sens,specificity_widening=spec,balanced_accuracy=np.nanmean([sens,spec]))
pd.DataFrame([cm(0),cm(0.05),cm(0.10)]).round(3).to_csv('R_shift_direction.csv',index=False)
# ---- 4. sensitivity analyses (R2-5)
flags={'all rows':np.ones(len(d),bool),
 'exclude low confidence':(d.confidence!='low').values,
 'keep high-confidence only':(d.confidence=='high').values,
 'exclude transition type not stated':~d.method.str.contains('not stated|direct/indirect',case=False).values,
 'exclude ZnO-TiO2 composite':~d.notes.fillna('').str.contains('composite').values,
 'exclude non-dilute (x>0.15)':(d.x<=0.15).values,
 'exclude ambiguous concentration definition':~d.notes.fillna('').str.contains('units not stated|x units|ambiguous|not stated',case=False).values}
flags['all exclusions combined']=flags['exclude low confidence']&flags['exclude transition type not stated']&flags['exclude ZnO-TiO2 composite']&flags['exclude non-dilute (x>0.15)']&flags['exclude ambiguous concentration definition']
r=[]
for k,m in flags.items():
    idx=np.where(m)[0]; ss=d.iloc[idx]; lp=np.array([y[idx][papers[idx]!=q].mean() if (papers[idx]!=q).any() else np.nan for q in papers[idx]])
    f=lambda rr,idx=idx:np.abs(p[idx][rr]-y[idx][rr]).mean()
    # cluster bootstrap inside subset
    pp=papers[idx];Pu=np.unique(pp);vals=[]
    for _ in range(1000):
        sel=rng.choice(Pu,len(Pu),replace=True); rr=np.concatenate([np.where(pp==q)[0] for q in sel]); vals.append(np.abs(p[idx][rr]-y[idx][rr]).mean())
    lo,hi=np.percentile(vals,[2.5,97.5])
    rs=[]
    for _ in range(1000):
        sel=rng.choice(Pu,len(Pu),replace=True); rr=np.concatenate([np.where(pp==q)[0] for q in sel]); rs.append(spearmanr(y[idx][rr],p[idx][rr])[0])
    rlo,rhi=np.nanpercentile(rs,[2.5,97.5]); rho_,rp_=spearmanr(y[idx],p[idx])
    r.append(dict(subset=k,n=len(idx),papers=len(Pu),model_MAE=np.abs(p[idx]-y[idx]).mean(),ci_lo=lo,ci_hi=hi,LOPO_constant_MAE=np.nanmean(np.abs(lp-y[idx])),model_RMSE=np.sqrt(((p[idx]-y[idx])**2).mean()),bias=(p[idx]-y[idx]).mean(),spearman=rho_,spearman_p=rp_,spearman_ci_lo=rlo,spearman_ci_hi=rhi))
pd.DataFrame(r).round(3).to_csv('R_sensitivity_extended.csv',index=False)
# ---- 5. the 7 rows without a same-paper undoped gap (R3-7)
has=d.Eg_undoped_same_paper_eV.notna()
out['excluded_rows_for_shift']=dict(n_with=int(has.sum()),n_without=int((~has).sum()),MAE_with=float(d.err[has].abs().mean()),MAE_without=float(d.err[~has].abs().mean()),bias_with=float(d.err[has].mean()),bias_without=float(d.err[~has].mean()))
# ---- 6. per-dopant MAE with CIs (R2 minor 5)
t=[]
for k,gg in d.groupby('dopant'):
    e=gg.err.abs().values; bs=[rng.choice(e,len(e)).mean() for _ in range(2000)]
    t.append(dict(dopant=k,n=len(gg),papers=gg.paper.nunique(),MAE=e.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),reliable_n_ge_5=len(gg)>=5))
pd.DataFrame(t).round(3).to_csv('R_per_dopant_CI.csv',index=False)
# ---- 7. Wilson interval for hold-out conformal coverage (R2-10, R3-8)
def wilson(k,n,z=1.96):
    ph=k/n; c=(ph+z*z/(2*n))/(1+z*z/n); h=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
out['coverage_wilson_holdout']=dict(k=383,n=431,cov=383/431,ci=[round(x,3) for x in wilson(383,431)])
out['coverage_wilson_benchmark']=dict(k=54,n=54,ci=[round(x,3) for x in wilson(54,54)])
json.dump(out,open('R_summary.json','w'),indent=1,default=float)
print(base.to_string());print(json.dumps(out,indent=1,default=float))
for f in ['R_shift_direction.csv','R_sensitivity_extended.csv','R_per_dopant_CI.csv','R_dopant_level.csv']:
    print(f);print(pd.read_csv(f).to_string())
