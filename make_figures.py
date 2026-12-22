import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.labelsize":10.5,"axes.titlesize":11,"xtick.labelsize":9.5,"ytick.labelsize":9.5,"legend.fontsize":9,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":300,"savefig.dpi":300})
H="/home/claude/pH/partH_results/"; H7="/home/claude/pH7/partH_results/"
B="#0072B2"; O="#D55E00"; G="#009E73"; GR="#777777"
# Fig 3: stress tests + learning curve
lc=pd.read_csv(H+"H2_learning_curve_exact.csv")
fig,ax=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw={"width_ratios":[1,1.15]})
ax[0].errorbar(lc.train_size,lc.val_MAE_mean,yerr=lc.val_MAE_sd,marker="o",color=B,label="validation (5-fold)",capsize=2)
ax[0].errorbar(lc.train_size,lc.train_MAE_mean,yerr=lc.train_MAE_sd,marker="s",color=O,label="training",capsize=2)
ax[0].set(xlabel="Training-set size",ylabel="MAE (eV)",title="(a) Learning curve",ylim=(-0.03,0.68)); ax[0].legend(frameon=False,loc="center right")
lab=["Random\nhold-out","Chem.-system\n-out CV","Zn\nout","Oxides\nout","Zn oxides\nout"]; v=[0.44,0.43,0.56,1.03,0.72]; n=[431,1723,120,491,29]
c=[B,B,O,O,O]
bars=ax[1].bar(range(5),v,color=c)
for i,(a,b) in enumerate(zip(v,n)): ax[1].text(i,a+0.02,f"{a:.2f}\n(n={b})",ha="center",fontsize=8.5)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(lab,fontsize=8.5); ax[1].set(ylabel="MAE (eV)",title="(b) Validation scheme",ylim=(0,1.3))
plt.tight_layout(); plt.savefig("figs/Fig3_stress_learning.png"); plt.close()
# Fig 4: benchmark
d=pd.read_csv("/home/claude/rev2/literature_validation_predictions.csv")
d["err"]=d.Eg_pred-d.Eg_exp_eV
fig,ax=plt.subplots(1,2,figsize=(7.4,3.9),gridspec_kw={"width_ratios":[1,1.1]})
ds=sorted(d.dopant.unique()); cm=plt.get_cmap("tab20")
for i,k in enumerate(ds):
    s=d[d.dopant==k]; ax[0].scatter(s.Eg_exp_eV,s.Eg_pred,s=22,color=cm(i),label=k,edgecolor="k",linewidth=0.3)
ax[0].plot([2.6,3.6],[2.6,3.6],"k--",lw=0.8); ax[0].axhline(d.Eg_exp_eV.mean(),color=GR,lw=0.8,ls=":")
ax[0].set(xlim=(2.6,3.6),ylim=(2.6,3.6),xlabel="Published gap (eV)",ylabel="Predicted gap (eV)",title="(a) 54 benchmark values")
ax[0].legend(ncol=3,frameon=False,fontsize=7.5,loc="upper left",bbox_to_anchor=(0,-0.2),columnspacing=0.8,handletextpad=0.1)

pdp=pd.read_csv("/home/claude/rev2/R_per_dopant_CI.csv").sort_values("MAE")
y=np.arange(len(pdp))
for i,r in enumerate(pdp.itertuples()):
    col=B if r.n>=5 else GR
    ax[1].errorbar(r.MAE,i,xerr=[[r.MAE-r.lo],[r.hi-r.MAE]],fmt="o",color=col,capsize=2)
ax[1].axvline(0.156,color=O,ls="--",lw=1); ax[1].text(0.17,0,"constant 0.16",color=O,fontsize=8.5,va="center")
ax[1].set_yticks(y); ax[1].set_yticklabels([f"{r.dopant} (n={r.n})" for r in pdp.itertuples()],fontsize=8.5)
ax[1].set(xlabel="MAE (eV), paper-level 95% CI",title="(b) Error by dopant",xlim=(0,0.62))
plt.tight_layout(); plt.savefig("figs/Fig4_benchmark.png"); plt.close()
# Fig 5 stability
p=pd.read_csv(H7+"H7_stability_per_model.csv")
fig,ax=plt.subplots(1,2,figsize=(7.4,3.3),gridspec_kw={"width_ratios":[1.2,1]})
sch=[x for k in ["75%","bootstrap","full"] for x in p.scheme.unique() if x.startswith(k)]; short=["75% subsample","Bootstrap","Full, new seed"]
for i,sname in enumerate(sch):
    v=p[p.scheme==sname].MAE.values
    ax[0].scatter(np.full(len(v),i)+np.random.RandomState(0).uniform(-.12,.12,len(v)),v,s=16,color=B,alpha=.8)
    ax[0].hlines(np.median(v),i-.25,i+.25,color="k")
ax[0].scatter([-0.6],[0.186],marker="*",s=110,color=G,zorder=5,label="final model (0.186)")
ax[0].axhline(0.156,color=O,ls="--",lw=1,label="constant (0.156)")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(short,fontsize=9); ax[0].set_xlim(-0.9,2.5)
ax[0].set(ylabel="Benchmark MAE (eV)",title="(a) 60 refits"); ax[0].legend(frameon=False,fontsize=8.5,loc="upper right")
ax[1].scatter(p.holdout_MAE,p.MAE,s=14,color=B,alpha=.7); ax[1].axhline(0.156,color=O,ls="--",lw=1)
ax[1].set(xlabel="Hold-out MAE (eV)",ylabel="Benchmark MAE (eV)",title="(b) vs hold-out MAE")
plt.tight_layout(); plt.savefig("figs/Fig5_stability.png"); plt.close()
