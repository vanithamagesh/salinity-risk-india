import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig09_mc_diagnostics.png"
import os

cw=pd.read_csv(MC+"/coastal_wells_v1.csv"); rw=pd.read_csv(DD+"/risk_wells.csv")
P=np.concatenate([np.load(f"{MC}/draws/draws_model_{m:02d}.npy") for m in range(1,21)],axis=0)
print(P.shape, P.dtype, (cw.well_key.values==rw.well_key.values).all())
rm=P.mean(0); print("max |mean - risk_wells|", np.abs(rm-rw.risk_mean.values).max().round(5))

rng=np.random.default_rng(2026)
r=rw.risk_mean.values; order=np.argsort(-r,kind="stable"); top=order[:789]
def campaign(idx, reps=20):
    Pt=P[:,idx].astype(np.float64)
    exp_d=Pt.sum(1)
    cnt=np.concatenate([(rng.random(Pt.shape)<Pt).sum(1) for _ in range(reps)])
    return exp_d,cnt
res={}
for nm,idx in (("top789",top),("all",np.arange(P.shape[1]))):
    e,c=campaign(idx)
    ind_mu=r[idx].sum(); ind_sd=np.sqrt((r[idx]*(1-r[idx])).sum())
    res[nm]=dict(mean=c.mean(), lo=np.percentile(c,2.5), hi=np.percentile(c,97.5), sd=c.std(),
                 draw_mean_lo=np.percentile(e,2.5), draw_mean_hi=np.percentile(e,97.5),
                 ind_mu=ind_mu, ind_lo=ind_mu-1.96*ind_sd, ind_hi=ind_mu+1.96*ind_sd, ind_sd=ind_sd)
print(pd.DataFrame(res).round(1))

e,_=campaign(top,1); em=e.reshape(20,100)
print("expected count: between-model sd", em.mean(1).std(ddof=1).round(1), "within-model sd", em.std(1,ddof=1).mean().round(1))

Pm=P.reshape(20,100,-1).mean(1)
ov=[];same=[];nh=[];near=[]
cls=lambda x: np.digitize(x,[0.10,0.50])
for k in range(200):
    a=rng.permutation(20); A=Pm[a[:10]].mean(0); B=Pm[a[10:]].mean(0)
    tA=set(np.argsort(-A)[:789]); tB=set(np.argsort(-B)[:789]); ov.append(len(tA&tB)/789)
    same.append((cls(A)==cls(B)).mean()); nh+= [(A>0.5).sum(),(B>0.5).sum()]
    nb=(np.abs(r-0.10)<0.02)|(np.abs(r-0.50)<0.05); near.append((cls(A)[nb]!=cls(B)[nb]).mean())
nbmask=(np.abs(r-0.10)<0.02)|(np.abs(r-0.50)<0.05)
print("top789 overlap between halves: median",np.median(ov).round(3),"2.5-97.5",np.percentile(ov,[2.5,97.5]).round(3))
print("same class between halves: median",np.median(same).round(4), np.percentile(same,[2.5,97.5]).round(4))
print("n high per half-run: median",np.median(nh),"range",np.percentile(nh,[2.5,97.5]))
print("wells near cut-offs",nbmask.sum(),"share changing class between halves: median",np.median(near).round(3))

full=set(top); ovf=[]
for k in range(200):
    a=rng.permutation(20)[:10]; ovf.append(len(set(np.argsort(-Pm[a].mean(0))[:789])&full)/789)
print("top789 overlap of a 10-model run with the 20-model list: median",np.median(ovf).round(3))

by=pd.read_csv(MC+"/mc_draws_by_year_v1.csv")
yr=by.groupby("rain_year").agg(n=("draw","size"),risk=("coastal_mean_risk","mean"),nhi=("n_wells_above_050","mean"),nhi_lo=("n_wells_above_050","min"),nhi_hi=("n_wells_above_050","max")).round(4)
print(yr.to_string())

from itertools import product
tot=by.coastal_mean_risk.var(); yrv=by.groupby("rain_year").coastal_mean_risk.transform("mean").var(); mv=by.groupby("model").coastal_mean_risk.transform("mean").var()
print("var share rainfall year",round(yrv/tot,3),"model",round(mv/tot,3))
cv_=pd.read_csv(MC+"/mc_convergence_v1.csv")
print(cv_.groupby("draws").agg(mac=("mean_abs_change_risk","median"),p99=("p99_abs_change_risk","median"),same=("share_same_class","median"),nh_lo=("n_high","min"),nh_hi=("n_high","max")).round(4).to_string())

import matplotlib.gridspec as gridspec
cmods=pd.read_csv(MC+"/mc_convergence_models_v1.csv"); imp=pd.read_csv(MC+"/mc_importance_v1.csv")
g=cv_.groupby("draws")
fig=plt.figure(figsize=(7.2,8.2))
gs=gridspec.GridSpec(3,2,height_ratios=[1,0.95,1.15],hspace=0.62,wspace=0.32)

ax=fig.add_subplot(gs[0,0]); x=np.array(sorted(cv_.draws.unique()))[:-1]
for col,lab,c in (("mean_abs_change_risk","Mean over wells","#2166AC"),("p99_abs_change_risk","99th percentile over wells","#B2182B")):
    med=g[col].median().loc[x]; lo=g[col].min().loc[x]; hi=g[col].max().loc[x]
    ax.fill_between(x,lo,hi,color=c,alpha=0.18,lw=0); ax.plot(x,med,"o-",color=c,ms=3,lw=1,label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10,100,1000]); ax.set_xticklabels(["10","100","1,000"])
ax.set_xlabel("Number of draws"); ax.set_ylabel("Absolute change in risk\nfrom the 2,000-draw value")
ax.legend(fontsize=8,frameon=False,loc="lower left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Convergence with the number of draws",fontsize=9,loc="left")

ax=fig.add_subplot(gs[0,1])
ax.plot(cmods.models,cmods.share_same_class*100,"o-",color="#2166AC",ms=3,lw=1)
ax.set_xlabel("Number of bootstrap models"); ax.set_ylabel("Wells in their final class (%)")
ax.set_xticks([1,5,10,15,20]); ax.set_ylim(89,100.8); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Stability of risk classes",fontsize=9,loc="left")

ax=fig.add_subplot(gs[1,:])
ax.errorbar(yr.index,yr.nhi,yerr=[yr.nhi-yr.nhi_lo,yr.nhi_hi-yr.nhi],fmt="o",ms=3.5,color="#B2182B",ecolor="#E3A3A9",elinewidth=1.4,capsize=0)
ax.axhline(170,color="black",lw=0.8,ls=(0,(4,2))); ax.text(2024.6,170,"170 wells with mean\nrisk above 0.50",fontsize=8,va="center",ha="left")
ax.set_xlim(1994.3,2024.7); ax.set_xticks(range(1995,2025,5)); ax.set_ylim(60,420)
ax.set_xlabel("Rainfall year drawn"); ax.set_ylabel("Wells above 0.50\nin a single draw")
ax.grid(axis="y",color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) Number of high-probability wells in single draws, by rainfall year",fontsize=9,loc="left")

ax=fig.add_subplot(gs[2,0])
e,c=campaign(top,20)
ax.hist(c,bins=np.arange(230,390,5),color="#F4A582",ec="white",lw=0.4)
for v,ls in ((res["top789"]["lo"],"-"),(res["top789"]["hi"],"-")): ax.axvline(v,color="#B2182B",lw=1)
yl=ax.get_ylim()[1]
ax.annotate("",xy=(res["top789"]["ind_lo"],yl*0.93),xytext=(res["top789"]["ind_hi"],yl*0.93),arrowprops=dict(arrowstyle="|-|",lw=0.9,color="black",shrinkA=0,shrinkB=0,mutation_scale=3))
ax.text(312,yl*0.97,"Range assuming independence",ha="center",va="bottom",fontsize=8)
ax.set_ylim(0,yl*1.12)
ax.set_xlabel("Saline results among the 789 priority wells"); ax.set_ylabel("Simulated campaigns")
ax.set_title("(d) Campaign count with shared draws",fontsize=9,loc="left")

ax=fig.add_subplot(gs[2,1])
names={"nb_log_ec_idw":"Weighted EC, 10 nearest wells","elev_m":"Elevation","rain_mean":"Mean annual rainfall","lon":"Longitude","coast_km":"Distance from the sea",
"nb_log_ec_max":"Highest EC, 5 nearest wells","nb_saline_share":"Saline share, 10 nearest wells","lat":"Latitude","year":"Sampling year","rain_last":"Rainfall before sampling"}
im=imp.head(10)[::-1]; grp={"nb":"#1B7837","elev_m":"#B35806","rain_mean":"#B35806","coast_km":"#B35806","rain_last":"#B35806","lon":"#5E3C99","lat":"#5E3C99","year":"#5E3C99"}
cols=[grp["nb"] if k.startswith("nb") else grp[k] for k in im.input]
ax.barh(range(len(im)),im.auc_drop_mean,xerr=im.auc_drop_sd,color=cols,height=0.65,error_kw=dict(lw=0.7,capsize=1.5))
ax.set_yticks(range(len(im))); ax.set_yticklabels([names[k] for k in im.input]); ax.set_xlabel("Drop in AUC when permuted")
ax.set_xlim(0,0.095)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1B7837",label="Neighbouring wells"),Patch(color="#B35806",label="Environment"),Patch(color="#5E3C99",label="Location and time")],fontsize=8,frameon=False,loc="lower right")
ax.set_title("(e) Importance of the ten leading predictors",fontsize=9,loc="left")

finish(fig,"Fig11_mc_diagnostics_v8.png",7.2)

fig=plt.figure(figsize=(7.2,8.4))
outer=gridspec.GridSpec(3,1,height_ratios=[1,0.95,1.15],hspace=0.62)
r0=gridspec.GridSpecFromSubplotSpec(1,2,outer[0],wspace=0.32); r2=gridspec.GridSpecFromSubplotSpec(1,2,outer[2],wspace=0.95,width_ratios=[1,0.9])
ax=fig.add_subplot(r0[0])
for col,lab,c in (("mean_abs_change_risk","Mean over wells","#2166AC"),("p99_abs_change_risk","99th percentile over wells","#B2182B")):
    med=g[col].median().loc[x]; lo=g[col].min().loc[x]; hi=g[col].max().loc[x]
    ax.fill_between(x,lo,hi,color=c,alpha=0.18,lw=0); ax.plot(x,med,"o-",color=c,ms=3,lw=1,label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10,100,1000]); ax.set_xticklabels(["10","100","1,000"])
ax.set_xlabel("Number of draws"); ax.set_ylabel("Absolute change in risk\nfrom the 2,000-draw value")
ax.legend(fontsize=8,frameon=False,loc="lower left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Convergence with the number of draws",fontsize=9,loc="left")
ax=fig.add_subplot(r0[1])
ax.plot(cmods.models,cmods.share_same_class*100,"o-",color="#2166AC",ms=3,lw=1)
ax.set_xlabel("Number of bootstrap models"); ax.set_ylabel("Wells in their final class (%)")
ax.set_xticks([1,5,10,15,20]); ax.set_ylim(89,100.8); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Stability of risk classes",fontsize=9,loc="left")
ax=fig.add_subplot(outer[1])
ax.errorbar(yr.index,yr.nhi,yerr=[yr.nhi-yr.nhi_lo,yr.nhi_hi-yr.nhi],fmt="o",ms=3.5,color="#B2182B",ecolor="#E3A3A9",elinewidth=1.4,capsize=0,label="Mean and range over the draws of each year")
ax.axhline(170,color="black",lw=0.8,ls=(0,(4,2)),label="Wells with mean risk above 0.50 (170)")
ax.set_xlim(1994.3,2024.7); ax.set_xticks(range(1995,2025,5)); ax.set_ylim(60,490)
ax.legend(fontsize=8,frameon=False,loc="upper center",ncol=2)
ax.set_xlabel("Rainfall year drawn"); ax.set_ylabel("Wells above 0.50\nin a single draw")
ax.grid(axis="y",color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) Number of high-probability wells in single draws, by rainfall year",fontsize=9,loc="left")
ax=fig.add_subplot(r2[0])
ax.hist(c,bins=np.arange(230,390,5),color="#F4A582",ec="white",lw=0.4)
ax.axvline(res["top789"]["lo"],color="#B2182B",lw=1,label="95% range, shared draws"); ax.axvline(res["top789"]["hi"],color="#B2182B",lw=1)
yl=4100
ax.plot([res["top789"]["ind_lo"],res["top789"]["ind_hi"]],[yl*1.02]*2,color="black",lw=1.2,label="95% range, independent wells")
for v in (res["top789"]["ind_lo"],res["top789"]["ind_hi"]): ax.plot([v,v],[yl*0.98,yl*1.06],color="black",lw=1.2)
ax.set_ylim(0,yl*1.42); ax.legend(fontsize=8,frameon=False,loc="upper left")
ax.set_xlabel("Saline results among the 789 priority wells"); ax.set_ylabel("Simulated campaigns")
ax.set_title("(d) Campaign count with shared draws",fontsize=9,loc="left")
ax=fig.add_subplot(r2[1])
ax.barh(range(len(im)),im.auc_drop_mean,xerr=im.auc_drop_sd,color=cols,height=0.65,error_kw=dict(lw=0.7,capsize=1.5))
ax.set_yticks(range(len(im))); ax.set_yticklabels([names[k] for k in im.input]); ax.set_xlabel("Drop in AUC when permuted")
ax.set_xlim(0,0.095)
ax.legend(handles=[Patch(color="#1B7837",label="Neighbouring wells"),Patch(color="#B35806",label="Environment"),Patch(color="#5E3C99",label="Location and time")],fontsize=8,frameon=False,loc="lower right")
ax.set_title("(e) Ten leading predictors",fontsize=9,loc="left")

finish(fig,"Fig11_mc_diagnostics_v8.png",7.2)

_, camp = campaign(top,20)
fig=plt.figure(figsize=(7.2,8.4))
outer=gridspec.GridSpec(3,1,height_ratios=[1,0.95,1.15],hspace=0.62)
r0=gridspec.GridSpecFromSubplotSpec(1,2,outer[0],wspace=0.32); r2=gridspec.GridSpecFromSubplotSpec(1,2,outer[2],wspace=0.95,width_ratios=[1,0.9])
ax=fig.add_subplot(r0[0])
for col,lab,cc in (("mean_abs_change_risk","Mean over wells","#2166AC"),("p99_abs_change_risk","99th percentile over wells","#B2182B")):
    med=g[col].median().loc[x]; lo=g[col].min().loc[x]; hi=g[col].max().loc[x]
    ax.fill_between(x,lo,hi,color=cc,alpha=0.18,lw=0); ax.plot(x,med,"o-",color=cc,ms=3,lw=1,label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10,100,1000]); ax.set_xticklabels(["10","100","1,000"])
ax.set_xlabel("Number of draws"); ax.set_ylabel("Absolute change in risk\nfrom the 2,000-draw value")
ax.legend(fontsize=8,frameon=False,loc="lower left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Convergence with the number of draws",fontsize=9,loc="left")
ax=fig.add_subplot(r0[1])
ax.plot(cmods.models,cmods.share_same_class*100,"o-",color="#2166AC",ms=3,lw=1)
ax.set_xlabel("Number of bootstrap models"); ax.set_ylabel("Wells in their final class (%)")
ax.set_xticks([1,5,10,15,20]); ax.set_ylim(89,100.8); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Stability of risk classes",fontsize=9,loc="left")
ax=fig.add_subplot(outer[1])
ax.errorbar(yr.index,yr.nhi,yerr=[yr.nhi-yr.nhi_lo,yr.nhi_hi-yr.nhi],fmt="o",ms=3.5,color="#B2182B",ecolor="#E3A3A9",elinewidth=1.4,capsize=0,label="Mean and range over the draws of each year")
ax.axhline(170,color="black",lw=0.8,ls=(0,(4,2)),label="Wells with mean risk above 0.50 (170)")
ax.set_xlim(1994.3,2024.7); ax.set_xticks(range(1995,2025,5)); ax.set_ylim(60,490)
ax.legend(fontsize=8,frameon=False,loc="upper center",ncol=2)
ax.set_xlabel("Rainfall year drawn"); ax.set_ylabel("Wells above 0.50\nin a single draw")
ax.grid(axis="y",color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) Number of high-probability wells in single draws, by rainfall year",fontsize=9,loc="left")
ax=fig.add_subplot(r2[0])
ax.hist(camp,bins=np.arange(230,390,5),color="#F4A582",ec="white",lw=0.4)
ax.axvline(res["top789"]["lo"],color="#B2182B",lw=1,label="95% range, shared draws"); ax.axvline(res["top789"]["hi"],color="#B2182B",lw=1)
yl=ax.get_ylim()[1]
ax.plot([res["top789"]["ind_lo"],res["top789"]["ind_hi"]],[yl*1.04]*2,color="black",lw=1.2,label="95% range, independent wells")
for v in (res["top789"]["ind_lo"],res["top789"]["ind_hi"]): ax.plot([v,v],[yl*1.0,yl*1.08],color="black",lw=1.2)
ax.set_ylim(0,yl*1.45); ax.set_xlim(228,392); ax.legend(fontsize=8,frameon=False,loc="upper left")
ax.set_xlabel("Saline results among the 789 priority wells"); ax.set_ylabel("Simulated campaigns")
ax.set_title("(d) Campaign count with shared draws",fontsize=9,loc="left")
ax=fig.add_subplot(r2[1])
ax.barh(range(len(im)),im.auc_drop_mean,xerr=im.auc_drop_sd,color=cols,height=0.65,error_kw=dict(lw=0.7,capsize=1.5))
ax.set_yticks(range(len(im))); ax.set_yticklabels([names[k] for k in im.input]); ax.set_xlabel("Drop in AUC when permuted")
ax.set_xlim(0,0.095)
ax.legend(handles=[Patch(color="#1B7837",label="Neighbouring wells"),Patch(color="#B35806",label="Environment"),Patch(color="#5E3C99",label="Location and time")],fontsize=8,frameon=False,loc="lower right")
ax.set_title("(e) Ten leading predictors",fontsize=9,loc="left")

finish(fig,"Fig11_mc_diagnostics_v8.png",7.2)
print(np.percentile(camp,[2.5,97.5]), camp.mean().round(1))
