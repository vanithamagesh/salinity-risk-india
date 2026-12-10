import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig12_state_coast_profile.png"

import os

rw = pd.read_csv(DD+"/risk_wells.csv")
rw["width"] = rw.risk_p95 - rw.risk_p05
print(rw.state.value_counts())
print(pd.crosstab(rw.risk_class, pd.cut(rw.width,[-1,0.1,0.3,1.1])))
print(rw.lon.min(), rw.lon.max(), rw.lat.min(), rw.lat.max())
try:
    import shapely; print("shapely", shapely.__version__)
except Exception as e: print(e)
try:
    import scipy; print("scipy", scipy.__version__)
except Exception as e: print(e)

from scipy.spatial import cKDTree
g = json.load(open(CS+"/ne_10m_land.geojson"))
best=None
for ft in g["features"]:
    geom=ft["geometry"]; polys=geom["coordinates"] if geom["type"]=="MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        a=np.asarray(poly[0])[:,:2]
        if (np.abs(a[:,0]-77.54)+np.abs(a[:,1]-8.08)).min()<0.2:
            if best is None or len(a)>len(best): best=a
ring=best; print(len(ring))
def near(p): return int(np.argmin((ring[:,0]-p[0])**2+(ring[:,1]-p[1])**2))
iA=near((68.2,23.6)); iB=near((89.05,21.7)); iK=near((77.54,8.08)); print(iA,iB,iK, ring[iA],ring[iB],ring[iK])

seg = ring[iB:iA+1][::-1].copy()
def proj(lon,lat): return np.c_[np.asarray(lon)*111.32*np.cos(np.deg2rad(lat)), np.asarray(lat)*110.57]
def rdp(P, eps):
    keep=np.zeros(len(P),bool); keep[0]=keep[-1]=True; stack=[(0,len(P)-1)]
    while stack:
        s,e=stack.pop()
        if e<=s+1: continue
        a,b=P[s],P[e]; d=b-a; L=np.hypot(*d)
        seg_=P[s+1:e]
        dist=np.abs(d[0]*(seg_[:,1]-a[1])-d[1]*(seg_[:,0]-a[0]))/L if L>0 else np.hypot(*(seg_-a).T)
        i=np.argmax(dist)
        if dist[i]>eps: k=s+1+i; keep[k]=True; stack+=[(s,k),(k,e)]
    return P[keep]
Pk = proj(seg[:,0],seg[:,1])
for eps in (2,5,10):
    S=rdp(Pk,eps); print(eps, len(S), round(np.hypot(*np.diff(S,axis=0).T).sum()))
print("raw", round(np.hypot(*np.diff(Pk,axis=0).T).sum()))

S = rdp(Pk,10)
segl = np.hypot(*np.diff(S,axis=0).T); cum=np.r_[0,np.cumsum(segl)]
dense=[];dkm=[]
for i in range(len(S)-1):
    n=max(2,int(np.ceil(segl[i]))); t=np.linspace(0,1,n,endpoint=False)
    dense.append(S[i]+t[:,None]*(S[i+1]-S[i])); dkm.append(cum[i]+t*segl[i])
dense=np.vstack(dense+[S[-1:]]); dkm=np.r_[np.concatenate(dkm),cum[-1]]
tree=cKDTree(dense)
mw = rw[~rw.state.isin(["Andaman & Nicobar Islands","Tripura","Assam"])].copy()
dd, ii = tree.query(proj(mw.lon.values, mw.lat.values))
mw["along"]=dkm[ii]; mw["perp"]=dd
print(len(mw), mw.perp.describe().round(1).to_dict())
print(mw.groupby("state").along.describe(percentiles=[.05,.5,.95]).round(0).sort_values("50%"))

rw["newt"] = (rw.risk_class.isin(["moderate","high"]) & (rw.observed_saline_share==0)).astype(int)
print("new targets", rw.newt.sum(), "expected total", rw.risk_mean.sum().round(1))
print(rw.groupby("state").agg(n=("risk_mean","size"), E=("risk_mean","sum"), V=("risk_mean", lambda r: (r*(1-r)).sum()), A=("observed_saline_share","sum"), newt=("newt","sum"), mod=("risk_class", lambda c:(c=="moderate").sum()), hi=("risk_class", lambda c:(c=="high").sum())).assign(sd=lambda d: np.sqrt(d.V)).round(1).sort_values("E",ascending=False))
and_ = rw[rw.state=="Andaman & Nicobar Islands"]; print("Andaman E", and_.risk_mean.sum().round(1), (and_.risk_class!="low").sum())

pd.set_option("display.width",200)
st = rw.groupby("state").agg(n=("risk_mean","size"), E=("risk_mean","sum"), V=("risk_mean", lambda r: (r*(1-r)).sum()), A=("observed_saline_share","sum"), newt=("newt","sum")).assign(sd=lambda d: np.sqrt(d.V))
print(st.round(1).sort_values("E",ascending=False).head(9).to_string())

from matplotlib.collections import LineCollection
import matplotlib.gridspec as gridspec
mw = rw[~rw.state.isin(["Andaman & Nicobar Islands","Tripura","Assam"])].copy()
dd_, ii_ = tree.query(proj(mw.lon.values, mw.lat.values)); mw["along"]=dkm[ii_]
LTOT=dkm[-1]
main=["Gujarat","Maharashtra","Karnataka","Kerala","Tamil Nadu","Andhra Pradesh","Odisha","West Bengal"]
seq=["Gujarat","Dadra & Nagar Haveli and Daman & Diu","Maharashtra","Goa","Karnataka","Kerala","Tamil Nadu","Andhra Pradesh","Odisha","West Bengal"]
q=mw.groupby("state").along.quantile([0.03,0.97]).unstack()
bounds=[(q.loc[a,0.97]+q.loc[b,0.03])/2 for a,b in zip(seq[:-1],seq[1:])]
edges=[0]+bounds+[LTOT]
print([round(b) for b in bounds])
fig=plt.figure(figsize=(7.2,6.9))
gs=gridspec.GridSpec(3,2,height_ratios=[1.35,1.0,0.8],width_ratios=[0.9,1.1],hspace=0.42,wspace=0.30)

ax=fig.add_subplot(gs[0,0]); land_patch(ax,(67.5,90.5,7.3,25.0))
ll=np.c_[S[:,0]/(111.32*np.cos(np.deg2rad(S[:,1]/110.57))), S[:,1]/110.57]
pts=ll.reshape(-1,1,2); segs=np.concatenate([pts[:-1],pts[1:]],axis=1)
lc=LineCollection(segs,cmap="viridis",norm=plt.Normalize(0,LTOT),lw=2.2,zorder=5); lc.set_array(cum[:-1]); ax.add_collection(lc)
for km in range(0,7001,1000):
    j=np.searchsorted(dkm,km); lon_=dense[j,0]/(111.32*np.cos(np.deg2rad(dense[j,1]/110.57))); lat_=dense[j,1]/110.57
    ax.plot(lon_,lat_,"o",ms=3.2,mfc="white",mec="black",mew=0.6,zorder=6)
    off={0:(0.4,0.5),1000:(-2.6,-0.2),2000:(-3.0,0),3000:(-3.0,0),4000:(0.5,-0.3),5000:(0.5,-0.4),6000:(0.5,-0.4),7000:(0.4,0.4)}[km]
    ax.text(lon_+off[0],lat_+off[1],f"{km:,} km" if km in (0,7000) else f"{km:,}",fontsize=8,va="center",zorder=7)
geo_ticks(ax,[70,75,80,85,90],[10,15,20,25])
ax.set_title("(a) Coastline unrolled from Gujarat to West Bengal",fontsize=9,loc="left")

axd=fig.add_subplot(gs[0,1])
st8=st.loc[main].sort_values("E")
y=np.arange(len(st8))
axd.errorbar(st8.E,y,xerr=1.96*st8.sd,fmt="o",ms=4.5,color="#B2182B",ecolor="#B2182B",elinewidth=1.0,capsize=2.5,zorder=4,label="Monte Carlo model (95% range)")
axd.plot(st8.A,y,"D",ms=4.2,mfc="white",mec="black",mew=0.8,zorder=5,label="Saline share of past records")
axd.set_yticks(y); axd.set_yticklabels(st8.index); axd.set_xlim(-8,300)
axd.set_xlabel("Expected saline results in one sampling round")
axd.legend(loc="lower right",fontsize=8,frameon=False,handletextpad=0.3)
axd.grid(axis="x",color="#E0E0E0",lw=0.5); axd.set_axisbelow(True)
axd.set_title("(b) Expected saline results by state",fontsize=9,loc="left")

axs=fig.add_subplot(gs[1,:])
o=mw.sort_values("risk_mean")
sc=axs.scatter(o.along,o.coast_km,c=o.risk_mean,cmap="YlOrRd",vmin=0,vmax=0.8,s=4,lw=0.1,edgecolors="#606060",zorder=3)
axs.set_xlim(0,LTOT); axs.set_ylim(102,-2); axs.set_ylabel("Distance from\nthe sea (km)")
for b in bounds: axs.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=2)
for s_ in main:
    i=seq.index(s_); xm=(edges[i]+edges[i+1])/2
    axs.text(xm,-6,s_,ha="center",va="bottom",fontsize=8)
axs.set_xticklabels([])
axs.set_title("(c) Mean risk of each well along the unrolled coast",fontsize=9,loc="left",pad=14)
cax=axs.inset_axes([1.012,0.0,0.012,1.0]); cb=fig.colorbar(sc,cax=cax,extend="max"); cb.set_ticks([0,0.2,0.4,0.6,0.8]); cb.ax.tick_params(labelsize=8,length=2); cb.outline.set_linewidth(0.5)
cb.set_label("Mean risk",fontsize=8)

axp=fig.add_subplot(gs[2,:],sharex=axs)
binw=100; bins=np.arange(0,LTOT+binw,binw); mw["bin"]=np.digitize(mw.along,bins)-1
pr=mw.groupby("bin").agg(n=("risk_class","size"),mod=("risk_class",lambda c:(c=="moderate").mean()*100),hi=("risk_class",lambda c:(c=="high").mean()*100))
pr=pr[pr.n>=10]; xc=bins[pr.index]+binw/2
axp.bar(xc,pr["mod"],width=binw*0.9,color="#F28E3C",ec="none",label="Moderate (0.10 to 0.50)")
axp.bar(xc,pr["hi"],bottom=pr["mod"],width=binw*0.9,color="#A50F2D",ec="none",label="High (above 0.50)")
for b in bounds: axp.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=0)
axp.set_ylim(0,100); axp.set_ylabel("Wells (%)"); axp.set_xlabel("Distance along the coastline from the Gujarat border (km)")
axp.legend(loc="upper right",ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(1.0,1.18))
axp.set_title("(d) Share of moderate-risk and high-risk wells in 100-km sections",fontsize=9,loc="left")
print("bins kept",len(pr),"of",mw.bin.nunique(), "max share", (pr["mod"]+pr["hi"]).max().round(1))

finish(fig,"Fig12_coast_profile_v1.png",7.2)

fig=plt.figure(figsize=(7.2,6.9))
gs=gridspec.GridSpec(3,2,height_ratios=[1.35,1.0,0.8],width_ratios=[0.9,1.1],hspace=0.45,wspace=0.30)
ax=fig.add_subplot(gs[0,0]); land_patch(ax,(67.5,90.5,7.3,25.0))
lc=LineCollection(segs,cmap="viridis",norm=plt.Normalize(0,LTOT),lw=2.4,zorder=5); lc.set_array(cum[:-1]); ax.add_collection(lc)
offs={0:(0.5,0.6,"left"),1000:(-0.6,-0.5,"right"),2000:(-0.6,0,"right"),3000:(-0.6,0,"right"),4000:(0.6,-0.4,"left"),5000:(0.6,-0.3,"left"),6000:(0.6,-0.5,"left"),7000:(-0.3,0.9,"right")}
for km in range(0,7001,1000):
    j=np.searchsorted(dkm,km); lon_=dense[j,0]/(111.32*np.cos(np.deg2rad(dense[j,1]/110.57))); lat_=dense[j,1]/110.57
    ax.plot(lon_,lat_,"o",ms=3.4,mfc="white",mec="black",mew=0.6,zorder=6)
    dx,dy,ha=offs[km]
    ax.text(lon_+dx,lat_+dy,f"{km:,} km" if km in (0,7000) else f"{km:,}",fontsize=8,va="center",ha=ha,zorder=7)
geo_ticks(ax,[70,75,80,85,90],[10,15,20,25])
ax.set_title("(a) Coastline unrolled from Gujarat to West Bengal",fontsize=9,loc="left")
axd=fig.add_subplot(gs[0,1])
axd.errorbar(st8.E,y,xerr=1.96*st8.sd,fmt="o",ms=4.5,color="#B2182B",ecolor="#B2182B",elinewidth=1.0,capsize=2.5,zorder=4,label="Monte Carlo model (95% range)")
axd.plot(st8.A,y,"D",ms=4.2,mfc="white",mec="black",mew=0.8,zorder=5,label="Saline share of past records")
axd.set_yticks(y); axd.set_yticklabels(st8.index); axd.set_xlim(-8,310)
axd.set_xlabel("Expected saline results in one sampling round")
axd.legend(loc="lower right",fontsize=8,frameon=False,handletextpad=0.3)
axd.grid(axis="x",color="#E0E0E0",lw=0.5); axd.set_axisbelow(True)
axd.set_title("(b) Expected saline results by state",fontsize=9,loc="left")
axs=fig.add_subplot(gs[1,:])
sc=axs.scatter(o.along,o.coast_km,c=o.risk_mean,cmap="YlOrRd",vmin=0,vmax=0.8,s=4,lw=0.1,edgecolors="#606060",zorder=3)
axs.set_xlim(0,LTOT); axs.set_ylim(102,-2); axs.set_ylabel("Distance from\nthe sea (km)")
for b in bounds: axs.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=2)
lift={"Karnataka":-17}
for s_ in main:
    i=seq.index(s_); xm=(edges[i]+edges[i+1])/2
    axs.text(xm,-5+lift.get(s_,0),s_,ha="center",va="bottom",fontsize=8)
axs.tick_params(labelbottom=False)
axs.set_title("(c) Mean risk of each well along the unrolled coast",fontsize=9,loc="left",pad=26)
cax=axs.inset_axes([1.012,0.0,0.012,1.0]); cb=fig.colorbar(sc,cax=cax,extend="max"); cb.set_ticks([0,0.2,0.4,0.6,0.8]); cb.ax.tick_params(labelsize=8,length=2); cb.outline.set_linewidth(0.5)
cb.set_label("Mean risk",fontsize=8)
axp=fig.add_subplot(gs[2,:],sharex=axs)
axp.bar(xc,pr["mod"],width=binw*0.9,color="#F28E3C",ec="none",label="Moderate (0.10 to 0.50)")
axp.bar(xc,pr["hi"],bottom=pr["mod"],width=binw*0.9,color="#A50F2D",ec="none",label="High (above 0.50)")
for b in bounds: axp.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=0)
axp.set_ylim(0,100); axp.set_ylabel("Wells (%)"); axp.set_xlabel("Distance along the coastline from the Gujarat border (km)")
axp.set_xticks(range(0,7001,1000)); axp.set_xticklabels([f"{k:,}" for k in range(0,7001,1000)])
axp.legend(loc="upper left",ncol=1,fontsize=8,frameon=False,bbox_to_anchor=(0.30,0.98))
axp.set_title("(d) Share of moderate-risk and high-risk wells in 100-km sections",fontsize=9,loc="left")

finish(fig,"Fig11_state_coast_profile_v7.png",7.2)

import re as _re
code_prev = None
fig=plt.figure(figsize=(7.2,7.0))
gs=gridspec.GridSpec(3,2,height_ratios=[1.35,1.0,0.8],width_ratios=[0.9,1.1],hspace=0.55,wspace=0.42)
ax=fig.add_subplot(gs[0,0]); land_patch(ax,(67.5,90.5,7.3,25.0))
lc=LineCollection(segs,cmap="viridis",norm=plt.Normalize(0,LTOT),lw=2.4,zorder=5); lc.set_array(cum[:-1]); ax.add_collection(lc)
for km in range(0,7001,1000):
    j=np.searchsorted(dkm,km); lon_=dense[j,0]/(111.32*np.cos(np.deg2rad(dense[j,1]/110.57))); lat_=dense[j,1]/110.57
    ax.plot(lon_,lat_,"o",ms=3.4,mfc="white",mec="black",mew=0.6,zorder=6)
    dx,dy,ha=offs[km]
    ax.text(lon_+dx,lat_+dy,f"{km:,} km" if km in (0,7000) else f"{km:,}",fontsize=8,va="center",ha=ha,zorder=7)
geo_ticks(ax,[70,75,80,85,90],[10,15,20,25])
ax.set_title("(a) Coastline unrolled from Gujarat to West Bengal",fontsize=9,loc="left")
axd=fig.add_subplot(gs[0,1])
axd.errorbar(st8.E,y,xerr=1.96*st8.sd,fmt="o",ms=4.5,color="#B2182B",ecolor="#B2182B",elinewidth=1.0,capsize=2.5,zorder=4,label="Monte Carlo model (95% range)")
axd.plot(st8.A,y,"D",ms=4.2,mfc="white",mec="black",mew=0.8,zorder=5,label="Saline share of past records")
axd.set_yticks(y); axd.set_yticklabels(st8.index); axd.set_xlim(-8,310)
axd.set_xlabel("Expected saline results in one sampling round")
axd.legend(loc="lower right",fontsize=8,frameon=False,handletextpad=0.3)
axd.grid(axis="x",color="#E0E0E0",lw=0.5); axd.set_axisbelow(True)
axd.set_title("(b) Expected saline results by state",fontsize=9,loc="left")
axs=fig.add_subplot(gs[1,:])
sc=axs.scatter(o.along,o.coast_km,c=o.risk_mean,cmap="YlOrRd",vmin=0,vmax=0.8,s=4,lw=0.1,edgecolors="#606060",zorder=3)
axs.set_xlim(0,LTOT); axs.set_ylim(102,-2); axs.set_ylabel("Distance from\nthe sea (km)")
for b in bounds: axs.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=2)
shift={"Karnataka":-40,"Kerala":50}
for s_ in main:
    i=seq.index(s_); xm=(edges[i]+edges[i+1])/2+shift.get(s_,0)
    axs.text(xm,-5,s_,ha="center",va="bottom",fontsize=8)
axs.tick_params(labelbottom=False)
axs.set_title("(c) Mean risk of each well along the unrolled coast",fontsize=9,loc="left",pad=16)
cax=axs.inset_axes([1.012,0.0,0.012,1.0]); cb=fig.colorbar(sc,cax=cax,extend="max"); cb.set_ticks([0,0.2,0.4,0.6,0.8]); cb.ax.tick_params(labelsize=8,length=2); cb.outline.set_linewidth(0.5)
cb.set_label("Mean risk",fontsize=8)
axp=fig.add_subplot(gs[2,:],sharex=axs)
axp.bar(xc,pr["mod"],width=binw*0.9,color="#F28E3C",ec="none",label="Moderate (0.10 to 0.50)")
axp.bar(xc,pr["hi"],bottom=pr["mod"],width=binw*0.9,color="#A50F2D",ec="none",label="High (above 0.50)")
for b in bounds: axp.axvline(b,color="#505050",lw=0.6,ls=(0,(3,2)),zorder=0)
axp.set_ylim(0,100); axp.set_ylabel("Wells (%)"); axp.set_xlabel("Distance along the coastline from the Gujarat border (km)")
axp.set_xticks(range(0,7001,1000)); axp.set_xticklabels([f"{k:,}" for k in range(0,7001,1000)])
axp.legend(loc="upper left",ncol=1,fontsize=8,frameon=False,bbox_to_anchor=(0.30,0.98))
axp.set_title("(d) Share of moderate-risk and high-risk wells in 100-km sections",fontsize=9,loc="left")

finish(fig,"Fig11_state_coast_profile_v7.png",7.2)
print("bins with >=10 wells:",len(pr))
