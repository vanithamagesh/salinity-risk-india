import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig11_priority_hex.png"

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

import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
box=(67.9,89.6,7.7,24.7); GS=62
m = rw[(rw.lon<=box[1])]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.55),gridspec_kw=dict(wspace=0.06))
res={}
for k,(ax,col,cmapn,lab) in enumerate(zip(axs,["risk_mean","newt"],["YlOrRd","PuBu"],
        ["Expected saline results per hexagon\n(one pre-monsoon round)","Moderate-risk and high-risk wells\nwithout a saline record per hexagon"])):
    land_patch(ax,box)
    cm=plt.get_cmap(cmapn).copy(); cm.set_under("#D4D4D4")
    vmax = 12 if k==0 else 12
    hb=ax.hexbin(m.lon,m.lat,C=m[col],reduce_C_function=np.sum,gridsize=GS,extent=box,mincnt=1,
                 cmap=cm,vmin=0.5,vmax=vmax,linewidths=0.15,edgecolors="#6E6E6E",zorder=3)
    ax.set_xlim(box[0],box[1]); ax.set_ylim(box[2],box[3])
    res[col]=hb.get_array()
    geo_ticks(ax,[70,75,80,85],[10,15,20],labely=(k==0))
    cax=ax.inset_axes([0.50,0.10,0.44,0.035])
    cb=fig.colorbar(hb,cax=cax,orientation="horizontal",extend="max",ticks=[0.5,3,6,9,12])
    cb.ax.set_xticklabels(["0.5","3","6","9","12"]); cb.ax.tick_params(labelsize=8,length=2,width=0.5); cb.outline.set_linewidth(0.5)
    cax.set_title(lab,fontsize=8,pad=3,loc="center")
    ax.text(0.03,0.96,"(a)" if k==0 else "(b)",transform=ax.transAxes,va="top",fontsize=9)
    ax.text(0.03,0.04 if k==0 else 0.04,"Grey: wells present, value below 0.5" if k==0 else "Grey: wells present, none in this group",transform=ax.transAxes,fontsize=8,va="bottom")
for c,a in res.items():
    a=np.sort(a)[::-1]; n=len(a); top=int(np.ceil(0.1*n))
    print(c, "hexes",n,"sum",a.sum().round(1),"top10% hexes share",(a[:top].sum()/a.sum()).round(3),"max",a.max().round(1), "hexes>=0.5",(a>=0.5).sum())

finish(fig,"Fig10_priority_hex_v1.png",7.2)

GS=46
fig,axs=plt.subplots(1,2,figsize=(7.2,4.05),gridspec_kw=dict(wspace=0.05))
res={}
for k,(ax,col,cmapn,lab) in enumerate(zip(axs,["risk_mean","newt"],["YlOrRd","PuBu"],
        ["Expected saline results per hexagon","Moderate-risk and high-risk wells without\na saline record, per hexagon"])):
    land_patch(ax,box)
    cm=plt.get_cmap(cmapn).copy(); cm.set_under("#D4D4D4")
    hb=ax.hexbin(m.lon,m.lat,C=m[col],reduce_C_function=np.sum,gridsize=GS,extent=box,mincnt=1,
                 cmap=cm,vmin=0.5,vmax=16 if k==0 else 24,linewidths=0.2,edgecolors="#5A5A5A",zorder=3)
    ax.set_xlim(box[0],box[1]); ax.set_ylim(box[2],box[3])
    res[col]=hb.get_array()
    geo_ticks(ax,[70,75,80,85],[10,15,20],labely=(k==0))
    cax=ax.inset_axes([0.08,-0.20,0.84,0.035])
    tk=[0.5,4,8,12,16] if k==0 else [0.5,6,12,18,24]
    cb=fig.colorbar(hb,cax=cax,orientation="horizontal",extend="max",ticks=tk)
    cb.ax.set_xticklabels([f"{t:g}" for t in tk]); cb.ax.tick_params(labelsize=8,length=2,width=0.5); cb.outline.set_linewidth(0.5)
    cax.set_xlabel(lab,fontsize=8,labelpad=3)
    ax.text(0.03,0.96,"(a)" if k==0 else "(b)",transform=ax.transAxes,va="top",fontsize=9)
for c,a in res.items():
    a=np.sort(a)[::-1]; n=len(a); top=int(np.ceil(0.1*n))
    print(c, "hexes",n,"sum",a.sum().round(1),"top10% share",(a[:top].sum()/a.sum()).round(3),"max",a.max().round(1),"n>=0.5",(a>=0.5).sum())

finish(fig,"Fig10_priority_hex_v1.png",7.2)

fig,axs=plt.subplots(1,2,figsize=(7.2,4.15),gridspec_kw=dict(wspace=0.05))
for k,(ax,col,cmapn,lab,tt) in enumerate(zip(axs,["risk_mean","newt"],["YlOrRd","PuBu"],
        ["Expected saline results per hexagon","Wells without a saline record per hexagon"],
        ["(a) Expected saline results in one sampling round","(b) Moderate-risk and high-risk wells never found saline"])):
    land_patch(ax,box)
    cm=plt.get_cmap(cmapn).copy(); cm.set_under("#D4D4D4")
    hb=ax.hexbin(m.lon,m.lat,C=m[col],reduce_C_function=np.sum,gridsize=GS,extent=box,mincnt=1,
                 cmap=cm,vmin=0.5,vmax=16 if k==0 else 24,linewidths=0.2,edgecolors="#5A5A5A",zorder=3)
    ax.set_xlim(box[0],box[1]); ax.set_ylim(box[2],box[3])
    geo_ticks(ax,[70,75,80,85],[10,15,20],labely=(k==0))
    cax=ax.inset_axes([0.08,-0.19,0.84,0.035])
    tk=[0.5,4,8,12,16] if k==0 else [0.5,6,12,18,24]
    cb=fig.colorbar(hb,cax=cax,orientation="horizontal",extend="max",ticks=tk)
    cb.ax.set_xticklabels([f"{t:g}" for t in tk]); cb.ax.tick_params(labelsize=8,length=2,width=0.5); cb.outline.set_linewidth(0.5)
    cax.set_xlabel(lab,fontsize=8,labelpad=3)
    ax.set_title(tt,fontsize=9,loc="left")

finish(fig,"Fig10_priority_hex_v7.png",7.2)

hb0=plt.figure(); a0=hb0.add_subplot(); h=a0.hexbin(m.lon,m.lat,C=m.risk_mean,reduce_C_function=np.sum,gridsize=GS,extent=box,mincnt=1); h2=a0.hexbin(m.lon,m.lat,C=m.newt,reduce_C_function=np.sum,gridsize=GS,extent=box,mincnt=1)
off=h.get_offsets(); v=h.get_array(); v2=h2.get_array(); plt.close(hb0)
top=np.argsort(v)[::-1][:5]; print(np.c_[off[top],v[top]].round(2)); top2=np.argsort(v2)[::-1][:5]; print(np.c_[off[top2],v2[top2]].round(2))
