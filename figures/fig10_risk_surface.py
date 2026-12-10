import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig10_risk_surface.png"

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

from matplotlib.lines import Line2D

def land_mask(lon2, lat2, box):
    g=json.load(open(CS+"/ne_10m_land.geojson")); x0,x1,y0,y1=box
    pts=np.c_[lon2.ravel(),lat2.ravel()]; inside=np.zeros(len(pts),bool)
    for ft in g["features"]:
        geom=ft["geometry"]; polys=geom["coordinates"] if geom["type"]=="MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            a=np.asarray(poly[0])[:,:2]
            if a[:,0].max()<x0 or a[:,0].min()>x1 or a[:,1].max()<y0 or a[:,1].min()>y1: continue
            inside |= MPath(a).contains_points(pts)
    return inside.reshape(lon2.shape)
wtree=cKDTree(proj(rw.lon.values,rw.lat.values))
def surface(box,res=0.025,bw=12.0,maxd=15.0):
    lons=np.arange(box[0],box[1]+1e-9,res); lats=np.arange(box[2],box[3]+1e-9,res)
    L,A=np.meshgrid(lons,lats); P=proj(L.ravel(),A.ravel())
    lm=land_mask(L,A,box).ravel()
    out=np.full(len(P),np.nan)
    idx=np.where(lm)[0]
    nb=wtree.query_ball_point(P[idx],r=3*bw)
    dmin,_=wtree.query(P[idx])
    rv=rw.risk_mean.values; WP=proj(rw.lon.values,rw.lat.values)
    for j,(k,lst) in enumerate(zip(idx,nb)):
        if dmin[j]>maxd or not lst: continue
        d=np.hypot(*(WP[lst]-P[k]).T); w=np.exp(-0.5*(d/bw)**2)
        out[k]=(w*rv[lst]).sum()/w.sum()
    return lons,lats,out.reshape(L.shape)
import time; t=time.time()
BW=(68.0,77.8,8.0,24.6); BE=(76.8,89.4,7.9,22.9)
SW=surface(BW); SE=surface(BE); print(time.time()-t)
np.savez(str(TMP)+"/surfaces_v1.npz",lw=SW[0],aw=SW[1],sw=SW[2],le=SE[0],ae=SE[1],se=SE[2])
for s in (SW[2],SE[2]):
    v=s[~np.isnan(s)]; print(v.size, (v>=0.1).mean().round(3),(v>0.5).mean().round(4))

fig,axs2=plt.subplots(1,2,figsize=(7.2,5.4),gridspec_kw=dict(width_ratios=[(BW[1]-BW[0])/(BW[3]-BW[2]),(BE[1]-BE[0])/(BE[3]-BE[2])],wspace=0.22))
fig.subplots_adjust(bottom=0.17)
for ax,(lo,la,sv),bx,tt in zip(axs2,[SW,SE],[BW,BE],["(a) West coast","(b) East coast"]):
    land_patch(ax,bx,fc="#DADADA",z=1)
    im=ax.pcolormesh(lo,la,np.ma.masked_invalid(sv),cmap="YlOrRd",vmin=0,vmax=0.8,shading="nearest",zorder=2,rasterized=True)
    land_patch(ax,bx,fc="none",ec="#6E6E6E",lw=0.4,z=3)
    ax.contour(lo,la,np.nan_to_num(sv,nan=0),levels=[0.10],colors="#333333",linewidths=0.6,zorder=4)
    ax.contour(lo,la,np.nan_to_num(sv,nan=0),levels=[0.50],colors="black",linewidths=1.2,zorder=4)
    ax.set_title(tt,fontsize=9,loc="left")
geo_ticks(axs2[0],[69,72,75],[10,14,18,22]); geo_ticks(axs2[1],[78,82,86],[10,14,18,22])
cax=fig.add_axes([0.13,0.075,0.42,0.018]); cb=fig.colorbar(im,cax=cax,orientation="horizontal",extend="max")
cb.set_ticks([0,0.1,0.2,0.4,0.5,0.6,0.8]); cb.ax.tick_params(labelsize=8,length=2); cb.outline.set_linewidth(0.5)
cb.set_label("Interpolated mean probability of EC above 3000 µS/cm",fontsize=8)
fig.legend(handles=[Line2D([],[],color="#333333",lw=0.6,label="0.10 contour (moderate)"),Line2D([],[],color="black",lw=1.2,label="0.50 contour (high)"),
                    Rectangle((0,0),1,1,fc="#DADADA",ec="#6E6E6E",lw=0.4,label="Land more than 15 km from a well")],
           loc="lower left",bbox_to_anchor=(0.60,0.03),fontsize=8,frameon=False)

finish(fig,"Fig9_risk_surface_v7.png",7.2)

cellkm2=lambda la: (0.025*111.32*np.cos(np.deg2rad(la)))*(0.025*110.57)
for nm,(lo,la,sv) in (("west",SW),("east",SE)):
    A=np.broadcast_to(cellkm2(la)[:,None],sv.shape); ok=~np.isnan(sv)
    print(nm,"mapped km2",round(A[ok].sum()),">=0.1 km2",round(A[ok&(sv>=0.1)].sum()),">0.5 km2",round(A[ok&(sv>0.5)].sum()))
