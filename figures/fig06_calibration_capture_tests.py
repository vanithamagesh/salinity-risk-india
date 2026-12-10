import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig06_calibration_capture_tests.png"
import os

pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
fs=pd.read_csv(V+"/forward_summary_v1.csv")
cols=["ranking","subset","group","wells","saline_wells","auc","auc_lo","auc_hi","pr_auc","capture_top10","capture_top10_lo","capture_top10_hi","capture_top20","brier"]
print(fs[fs.group=="All wells"][cols].round(3).to_string(index=False))
print(fs[fs.group!="All wells"][cols+[c for c in fs.columns if c.startswith("first_exc") and not c.endswith(("_lo","_hi"))]].round(3).to_string(index=False))
for f in ["forward_calibration_coastal_v1.csv","spatial_summary_v1.csv","spatial_by_distance_v1.csv","rain_direction_summary_v1.csv","well_identity_v1.csv"]:
    print("==",f); print(pd.read_csv(V+"/"+f).round(4).to_string(index=False))

import matplotlib.gridspec as gridspec
cal=pd.read_csv(DD+"/calibration_groups.csv"); cap=pd.read_csv(DD+"/capture_curve.csv")
fcal=pd.read_csv(V+"/forward_calibration_coastal_v1.csv").sort_values("predicted")
fcs=pd.read_csv(V+"/forward_curves_summary_v1.csv")
bd=pd.read_csv(V+"/spatial_by_distance_v1.csv").set_index("band_km").loc[["0-5","5-10","10-25","25-50","over 50"]]
BLUE,ORG,RED="#2166AC","#D6762B","#B2182B"
fig=plt.figure(figsize=(7.2,6.6)); gs=gridspec.GridSpec(2,2,hspace=0.48,wspace=0.32)

ax=fig.add_subplot(gs[0,0])
ax.plot([1e-4,1.2],[1e-4,1.2],ls=(0,(4,2)),color="#666666",lw=0.8,label="Perfect agreement")
ax.plot(cal.predicted,cal.observed,"o-",color=BLUE,mfc="white",mew=1.2,ms=5,lw=1,label="Cross-validation, all test records")
ax.plot(fcal.predicted,fcal.observed,"D-",color=RED,mfc="white",mew=1.2,ms=4.5,lw=1,label="2024 forward test, coastal wells")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7e-5,1.3); ax.set_ylim(3e-4,1.6)
ax.set_xticks([1e-4,1e-3,1e-2,1e-1,1]); ax.set_xticklabels(["0.0001","0.001","0.01","0.1","1"])
ax.set_yticks([1e-3,1e-2,1e-1,1]); ax.set_yticklabels(["0.001","0.01","0.1","1"])
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed saline share")
ax.legend(fontsize=8,frameon=False,loc="upper left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Calibration",fontsize=9,loc="left")

ax=fig.add_subplot(gs[0,1]); xs=cap.share_checked*100
for col,lab,c in (("All India","All wells",BLUE),("Coastal belt (within 100 km)","Coastal belt",ORG)):
    ax.fill_between(xs,cap[col+"_lo"]*100,cap[col+"_hi"]*100,color=c,alpha=0.18,lw=0); ax.plot(xs,cap[col]*100,color=c,lw=1.6,label=lab)
ax.plot([0,100],[0,100],ls=(0,(4,2)),color="#666666",lw=0.8,label="Random order")
ax.plot([10],[cap.loc[cap.share_checked.round(2)==0.10,"All India"].iloc[0]*100],"o",mfc="white",mec=BLUE,mew=1.2,ms=5)
ax.text(13,58,"61.8% in the top 10%",fontsize=8,va="center")
ax.set_xlim(0,100); ax.set_ylim(0,101); ax.set_xlabel("Test records inspected, highest risk first (%)"); ax.set_ylabel("Saline records found (%)")
ax.legend(fontsize=8,frameon=False,loc="lower right"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Cross-validation by well, 30 partitions",fontsize=9,loc="left")

ax=fig.add_subplot(gs[1,0])
sty={"Full model":(RED,1.8,"-"),"Environment and location only":("#7B3294",1.1,"-"),"Neighbour EC (weighted)":("#1B7837",1.1,"-"),"Neighbour saline share":("#5AAE61",1.1,(0,(5,1.5))),"Random order":("#666666",0.8,(0,(4,2)))}
lab={"Full model":"Full model","Environment and location only":"Environment and location only","Neighbour EC (weighted)":"Neighbour EC only","Neighbour saline share":"Neighbour saline share only","Random order":"Random order"}
for rk,(c,lw,ls) in sty.items():
    d=fcs[(fcs.ranking==rk)&(fcs.subset=="Coastal belt")&(fcs.group=="All wells")]
    ax.plot(d.share_visited*100,d["mean"]*100,color=c,lw=lw,ls=ls,label=lab[rk],zorder=3 if rk=="Full model" else 2)

plt.close("all")

plt.close("all")
fig=plt.figure(figsize=(7.2,6.6)); gs=gridspec.GridSpec(2,2,hspace=0.48,wspace=0.32)
ax=fig.add_subplot(gs[0,0])
ax.plot([1e-4,1.2],[1e-4,1.2],ls=(0,(4,2)),color="#666666",lw=0.8,label="Perfect agreement")
ax.plot(cal.predicted,cal.observed,"o-",color=BLUE,mfc="white",mew=1.2,ms=5,lw=1,label="Cross-validation, all test records")
ax.plot(fcal.predicted,fcal.observed,"D-",color=RED,mfc="white",mew=1.2,ms=4.5,lw=1,label="2024 forward test, coastal wells")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7e-5,1.3); ax.set_ylim(3e-4,1.6)
ax.set_xticks([1e-4,1e-3,1e-2,1e-1,1]); ax.set_xticklabels(["0.0001","0.001","0.01","0.1","1"])
ax.set_yticks([1e-3,1e-2,1e-1,1]); ax.set_yticklabels(["0.001","0.01","0.1","1"])
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed saline share")
ax.legend(fontsize=8,frameon=False,loc="upper left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Calibration",fontsize=9,loc="left")
ax=fig.add_subplot(gs[0,1]); xs=cap.share_checked*100
for col,lb,c in (("All India","All wells",BLUE),("Coastal belt (within 100 km)","Coastal belt",ORG)):
    ax.fill_between(xs,cap[col+"_lo"]*100,cap[col+"_hi"]*100,color=c,alpha=0.18,lw=0); ax.plot(xs,cap[col]*100,color=c,lw=1.6,label=lb)
ax.plot([0,100],[0,100],ls=(0,(4,2)),color="#666666",lw=0.8,label="Random order")
ax.plot([10],[61.8],"o",mfc="white",mec=BLUE,mew=1.2,ms=5); ax.text(13,58,"61.8% in the top 10%",fontsize=8,va="center")
ax.set_xlim(0,100); ax.set_ylim(0,101); ax.set_xlabel("Test records inspected, highest risk first (%)"); ax.set_ylabel("Saline records found (%)")
ax.legend(fontsize=8,frameon=False,loc="lower right"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Cross-validation by well, 30 partitions",fontsize=9,loc="left")
ax=fig.add_subplot(gs[1,0])
fsum=fs[(fs.subset=="Coastal belt")&(fs.group=="All wells")].set_index("ranking")
for rk,(c,lw,ls) in sty.items():
    d=fcs[(fcs.ranking==rk)&(fcs.subset=="Coastal belt")&(fcs.group=="All wells")]
    ax.plot(d.share_visited*100,d["mean"]*100,color=c,lw=lw,ls=ls,label=f"{lab[rk]} ({fsum.loc[rk,'capture_top10']*100:.1f}%)",zorder=3 if rk=="Full model" else 2)
ax.axvline(10,color="black",lw=0.6,ls=(0,(1,1.5)))
ax.set_xlim(0,30); ax.set_ylim(0,101); ax.set_xlabel("Coastal wells visited, highest risk first (%)"); ax.set_ylabel("Saline wells found (%)")
ax.legend(fontsize=8,frameon=False,loc="lower right",title="Found in the top 10%",title_fontsize=8); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) 2024 pre-monsoon round, one result per well",fontsize=9,loc="left")
ax=fig.add_subplot(gs[1,1]); xb=np.arange(len(bd))
ax.bar(xb,bd.capture_top10*100,width=0.6,color="#F4A582",label="Saline wells in the top 10% (%)")
ax.plot(xb,bd.auc*100,"o-",color=BLUE,ms=5,lw=1,label="AUC × 100")
ax.set_xticks(xb); ax.set_xticklabels(["0–5","5–10","10–25","25–50",">50"]); ax.set_ylim(0,105)
ax.set_xlabel("Distance to the nearest training well (km)"); ax.set_ylabel("Score")
ax.legend(fontsize=8,frameon=False,loc="lower left"); ax.grid(axis="y",color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(d) Spatial blocks with 0, 10 and 25 km buffers",fontsize=9,loc="left")

finish(fig,"Fig6_calibration_capture_tests_v9.png",7.2)

lab={"Full model":"Full model","Environment and location only":"Environment only","Neighbour EC (weighted)":"Neighbour EC","Neighbour saline share":"Neighbour saline share"}
fig=plt.figure(figsize=(7.2,6.6)); gs=gridspec.GridSpec(2,2,hspace=0.48,wspace=0.32)
ax=fig.add_subplot(gs[0,0])
ax.plot([1e-4,1.2],[1e-4,1.2],ls=(0,(4,2)),color="#666666",lw=0.8,label="Perfect agreement")
ax.plot(cal.predicted,cal.observed,"o-",color=BLUE,mfc="white",mew=1.2,ms=5,lw=1,label="Cross-validation,\nall test records")
ax.plot(fcal.predicted,fcal.observed,"D-",color=RED,mfc="white",mew=1.2,ms=4.5,lw=1,label="2024 forward test,\ncoastal wells")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7e-5,1.3); ax.set_ylim(3e-4,1.6)
ax.set_xticks([1e-4,1e-3,1e-2,1e-1,1]); ax.set_xticklabels(["0.0001","0.001","0.01","0.1","1"])
ax.set_yticks([1e-3,1e-2,1e-1,1]); ax.set_yticklabels(["0.001","0.01","0.1","1"])
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed saline share")
ax.legend(fontsize=8,frameon=False,loc="upper left"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Calibration",fontsize=9,loc="left")
ax=fig.add_subplot(gs[0,1])
for col,lb,c in (("All India","All wells",BLUE),("Coastal belt (within 100 km)","Coastal belt",ORG)):
    ax.fill_between(xs,cap[col+"_lo"]*100,cap[col+"_hi"]*100,color=c,alpha=0.18,lw=0); ax.plot(xs,cap[col]*100,color=c,lw=1.6,label=lb)
ax.plot([0,100],[0,100],ls=(0,(4,2)),color="#666666",lw=0.8,label="Random order")
ax.plot([10],[61.8],"o",mfc="white",mec=BLUE,mew=1.2,ms=5); ax.text(13,58,"61.8% in the top 10%",fontsize=8,va="center")
ax.set_xlim(0,100); ax.set_ylim(0,101); ax.set_xlabel("Test records inspected, highest risk first (%)"); ax.set_ylabel("Saline records found (%)")
ax.legend(fontsize=8,frameon=False,loc="lower right"); ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Cross-validation by well, 30 partitions",fontsize=9,loc="left")
ax=fig.add_subplot(gs[1,0])
for rk,(c,lw,ls) in sty.items():
    if rk=="Random order": continue
    d=fcs[(fcs.ranking==rk)&(fcs.subset=="Coastal belt")&(fcs.group=="All wells")]
    ax.plot(d.share_visited*100,d["mean"]*100,color=c,lw=lw,ls=ls,label=f"{lab[rk]} ({fsum.loc[rk,'capture_top10']*100:.1f}%)",zorder=3 if rk=="Full model" else 2)
ax.axvline(10,color="black",lw=0.6,ls=(0,(1,1.5)))
ax.set_xlim(0,30); ax.set_ylim(0,101); ax.set_xlabel("Coastal wells visited, highest risk first (%)"); ax.set_ylabel("Saline wells found (%)")
ax.legend(fontsize=8,frameon=False,loc="lower right",title=f"Found in the top 10%\n(random order {fsum.loc['Random order','capture_top10']*100:.1f}%)",title_fontsize=8)
ax.grid(color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) 2024 pre-monsoon round, one result per well",fontsize=9,loc="left")
ax=fig.add_subplot(gs[1,1])
ax.bar(xb,bd.capture_top10*100,width=0.6,color="#F4A582",label="Saline wells in the top 10% (%)")
ax.plot(xb,bd.auc*100,"o-",color=BLUE,ms=5,lw=1,label="AUC × 100")
ax.set_xticks(xb); ax.set_xticklabels(["0–5","5–10","10–25","25–50",">50"]); ax.set_ylim(0,105)
ax.set_xlabel("Distance to the nearest training well (km)"); ax.set_ylabel("Score")
ax.legend(fontsize=8,frameon=False,loc="center",bbox_to_anchor=(0.5,0.68)); ax.grid(axis="y",color="#E6E6E6",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(d) Spatial blocks with 0, 10 and 25 km buffers",fontsize=9,loc="left")

finish(fig,"Fig6_calibration_capture_tests_v9.png",7.2)
