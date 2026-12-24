"""Supplementary diagnostics. Each figure uses the same observations as the paper."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .study import BLUE, TEAL, INK, RUST
from .design import GROUPS

NAMES = dict(prior="Constant prior", ewma="EWMA", jump="Jump score", cusum="CUSUM",
             isolation="Isolation Forest", logit="Multinomial logit", cox="Cox",
             price="Price", filing="Filing", local="Local", market="Market", industry="Industry",
             static="Static", rewired="Rewired", lag="Lag", net_local="Local net",
             net="Gated net", hybrid="Hybrid")
COLORS = dict(price="#808b96", local=BLUE, market=RUST, lag="#765593", hybrid=TEAL)


def paired(titles, height=3.25, width=8):
    fig, axes = plt.subplots(1, 2, figsize=(width, height), layout="constrained")
    for ax, label, title in zip(axes, "ab", titles):
        ax.set_title(f"{label}   {title}", loc="left", pad=9)
        ax.grid(axis="y")
    return fig, axes


def model_table(r, columns, title, ascending=False):
    """Shade each metric separately. The numbers retain their own original scales."""
    keys = [k for k in NAMES if r["models"][k].get(columns[0][0]) is not None]
    keys.sort(key=lambda k: r["models"][k][columns[0][0]], reverse=not ascending)
    fig, ax = plt.subplots(figsize=(8.4, .29*len(keys)+1.12), layout="constrained")
    matrix = np.array([[r["models"][k].get(f) for f, _ in columns] for k in keys], dtype=float)
    for j, (_, label) in enumerate(columns):
        vals = matrix[:, j]
        normalized = (vals - np.nanmin(vals)) / max(1e-10, np.nanmax(vals)-np.nanmin(vals))
        if "↓" in label:
            normalized = 1-normalized
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.add_patch(plt.Rectangle((j-.496, i-.48), .992, .96,
                                          color=plt.cm.BuGn(.045+.36*normalized[i]), lw=0))
            ax.text(j, i, f"{v:.4f}" if np.isfinite(v) else "—", ha="center", va="center")
    ax.set(xlim=(-.5, len(columns)-.5), ylim=(len(keys)-.5, -.5))
    ax.set_xticks(range(len(columns)), [v for _, v in columns])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys])
    ax.set_title(title, loc="left", pad=21, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Darker shading indicates better values within a column. A dash marks an unavailable score.", labelpad=6)
    return fig


def ranking(r):
    return model_table(r, [("ap","AP ↑"),("auroc","AUROC ↑"),("brier","Brier ↓"),("log_loss","Log loss ↓"),
                           ("ece","ECE ↓"),("c_index","C-index ↑"),("ibs","IBS ↓")],
                       "Occurrence and onset across all models")


def intervals(r):
    return model_table(r,[("range_f1","Range F1 ↑"),("range_precision","Precision ↑"),("range_recall","Recall ↑"),
                          ("mean_iou","IoU ↑"),("onset_mae","Start MAE ↓"),("offset_mae","End MAE ↓")],
                       "Interval overlap and endpoint errors in sessions")


def severity(r):
    return model_table(r,[("intensity_crps","Peak CRPS ↓"),("conditional_joint_nll","Joint NLL ↓"),
                          ("censored_duration_nll","Length NLL ↓"),("dir_macro_f1","Sign F1 ↑"),
                          ("dir_cond_auroc","Sign AUC ↑"),("dir_cond_acc","Sign acc. ↑")],
                       "Intensity, duration and direction", ascending=True)


def subgroup(r, key):
    rows = [v for v in r["subgroups"] if v["slice"] == key]
    if key=="liquidity":
        rows.sort(key=lambda x: ["low","middle","high"].index(x["group"]))
    names = [GROUPS[x["group"]][0] if key=="industry" else x["group"].capitalize() for x in rows]
    names = [f"{name}  ({v['positives']:,}/{v['n']:,})" for name,v in zip(names,rows)]
    fig, ax = plt.subplots(figsize=(8.3, max(2.4, .42*len(rows)+1.35)), layout="constrained")
    for j,(m,col,shape) in enumerate([("rate","#708594","|"),("local",BLUE,"o"),("market",RUST,"^"),
                                        ("lag","#765593","s"),("hybrid",TEAL,"D")]):
        ax.scatter([x[m] for x in rows], np.arange(len(rows))+(j-2)*.138,
                   label=NAMES.get(m,"Prevalence"), color=col, s=24 if j else 68, marker=shape)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlim=(0,ax.get_xlim()[1]*1.035),ylim=(len(rows)-.5,-.5),xlabel="Average precision or prevalence")
    ax.set_title("Test performance by "+key+"   (positives / stock-days)", loc="left", pad=23)
    ax.grid(axis="x")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5,.98), fontsize=8, columnspacing=1, handletextpad=.15)
    return fig


def reliability(r):
    keys = [k for k in NAMES if "raw_ece" in r["models"][k]]
    fig, axes = paired(["Expected calibration error","Brier score"],height=4.5,width=8.5)
    for ax, metric in zip(axes,["ece","brier"]):
        left = [r["models"][k]["raw_"+metric] for k in keys]
        right = [r["models"][k][metric] for k in keys]
        y = np.arange(len(keys))
        ax.hlines(y, left, right, colors="#a7b8c2", lw=1.5)
        ax.scatter(left, y, label="Before scaling", color=TEAL, s=23)
        ax.scatter(right, y, label="After scaling", color=RUST, marker="^", s=25)
        ax.set_yticks(y, [NAMES[k] for k in keys])
        ax.invert_yaxis()
        ax.grid(False)
        ax.grid(axis="x")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.075),ncol=2,fontsize=7.8)
        ax.tick_params(axis="x",labelsize=7.5)
    return fig


def timing(r):
    d = r["intervals"]
    fig,(a,b) = paired(["First session of the interval","Observed interval length"])
    a.bar(d.day,d.onsets,color=BLUE,label="Observed")
    a.plot(d.day,d.predicted_onsets,color=RUST,marker="o",ms=4,label="Hybrid expected count")
    b.bar(d.day,d.finished,color=BLUE,label="Completed")
    b.bar(d.day,d.censored,bottom=d.finished,color="#e19c58",label="Right-censored")
    for ax in (a,b):
        ax.set(xticks=d.day, xlabel="Trading sessions",ylabel="Test stock-days")
        ax.legend(loc="upper right",fontsize=7.6)
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    return fig


def intensity(r):
    d = r["intensity"]
    fig,(a,b) = paired(["Mean peak within forecast deciles","Median forecast error"],height=3.25)
    x = r["intensity_bins"]
    a.plot(x.bin+1,x.observed,color=BLUE,marker="o",label="Observed")
    a.plot(x.bin+1,x.forecast,color=TEAL,marker="s",ls="--",label="Hybrid")
    a.set(xticks=range(1,11),xlabel="Forecast decile",ylabel="Mean peak score")
    a.legend(loc="upper left",fontsize=7.5)
    values = [d["mae"][k] for k in ["constant","filing_category","hybrid","first_close_oracle"]]
    bars=b.bar(range(4),values,color=[BLUE,BLUE,TEAL,"#a8b3bd"])
    b.set_xticks(range(4),["Constant","Filing\ncategory","Hybrid","First close\n(post-open)"],fontsize=7.6)
    b.bar_label(bars,fmt="%.3f",padding=3)
    b.set(ylabel="Mean absolute error",ylim=(0,max(values)*1.2))
    return fig


def monthly(r):
    d=r["monthly"]
    fig, ax=plt.subplots(figsize=(8.1,2.8),layout="constrained")
    x=np.arange(len(d))
    ax.plot(x,d.observed,color=BLUE,label="Observed",marker="o",ms=4)
    ax.plot(x,d.forecast,color=TEAL,label="Hybrid forecast",marker="s",ms=3,ls="--")
    ax.set_xticks(x[::3],d.date[::3])
    ax.set(ylabel="Interval rate",ylim=(0,max(d.observed.max(),d.forecast.max())*1.18),
           xlabel="Opening month (December 2023 ends on the last complete anchor)")
    ax.yaxis.set_major_formatter(PercentFormatter(1,1))
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2)
    ax.grid(axis="y")
    return fig


def event_sets(r):
    labels=["Local","Market","Static","Rewired","Lag","Hybrid"]
    fig, axes = paired(["Stock sets","Industry group sets"],height=3.3,width=8.8)
    for ax, level in zip(axes,("stocks","groups")):
        for offset,metric,color in [(-.24,"precision",BLUE),(0,"recall","#ce8d45"),(.24,"f1",TEAL)]:
            values=[r["sets"][k][level]["set_micro_"+metric] for k in ("local","market","static","rewired","lag","hybrid")]
            ax.bar(np.arange(6)+offset,values,width=.23,color=color,label=metric.capitalize())
        ax.set_xticks(range(6),labels,fontsize=7.4)
        ax.set(ylim=(0,.76),ylabel="Micro score")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=3,fontsize=7.6,columnspacing=1)
    return fig


def alerts(r):
    d=r["daily_ranking"]
    fig,axes=paired(["Precision by daily capacity","Recall by daily capacity"],height=3.6)
    for ax,field in zip(axes,("precision","recall")):
        for (name,color),line in zip(COLORS.items(),["-","--","-.",":","-"]):
            df=d[d.model==name]
            ax.plot(df.daily_alerts,df[field],label=NAMES[name],color=color,ls=line,lw=1.35)
        ax.axvline(4,color=INK,lw=.8,ls=":")
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set(xlim=(1,87),ylim=(0,ax.get_ylim()[1]),xlabel="Alerts per opening",xticks=[4,20,40,60,87])
        ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.2),fontsize=7.3,columnspacing=1)
    return fig


def trades(r):
    fig,(ax,bx)=paired(["Signed return per alert","Positive return after cost"],width=8.8,height=3.2)
    keys=list(r["simulation"])
    for delta,key,name,color in [(-.18,"gross_bps","Before cost",BLUE),(.18,"net_bps","After 10 bp",RUST)]:
        vals=[r["simulation"][k][key] for k in keys]
        ax.bar(np.arange(len(keys))+delta,vals,.34,label=name,color=color)
    ax.axhline(0,color=INK,lw=.7)
    ax.set_ylabel("Basis points")
    ax.legend(loc="lower right",fontsize=7.6)
    frac=[r["simulation"][k]["positive_net"] for k in keys]
    bx.bar_label(bx.bar(range(len(keys)),frac,color=TEAL),labels=[f"{x:.1%}" for x in frac],padding=3,fontsize=7)
    bx.set_ylim(0,.6)
    bx.yaxis.set_major_formatter(PercentFormatter(1,0))
    for a in (ax,bx):
        a.set_xticks(range(len(keys)),[NAMES[k] for k in keys],fontsize=7.5)
    return fig


def news(r):
    item = r["news"]
    fig,(a,b)=paired(["Conditional direction AUROC", "Change with headlines"], height=2.9)
    vals=[item[m]["direction"] for m in ("local","news")]
    a.bar_label(a.bar([0,1],vals,color=[BLUE,TEAL],width=.54),fmt="%.4f",padding=3)
    a.set_xticks([0,1],["Prices and filings","With headlines"])
    a.set_ylim(0,.78)
    a.axhline(.5,ls="--",lw=.8,color=INK)
    delta=item["difference"]
    b.plot([delta["ci_lo"],delta["ci_hi"]],[0,0],color=BLUE,lw=1.8)
    b.axvline(0,ymin=.32,ymax=.68,ls="--",lw=.8,color=INK)
    b.scatter(delta["diff"],0,s=40,color=TEAL,zorder=3)
    b.text(.5,.8,f"Difference {delta['diff']:+.4f}",transform=b.transAxes,ha="center")
    b.text(.5,.20,f"95% interval  [{delta['ci_lo']:.4f}, {delta['ci_hi']:.4f}]",transform=b.transAxes,ha="center")
    b.set(yticks=[],ylim=(-1,1),xlabel="Paired difference in AUROC")
    b.margins(x=.12)
    return fig


def neighborhood(r):
    fig, axes=paired(["Target (TGT)", "NVIDIA (NVDA)"], height=3.4, width=8.2)
    for ax,symbol in zip(axes,["TGT","NVDA"]):
        edges=r["edges"].query("recipient == @symbol").sort_values("incoming_rank")
        y=np.arange(len(edges))
        ax.barh(y,edges.weight,color=[TEAL if d==0 else BLUE if d<=2 else RUST for d in edges.delay],height=.6)
        for i,edge in enumerate(edges.itertuples()):
            ax.text(edge.weight+.005,i,f"{edge.weight:.3f}   {edge.delay} d",va="center",fontsize=7.4)
        ax.set_yticks(y,edges.source)
        ax.set(xlim=(0,.35),xlabel="Incoming weight and delay (sessions)")
        ax.invert_yaxis()
        ax.grid(False)
        ax.grid(axis="x")
    return fig


def seeds(r):
    fig,(a,b)=paired(["Average precision by random seed","Graph reproducibility"],height=3.0)
    for i,(k,title,col) in enumerate([("net_local","Local",BLUE),("net","Gated",TEAL)]):
        a.scatter(np.arange(3)+i*.09,r["seeds"][k],color=col,label=title,s=30)
    a.set_xticks(np.arange(3)+.045, r["metadata"]["seeds"])
    a.set(xlabel="Seed",ylabel="Average precision")
    a.legend(loc="upper right", ncol=2)
    a.margins(y=.26)
    g=r["graph"]
    heights=[g["edges_first"],g["shared"],g["identical_lags"]]
    b.bar_label(b.bar(range(3),heights,color=[BLUE,TEAL,RUST],width=.6),padding=4)
    b.set_xticks([0,1,2],["First half","Both halves","Same link\nand delay"])
    b.set(ylim=(0,max(heights)*1.2),ylabel="Directed links")
    return fig


def stress_grid(r):
    fig,axes=plt.subplots(1,3,figsize=(9.2,3.45),layout="constrained")
    rows=r["sensitivity"]
    for ax,key,title in zip(axes,["rate","flip","rank_tau"],["a   Positive rate","b   Label changes","c   Kendall rank correlation"]):
        vals=np.array([[next(item[key] for item in rows if item["est"]==e and item["alpha"]==a and item["horizon"]==h)
                        for e in [60,120,180]] for a in [.05,.01] for h in [5,10,20]])
        ax.imshow(vals,aspect="auto",vmin=0,vmax=vals.max(),cmap="Blues")
        ax.set_xticks([0,1,2],["60","120","180"])
        ax.set_yticks(range(6),["5% / 5 d","5% / 10 d","5% / 20 d","1% / 5 d","1% / 10 d","1% / 20 d"])
        ax.set_xlabel("Estimation sessions")
        ax.set_title(title,pad=8)
        ax.axhline(2.5,color="white",lw=2)
        for (i,j),value in np.ndenumerate(vals):
            ax.text(j,i,format(value,".2f" if key=="rank_tau" else ".2%"),
                    color="white" if value/vals.max()>.58 else INK,ha="center",va="center",fontsize=8)
    return fig


def case_forecasts(r):
    fig,axes=plt.subplots(1,3,figsize=(8.6,2.8),sharey=True,layout="constrained")
    for ax,case in zip(axes,r["examples"]):
        frame=r["case_forecasts"].loc[lambda d:d.ticker==case["ticker"]]
        if case["on"]:
            ax.axvspan(case["on"]-.5,case["off"]+.5,color="#d6eee9",lw=0)
        ax.bar(frame.day,frame.onset_mass,color=BLUE,width=.66)
        ax.set_title(case["ticker"]+"   "+case["date"],loc="left")
        ax.set(xticks=[1,3,5,7,10],xlabel="Session",ylim=(0,.32))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.grid(axis="y")
    axes[0].set_ylabel("Predicted onset probability")
    return fig
