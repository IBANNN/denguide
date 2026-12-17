import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"Times New Roman" if False else "DejaVu Serif","font.size":7.5})
import matplotlib.font_manager as fm
fam="Liberation Serif" if any("Liberation Serif" in f.name for f in fm.fontManager.ttflist) else "DejaVu Serif"
plt.rcParams["font.family"]=fam
INK="#111111"; G="#555555"
# ---- Fig 2: metrics on the pipeline, column width (3.5 in)
fig,ax=plt.subplots(figsize=(3.5,4.1),dpi=300); ax.set_xlim(0,3.5); ax.set_ylim(0,4.1); ax.axis("off")
def box(x,y,w,h,t,fc,ec,tc=INK,fs=7,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=0.04",fc=fc,ec=ec,lw=0.8))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=tc,linespacing=1.25,fontweight="bold" if b else "normal")
stages=["Question\n(English / Taglish)","Query handling\n(glossary; tl→en in Run 18)","Dense retrieval\nBGE-M3, top 10","Reranker + gate\nrefuse < 0.35, K 1–2","Generator\n(3 LLMs, prompt v3.5)","Cited answer\nor refusal (streamed)"]
mets=[None,None,None,"01 Retrieval: P@K, R@K,\nF1@K, MRR, nDCG@K\nRefusal accuracy",
      "02 ROUGE · 03 BERTScore,\nE5 cosine · 04 RAGAS ·\n05 LLM judge (Phi-4)","06 Latency, TTFT,\ntokens/s, token counts"]
ax.text(0.05,3.98,"Pipeline stage",fontsize=7.5,fontweight="bold"); ax.text(1.85,3.98,"Evaluation reads",fontsize=7.5,fontweight="bold")
h=0.5; gap=0.13; y=3.85-h
for i,(s,m) in enumerate(zip(stages,mets)):
    box(0.05,y,1.55,h,s,"#F2F2F2","#333333")
    if i<len(stages)-1: ax.annotate("",xy=(0.825,y-gap+0.005),xytext=(0.825,y),arrowprops=dict(arrowstyle="-|>",lw=0.7,color="#333333"))
    if m:
        box(1.85,y,1.6,h,m,"#FFFFFF","#333333",fs=6.6)
        ax.annotate("",xy=(1.85,y+h/2),xytext=(1.6,y+h/2),arrowprops=dict(arrowstyle="-|>",lw=0.7,color="#333333",ls="--"))
    y-=h+gap
ax.text(1.85,y+h-0.02,"Ground truth: gold pages (01), in/out-of-\nscope labels (refusal), reference\nanswers (02–05).",fontsize=6.4,color=G,va="top")
fig.savefig("docfigs/fig2_pipeline_metrics.png",bbox_inches="tight",facecolor="white"); plt.close(fig)
# ---- Fig 3: hit rate on dev and new sets
sets=["Dev v3\n(tuned)","Stress v1","Stress v2","Taglish v3"]
D={"Live app":[0.818,0.612,0.522,0.250],"Run 16":[0.818,0.714,0.630,0.167],"Run 18":[0.939,0.755,0.696,0.333],"Run 19":[0.939,0.796,0.717,0.417]}
cols={"Live app":"#BBBBBB","Run 16":"#1F7A4D","Run 18":"#E8962E","Run 19":"#3B6FB6"}
hat={"Live app":"","Run 16":"","Run 18":"///","Run 19":"..."}
fig,ax=plt.subplots(figsize=(3.5,2.3),dpi=300)
x=np.arange(4); w=0.2
for j,(k,v) in enumerate(D.items()):
    xs=x+(j-1.5)*(w+0.01)
    ax.bar(xs,v,w,color=cols[k],label=k,hatch=hat[k],edgecolor="white",lw=0.3,zorder=3)
    for a,b in zip(xs,v): ax.text(a,b+0.015,f"{b:.2f}",ha="center",fontsize=5.2,rotation=90,va="bottom")
ax.set_xticks(x); ax.set_xticklabels(sets,fontsize=7); ax.set_ylim(0,1.12); ax.set_ylabel("Hit rate",fontsize=7.5)
ax.tick_params(axis="y",labelsize=6.5,length=0); ax.tick_params(axis="x",length=0)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.grid(axis="y",color="#E5E5E5",lw=0.5); ax.set_axisbelow(True)
ax.legend(ncol=4,fontsize=6.5,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.16),handlelength=1.2,columnspacing=0.8)
fig.savefig("docfigs/fig3_generalization.png",bbox_inches="tight",facecolor="white"); plt.close(fig)
print(fam)
