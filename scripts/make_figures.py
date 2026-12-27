"""Draws the figures of the README from the weights, examples/ and results/ (needs matplotlib).
Figures 5, 6 and 9 show simulated objects and were rendered in the simulator.

    python scripts/make_figures.py            Figures 1 and 2: make_architecture.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import numpy as np, torch, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from grasp_diffusion import GraspPredictor
from grasp_diffusion.draw import draw_grasps
from grasp_diffusion import model as m, checks
INK,INK2,GRID,BLUE,ORANGE,AQUA='#191919','#666666','#e4e4e4','#3b73b9','#d98200','#3f9a5a'
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],"mathtext.fontset":"stix","font.size":8.5,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#999999","axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
def save(f,n): f.savefig(f"figures/{n}.png"); plt.close(f)
net=GraspPredictor(); print(net.net.dev)
sc=[np.load(f"examples/scene_{i}.npz") for i in(1,2,3)]
G=[net.predict(s["depth"]/np.float32(1000),s["K"],s["T"],s["area"],s["labels"]) for s in sc]
# ---- 2 denoising of one object
from matplotlib.collections import LineCollection
s=sc[0]; g=G[0]; H,hole,L,x0,y0=net.height_map(s["depth"]/np.float32(1000),g["labels"],s["K"],s["T"],s["area"])
ids,cen,pts=m.item_points(H,L,x0,y0,.004,np.random.default_rng(0)); o=int(g["id"][0]); k=list(ids).index(o)
with torch.no_grad():
    N=net.net.gen; D=net.net.dev; p=torch.from_numpy(pts[k:k+1]).to(D); mem=N.tokens(p); x=torch.randn(1,48,8,device=D,generator=torch.Generator(D).manual_seed(0)); ts=torch.linspace(1,0,9,device=D); steps=[x]
    for a,b in zip(ts[:-1],ts[1:]):
        c=N(x,a.expand(1),mem).clamp(-6,6); A,B=m.alpha_bar(a),m.alpha_bar(b); e=(x-A.sqrt()*c)/(1-A).sqrt(); x=B.sqrt()*c+(1-B).sqrt()*e if b>0 else c; steps.append(x)
f,axs=plt.subplots(1,5,figsize=(7.4,1.95),sharey=True)
j,i=np.nonzero(L==o); jj,ii=np.nonzero((L!=o)&(H>.012))
for ax,n in zip(axs,(0,2,4,6,8)):
    P=m.decode(steps[n],torch.zeros(1,1,2,device=D))[0].cpu().numpy()
    q=lambda i_,j_:((x0+(i_+.5)*.004-cen[k][0])*100,(y0+(j_+.5)*.004-cen[k][1])*100)
    ax.scatter(*q(ii,jj),s=1.6,c="#dedede",marker="s",lw=0); ax.scatter(*q(i,j),s=1.6,c="#a5a5a5",marker="s",lw=0)
    d=np.c_[np.cos(P[:,3]),np.sin(P[:,3])]*P[:,6:7]*50; c=P[:,:2]*100
    ax.add_collection(LineCollection(np.stack([c-d,c+d],1),colors=BLUE,lw=.7,alpha=.75)); ax.scatter(*c.T,s=5,c=BLUE,lw=0)
    ax.set_xlim(-13,13); ax.set_ylim(-13,13); ax.set_aspect("equal"); ax.set_title(f"$t={1-n/8:g}$"+(" (noise)" if n==0 else " (result)" if n==8 else ""),fontsize=8.5); ax.set_xticks([-10,0,10]); ax.set_yticks([-10,0,10]); ax.tick_params(length=2,labelsize=7)
axs[0].set_ylabel("y (cm)",fontsize=8); axs[2].set_xlabel("x (cm)",fontsize=8)
save(f,"fig3_denoising")
# ---- removal: all objects, then what is left
STYLE={"below another object":("Below another object","v","#c8372d"),"contact with something else":("Contact or no room for the jaws","s",ORANGE),"outside the area":("Outside the requested area","o","#8a8a8a"),"low score":("Low score","D","#7b5aa6")}
f,axs=plt.subplots(2,3,figsize=(7.4,5.25),gridspec_kw=dict(wspace=.03,hspace=.12)); from grasp_diffusion.draw import project
for n,s in enumerate(sc):
    a=net.propose(s["depth"]/np.float32(1000),s["K"],s["T"],s["area"],s["labels"]); g=net.remove_collisions(a); r=g["rejected"]; all_=len(set(a["id"].tolist())); left=len(set(g["id"].tolist())); print("removal, scene",n+1,all_,"->",left)
    for ax,q,t in ((axs[0,n],a,f"Scene {n+1}: {all_} objects"),(axs[1,n],g,f"{left} objects left")): ax.imshow(draw_grasps(s["rgb"],q,s["K"],s["T"])[:,260:1020]); ax.set_title(t,fontsize=8.5); ax.set_xticks([]),ax.set_yticks([]); [v.set_visible(False) for v in ax.spines.values()]
    P=project(r["pos"],s["K"],s["T"])*2-[260,0]; why=np.array([w if w in STYLE else "contact with something else" for w in r["reason"]]); u=(P[:,0]>8)&(P[:,0]<752)&(P[:,1]>8)&(P[:,1]<712)
    for w,(t,mk,c) in STYLE.items(): axs[1,n].scatter(*P[u&(why==w)].T,s=26,marker=mk,c=c,edgecolors="white",linewidths=.8,zorder=5)
axs[0,0].set_ylabel("Model only",fontsize=8.5); axs[1,0].set_ylabel("After the removal",fontsize=8.5)
f.legend(handles=[plt.Line2D([],[],ls="",marker=mk,color=c,markeredgecolor="white",markersize=6.5,label=t) for t,mk,c in STYLE.values()],loc="lower center",ncol=4,fontsize=8,frameon=False,bbox_to_anchor=(.51,.03),handletextpad=.2)
save(f,"fig4_removal")
# ---- 3 predictions
f,axs=plt.subplots(2,3,figsize=(6.7,4.1),gridspec_kw=dict(wspace=.03,hspace=.04))
for n,(s,g) in enumerate(zip(sc,G)):
    c=np.s_[:,130:510]; d=s["depth"]/1000.; v,u=np.indices(d.shape)+.5; K,T=s["K"],s["T"]; h=(T[2,0]*(u-K[0,2])/K[0,0]+T[2,1]*(v-K[1,2])/K[1,1]+T[2,2])*d+T[2,3]; ih=axs[0,n].imshow(np.where(d>0,h*100,0)[c],cmap="gray",vmin=0,vmax=16); axs[1,n].imshow(draw_grasps(s["rgb"],g,s["K"],s["T"])[:,260:1020])
    for a in axs[:,n]: a.set_xticks([]),a.set_yticks([]),[v.set_visible(False) for v in a.spines.values()]
    axs[0,n].set_title(f"Scene {n+1}",fontsize=8.5); print("scene",n+1,len(g["score"]),"grasps",len(set(g["id"])),"objects, lean",np.degrees(np.hypot(*g["rot"][:,1:].T)).round().astype(int).tolist())
axs[0,0].set_ylabel("Input: height from depth",fontsize=8.5); axs[1,0].set_ylabel("Best grasp per object",fontsize=8.5)
cm=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#cce3fd","#519ced","#0e3d7e"]); b=f.colorbar(matplotlib.cm.ScalarMappable(cmap=cm),ax=axs[1,:],fraction=.018,pad=.012); b.set_label("Predicted score",fontsize=8); b.outline.set_visible(False); b.ax.tick_params(labelsize=7,length=2)
h=f.colorbar(ih,ax=axs[0,:],fraction=.018,pad=.012); h.set_label("Height (cm)",fontsize=8); h.outline.set_visible(False); h.ax.tick_params(labelsize=7,length=2)
save(f,"fig7_predictions")
# ---- 4 results on held-out scenes
r=[(a/1000,b) for a,b in np.loadtxt("results/generator_training.csv",delimiter=",",skiprows=1)]
z=np.load("results/held_out_scores.npz"); q,sc_,best=z["label"],z["predicted"],z["best_label"]; N=len(q); ch=q[np.arange(N),sc_.argmax(1)]
f,axs=plt.subplots(1,3,figsize=(7.4,2.1),gridspec_kw=dict(wspace=.62))
a=axs[0]; a.plot(*zip(*r),color=BLUE,lw=1.8,marker="o",ms=4); a.set_xlabel("Generator training step (thousand)"); a.set_ylabel("Objects with a good grasp\namong 48 samples"); a.text(r[-1][0]-1.5,r[-1][1]+.05,f"{r[-1][1]:.2f}",ha="center",fontsize=8); a.set_xlim(0,32)
a=axs[1]; v=[ch.mean(),q.max(1).mean(),best.mean()]; print("chosen, best generated, best possible",v,"n",N,"first (random) sample",q[:,0].mean()); a.barh([2,1,0],v,height=.36,color=BLUE)
for y,w in zip((2,1,0),v): a.text(w+.02,y,f"{w:.2f}",va="center",fontsize=8)
a.set_yticks([2,1,0],["Chosen by $D_\\phi$","Best of 48","Best label"]); a.set_xlabel("Mean label score"); a.tick_params(axis="y",length=0)
a=axs[2]; e=np.linspace(0,1,11); w=np.digitize(sc_.ravel(),e[1:-1]); n=np.bincount(w,minlength=10); u=n>=100; y=np.bincount(w,q.ravel(),10)/np.maximum(n,1); X=np.bincount(w,sc_.ravel(),10)/np.maximum(n,1); print("calibration",X.round(2),y.round(2),n)
a.plot([0,1],[0,1],color="#999999",lw=.8,ls=(0,(4,3))); a.text(.6,.68,"ideal",fontsize=7.5,color=INK2,rotation=38); a.plot(X[u],y[u],color=BLUE,lw=1.8,marker="o",ms=4); a.set_xlabel("Predicted score"); a.set_ylabel("Mean label score"); a.set_xlim(0,1)
for a,l in zip(axs,"abc"):
    a.grid(axis="x" if l=="b" else "y",color=GRID,lw=.6); a.set_axisbelow(True); a.set_title(f"({l})",loc="left",fontsize=9,weight="bold"); a.tick_params(length=2,labelsize=7.5); a.xaxis.label.set_size(8); a.yaxis.label.set_size(8)
    if l!="b": a.set_ylim(0,1)
    else: a.set_xlim(0,1)
save(f,"fig8_results")

# ---- teaser: the steps for scene 1
from grasp_diffusion import gripper as gr
s,g=sc[0],G[0]; H,hole,L,x0,y0=net.height_map(s["depth"]/np.float32(1000),g["labels"],s["K"],s["T"],s["area"]); M=net._scene(H,hole,L,x0,y0,s["area"])
pose,p,own=net.net(H,L,x0,y0,.004,list(np.unique(M["top"][M["top"]>=0]))); R=gr.tool_axes(pose[:,3:6]); k=np.argsort(p)
raw=dict(pos=pose[k,:3],width=pose[k,6],score=p[k],id=own[k],approach=R[k][:,:,0],opening=R[k][:,:,1]); top=dict(raw); keep=np.sort(np.concatenate([np.flatnonzero(raw["id"]==o)[-6:] for o in np.unique(own)])); top={n:v[keep] for n,v in raw.items()}
d=s["depth"]/1000.; v,u=np.indices(d.shape)+.5; K,T=s["K"],s["T"]; h=((T[2,0]*(u-K[0,2])/K[0,0]+T[2,1]*(v-K[1,2])/K[1,1]+T[2,2])*d+T[2,3])*(d>0); grey=np.repeat((h.clip(0,.16)/.16*255).astype(np.uint8)[...,None],3,-1)
f,axs=plt.subplots(1,4,figsize=(7.4,1.95),gridspec_kw=dict(wspace=.03)); D=lambda im,q,b:draw_grasps(im,q,K,T,best_only=b)[:,260:1020]
for ax,im,t in zip(axs,(grey[:,130:510],D(s["rgb"],raw,False),D(s["rgb"],top,False),D(s["rgb"],g,True)),("Depth input","48 proposals per object","Highest scores","Refined and checked")): ax.imshow(im); ax.set_title(t,fontsize=8.5); ax.axis("off")
save(f,"teaser")
