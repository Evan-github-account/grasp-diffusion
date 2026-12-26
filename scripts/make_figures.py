"""Draws the figures of the README from the weights, examples/ and results/ (needs matplotlib).
Figures 4 and 5 show the simulated training objects and were rendered in the simulator.

    python scripts/make_figures.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import numpy as np, torch, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from grasp_diffusion import GraspPredictor
from grasp_diffusion.draw import draw_grasps
from grasp_diffusion import model as m, checks
INK,INK2,GRID,BLUE,ORANGE,AQUA='#191919','#666666','#e4e4e4','#257de0','#f47230','#00b894'
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":9,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#999999","axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
def save(f,n): f.savefig(f"figures/{n}.png"); plt.close(f)
net=GraspPredictor(); print(net.net.dev)
sc=[np.load(f"examples/scene_{i}.npz") for i in(1,2,3)]
G=[net.predict(s["depth"]/np.float32(1000),s["K"],s["T"],s["area"],s["labels"]) for s in sc]
# ---- 1 architecture
f,ax=plt.subplots(figsize=(7.4,3.0)); ax.set_xlim(0,148); ax.set_ylim(0,60); ax.axis("off")
def box(x,y,w,h,t,sub="",c=INK2,fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fill,ec=c,lw=1))
    ax.text(x+w/2,y+h/2+(2.6*(sub.count("\n")+1)/2+.2 if sub else 0),t,ha="center",va="center",fontsize=8.2,weight="bold")
    if sub: ax.text(x+w/2,y+h/2-2.2,sub,ha="center",va="center",fontsize=6.8,color=INK2,linespacing=1.25)
def arr(a,b,t="",dy=1.6,**k):
    ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",lw=1,color=INK,shrinkA=0,shrinkB=0,mutation_scale=8,**k))
    if t: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+dy,t,ha="center",fontsize=6.6,color=INK2)
for x,w,t,c in((27.5,63,"Generator  $G_\\theta$  (2.96 M)",BLUE),):
    ax.add_patch(FancyBboxPatch((x,29),w,29,boxstyle="round,pad=0,rounding_size=1.5",fc="#f1f7fe",ec=c,lw=1)); ax.text(x+2,54.3,t,fontsize=8.4,weight="bold")
ax.add_patch(FancyBboxPatch((27.5,2),63,22,boxstyle="round,pad=0,rounding_size=1.5",fc="#fef3ec",ec=ORANGE,lw=1)); ax.text(51,20.3,"Discriminator  $D_\\phi$  (0.49 M)",fontsize=8.4,weight="bold")
box(0,24,21,14,"Height map","4 mm cells\n+ object ids")
box(30,35,17,14,"Points","256 object\n128 around",BLUE); box(51,35,17,14,"Encoder","48 tokens\n3 layers",BLUE); box(72,35,16,14,"Decoder","5 blocks\n$t$-modulated",BLUE)
box(30,5,17,12,"Patch","16 × 8 cm in\ngripper frame",ORANGE); box(51,5,17,12,"CNN","6 conv. layers",ORANGE); box(72,5,16,12,"MLP","success score",ORANGE)
arr((21,33),(30,40)); arr((21,29),(30,12)); arr((47,42),(51,42)); arr((68,42),(72,42)); arr((47,11),(51,11)); arr((68,11),(72,11))
ax.annotate("",(75,49),(85,49),arrowprops=dict(arrowstyle="-|>",lw=1,color=INK,connectionstyle="arc3,rad=.55",mutation_scale=8)); ax.text(80,54.6,"8 steps",ha="center",fontsize=6.8,color=INK2)
box(97,35,20,14,"48 grasps","per object\n$(x,y,z,\\psi,\\ell_x,\\ell_y,w)$"); arr((88,42),(97,42))
ax.plot([107,107,38.5],[35,26.5,26.5],color=INK,lw=1); arr((38.5,26.5),(38.5,17)); ax.text(74,27.1,"poses to be scored",fontsize=6.6,color=INK2,ha="center")
box(97,5,20,12,"Refinement","to the middle of\nthe good region"); arr((88,11),(97,11))
box(123,5,24,12,"Checks","contact, pile,\nwidth, engagement"); arr((117,11),(123,11))
box(123,35,24,14,"Grasps","ranked, at most\n3 per object",AQUA,"#ecfaf6"); arr((135,17),(135,35))
save(f,"fig1_architecture")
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
# ---- 3 predictions
f,axs=plt.subplots(2,3,figsize=(6.7,4.1),gridspec_kw=dict(wspace=.03,hspace=.04))
for n,(s,g) in enumerate(zip(sc,G)):
    c=np.s_[:,130:510]; d=s["depth"]/1000.; v,u=np.indices(d.shape)+.5; K,T=s["K"],s["T"]; h=(T[2,0]*(u-K[0,2])/K[0,0]+T[2,1]*(v-K[1,2])/K[1,1]+T[2,2])*d+T[2,3]; ih=axs[0,n].imshow(np.where(d>0,h*100,0)[c],cmap="gray",vmin=0,vmax=16); axs[1,n].imshow(draw_grasps(s["rgb"],g,s["K"],s["T"])[:,260:1020])
    for a in axs[:,n]: a.set_xticks([]),a.set_yticks([]),[v.set_visible(False) for v in a.spines.values()]
    axs[0,n].set_title(f"Scene {n+1}",fontsize=8.5); print("scene",n+1,len(g["score"]),"grasps",len(set(g["id"])),"objects, lean",np.degrees(np.hypot(*g["rot"][:,1:].T)).round().astype(int).tolist())
axs[0,0].set_ylabel("Input: height from depth",fontsize=8.5); axs[1,0].set_ylabel("Best grasp per object",fontsize=8.5)
cm=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#cce3fd","#519ced","#0e3d7e"]); b=f.colorbar(matplotlib.cm.ScalarMappable(cmap=cm),ax=axs[1,:],fraction=.018,pad=.012); b.set_label("Predicted score",fontsize=8); b.outline.set_visible(False); b.ax.tick_params(labelsize=7,length=2)
h=f.colorbar(ih,ax=axs[0,:],fraction=.018,pad=.012); h.set_label("Height (cm)",fontsize=8); h.outline.set_visible(False); h.ax.tick_params(labelsize=7,length=2)
save(f,"fig6_predictions")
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
save(f,"fig7_results")

# ---- teaser: the steps for scene 1
from grasp_diffusion import gripper as gr
s,g=sc[0],G[0]; H,hole,L,x0,y0=net.height_map(s["depth"]/np.float32(1000),g["labels"],s["K"],s["T"],s["area"]); M=net._scene(H,hole,L,x0,y0,s["area"])
pose,p,own=net.net(H,L,x0,y0,.004,list(np.unique(M["top"][M["top"]>=0]))); R=gr.tool_axes(pose[:,3:6]); k=np.argsort(p)
raw=dict(pos=pose[k,:3],width=pose[k,6],score=p[k],id=own[k],approach=R[k][:,:,0],opening=R[k][:,:,1]); top=dict(raw); keep=np.sort(np.concatenate([np.flatnonzero(raw["id"]==o)[-6:] for o in np.unique(own)])); top={n:v[keep] for n,v in raw.items()}
d=s["depth"]/1000.; v,u=np.indices(d.shape)+.5; K,T=s["K"],s["T"]; h=((T[2,0]*(u-K[0,2])/K[0,0]+T[2,1]*(v-K[1,2])/K[1,1]+T[2,2])*d+T[2,3])*(d>0); grey=np.repeat((h.clip(0,.16)/.16*255).astype(np.uint8)[...,None],3,-1)
f,axs=plt.subplots(1,4,figsize=(7.4,1.95),gridspec_kw=dict(wspace=.03)); D=lambda im,q,b:draw_grasps(im,q,K,T,best_only=b)[:,260:1020]
for ax,im,t in zip(axs,(grey[:,130:510],D(s["rgb"],raw,False),D(s["rgb"],top,False),D(s["rgb"],g,True)),("Depth input","48 proposals per object","Highest scores","Refined and checked")): ax.imshow(im); ax.set_title(t,fontsize=8.5); ax.axis("off")
save(f,"teaser")

# ---- 2 network layers
# shapes are checked against the real networks
g,d=m.Generator().eval(),m.Discriminator().eval(); p=torch.rand(1,384,4)
assert g.tokens(p).shape==(1,48,160) and g(torch.rand(1,48,8),torch.rand(1),g.tokens(p)).shape==(1,48,8)
x=torch.rand(1,3,32,16); sh=[]
for l in d.net:
    x=l(x); sh.append(tuple(x.shape[1:]))
assert sh==[(32,32,16),(48,16,8),(48,16,8),(96,8,4),(96,8,4),(128,4,2),(1024,)],sh
assert [l.in_features for l in d.head if hasattr(l,"in_features")]==[1029,192,96] and len(g.enc)==3 and len(g.dec)==5
INK,INK2,BLUE,ORANGE='#191919','#666666','#257de0','#f47230'
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","text.color":INK,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":.04})
f,ax=plt.subplots(figsize=(7.4,5.5)); ax.set_xlim(0,148); ax.set_ylim(0,110); ax.axis("off")
def panel(x,y,w,h,t,c,fc,tx=2): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.5",fc=fc,ec=c,lw=1)); ax.text(x+tx,y+h-4,t,fontsize=8.6,weight="bold")
def box(x,y,w,h,t,sub="",c=INK2,fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1",fc=fc,ec=c,lw=1)); n=sub.count("\n")+1 if sub else 0
    ax.text(x+w/2,y+h/2+1.45*n,t,ha="center",va="center",fontsize=7.6,weight="bold")
    if sub: ax.text(x+w/2,y+h/2-1.7,sub,ha="center",va="center",fontsize=6.5,color=INK2,linespacing=1.2)
def arr(*p,t="",at=None):
    for a,b in zip(p[:-2],p[1:-1]): ax.plot(*zip(a,b),color=INK,lw=.9,solid_capstyle="round")
    ax.annotate("",p[-1],p[-2],arrowprops=dict(arrowstyle="-|>",lw=.9,color=INK,shrinkA=0,shrinkB=0,mutation_scale=7))
    if t: ax.text(*at,t,ha="center",fontsize=6.3,color=INK2)
# (a) generator
panel(0,46,96,64,"(a) Generator",BLUE,"#f1f7fe")
Y=88; box(3,Y,18,12,"Points","384 × 4"); box(27,Y,19,12,"Grouping","48 centres,\n16 neighbours",BLUE); box(52,Y,18,12,"Shared MLP","max-pool\n+ position",BLUE); box(76,Y,17,12,"Encoder × 3","self-attention\n4 heads",BLUE)
arr((21,94),(27,94)); arr((46,94),(52,94)); arr((70,94),(76,94))
Y=66; box(3,Y,18,12,"Noisy grasps","48 × 8"); box(27,Y,19,12,"MLP","48 × 160",BLUE); box(52,Y,18,12,"Decoder × 5","see (b)",BLUE); box(76,Y,17,12,"Clean grasps","48 × 8")
arr((21,72),(27,72)); arr((46,72),(52,72)); arr((70,72),(76,72)); arr((84.5,88),(84.5,83),(61,83),(61,78),t="object tokens, 48 × 160",at=(72.8,84))
box(3,49,18,11,"Time $t$"); box(27,49,19,11,"Sin/cos + MLP","1 × 160",BLUE); arr((21,54.5),(27,54.5)); arr((46,54.5),(61,54.5),(61,66),t="modulation",at=(53.5,55.5))
# (b) block
panel(101,46,47,64,"(b) Decoder block",BLUE,"#f1f7fe")
for y,t,s in((86,"Cross-attention","to the object tokens"),(60,"MLP","160 – 480 – 160")): box(111,y,27,8,t,s,BLUE)
for y in(97,71): box(111,y,27,5,"Norm, scale and shift",c=BLUE)
arr((124.5,105),(124.5,102)); 
for a,b,n in((97,86,81),(71,60,55)):
    arr((124.5,a),(124.5,b+8)); arr((124.5,b),(124.5,n+1.6)); ax.text(124.5,n,"+",ha="center",va="center",fontsize=9,bbox=dict(boxstyle="circle,pad=.12",fc="white",ec=INK,lw=.9))
    top=a+6.4 if a==97 else a+6.4; ax.plot([124.5,143,143],[top,top,n],color=INK,lw=.9); arr((143,n),(126.2,n))
arr((124.5,79.4),(124.5,76)); arr((124.5,53.4),(124.5,48))
for a in(97,71): arr((105,a+2.5),(111,a+2.5))
ax.text(104.4,99.5,"$t$",ha="right",va="center",fontsize=8); ax.text(104.4,73.5,"$t$",ha="right",va="center",fontsize=8)
# (c) discriminator
panel(0,0,148,41,"(c) Discriminator",ORANGE,"#fef3ec")
box(3,18,19,14,"Patch","3 × 32 × 16\nheight, object,\nneighbours")
S=[("Conv 32","32 × 16"),("Conv 48","16 × 8, /2"),("Conv 48","16 × 8"),("Conv 96","8 × 4, /2"),("Conv 96","8 × 4"),("Conv 128","4 × 2, /2")]; X=26; arr((22,25),(26,25))
for i,(t,s) in enumerate(S):
    box(X,19,13.6,12,t,s,ORANGE); arr((X+13.6,25),(X+16,25)); X+=16
box(122,18,23,14,"Fully connected","1029 – 192 – 96 – 1",ORANGE)
box(92,3,24,9,"Pose","5 values"); arr((116,7.5),(128,7.5),(128,18)); box(134,3,11,9,"Score","0 – 1"); arr((139.5,18),(139.5,12))
save(f,"fig2_networks")
