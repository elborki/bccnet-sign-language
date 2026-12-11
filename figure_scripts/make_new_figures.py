import sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,'scripts')); import train_baseline as tb
# folder with the extracted keypoint metadata (meta.json); set DATA_DIR to your own path
U=os.environ.get('DATA_DIR', os.path.join(ROOT,'data'))+os.sep
C=['#2a78d6','#eb6834','#1baf7a']; INK='#333333'; GRID='#e5e5e5'
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.edgecolor':'#999','axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})
BONES=tb.HAND_BONES
def draw(ax,X,col,t,ok):
    # X: (T,53,2)
    for off,o in ((0,ok[0]),(21,ok[1])):
        if not o[t]: continue
        H=X[t,off:off+21]
        for p,c in BONES: ax.plot([H[p,0],H[c,0]],[H[p,1],H[c,1]],color=col,lw=1.0)
    F=X[t,42:53]; ax.scatter(F[:,0],F[:,1],s=6,color=col,zorder=3)
# ---- Fig: keypoints, same sign by 3 signers, raw vs normalised
d=dict(np.load(U+'karsl_examples.npz',allow_pickle=True))
raw=tb.features(d,'none'); cen=tb.features(d,'center')
sign=sorted(set(d['sign'].tolist()))[0]
idx=[int(np.where((d['sign']==sign)&(d['signer']==g))[0][0]) for g in ['01','02','03']]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.9))
for k,(A,ttl) in enumerate([(raw,'(a) raw MediaPipe image coordinates'),(cen,'(b) body-centred, shoulder-scaled')]):
    ax=axs[k]
    for j,i in enumerate(idx):
        ok=(d['lhand_ok'][i],d['rhand_ok'][i])
        draw(ax,A[i],C[j],15,ok)
        for off,o in ((0,ok[0]),(21,ok[1])):
            w=A[i][:,off][o.astype(bool)]
            if len(w)>3: ax.plot(w[:,0],w[:,1],ls=':',lw=1.0,color=C[j])
        ax.plot([],[],color=C[j],lw=1.5,label=f'signer {d["signer"][i]}')
    ax.invert_yaxis(); ax.set_aspect('equal','datalim'); ax.set_title(ttl,fontsize=9,color=INK)
    ax.grid(color=GRID,lw=0.5); ax.tick_params(labelsize=7)
    ax.set_xlabel('x (image units)' if k==0 else 'x (shoulder widths)'); ax.set_ylabel('y (image units)' if k==0 else 'y (shoulder widths)')
axs[0].legend(fontsize=7,frameon=False,loc='lower left')
fig.tight_layout(); fig.savefig('figures/keypoints_example.pdf'); fig.savefig('figures/keypoints_example.png',dpi=200)
print('sign',sign,'idx',idx)
# ---- Fig: class distribution KArSL per signer
m=json.load(open(U+'meta.json'))['karsl']
sg=np.array(m['signer']); sn=np.array(m['sign']); signs=sorted(set(sn))
fig,ax=plt.subplots(figsize=(6.6,1.9))
for j,g in enumerate(['01','02','03']):
    cnt=[int(((sg==g)&(sn==s)).sum()) for s in signs]
    ax.plot(range(len(signs)),cnt,marker='o',ms=2.5,lw=1.0,color=C[j],label=f'signer {g}')
ax.set_xlabel('sign class (KArSL ID 0071–0170, in order)'); ax.set_ylabel('samples')
ax.set_xticks([0,24,49,74,99]); ax.set_xticklabels([signs[i] for i in [0,24,49,74,99]])
ax.grid(axis='y',color=GRID,lw=0.5); ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=7,frameon=False,ncol=3,loc='lower left'); fig.tight_layout()
fig.savefig('figures/class_distribution.pdf'); fig.savefig('figures/class_distribution.png',dpi=200)
# ---- Fig: per-class accuracy sorted, signer 02
r=json.load(open(os.path.join(ROOT,'results','preds_t02.json')))
fig,ax=plt.subplots(figsize=(6.6,2.2))
for j,(mname,lab) in enumerate([('cnn','1D-CNN (82.0%)'),('transformer','Transformer (77.6%)')]):
    y=np.array(r[mname]['y']);p=np.array(r[mname]['pred'])
    pc=np.sort([(p[y==c]==c).mean()*100 for c in range(100)])[::-1]
    ax.plot(range(1,101),pc,lw=2,color=C[j],label=lab)
ax.set_xlabel('sign classes, sorted from best to worst'); ax.set_ylabel('accuracy (%)')
ax.grid(color=GRID,lw=0.5); ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=7,frameon=False,loc='lower left')
fig.tight_layout(); fig.savefig('figures/perclass_signer02.pdf'); fig.savefig('figures/perclass_signer02.png',dpi=200)
