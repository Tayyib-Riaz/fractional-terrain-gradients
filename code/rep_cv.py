# Terrain-only alpha profile under spatial block CV; region may be several tiles joined by '+'
import sys,numpy as np,pandas as pd,pickle,time
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
name=sys.argv[1]; tags=sys.argv[2].split('+'); TY=sys.argv[3].split(','); CAP=int(sys.argv[4]); NT=int(sys.argv[5]) if len(sys.argv)>5 else 150
T9=['slope','aspect','curvature','tri','twi','spi','sti','streams','elevation']; T7=[f for f in T9 if f not in ('slope','curvature')]
MODE=sys.argv[6] if len(sys.argv)>6 else 'v2'; SETS={'T9':T9,'T7':T7}
if MODE=='v2':
    for a in (0.5,0.7,0.8,0.9,1.25,1.5): SETS[f'T9+g{a}']=T9+[f'fgrad_{a}']
    for a in (0.8,1.25): SETS[f'T7+g{a}']=T7+[f'fgrad_{a}']
elif MODE=='dev':
    for a in (0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5): SETS[f'T9+r{a}']=T9+[f'rgrad_{a}']; SETS[f'T7+r{a}']=T7+[f'rgrad_{a}']
elif MODE=='mem':
    for a in (0.5,0.6,0.7,0.8,0.9):
        for ell in (125,250,500,1000,2000,4000): SETS[f'T9+t{a}_{ell}']=T9+[f'tgrad_{a}_{ell}']
else:
    import json; SETS.update({k:T9+v if not k.startswith('T7') else v for k,v in json.load(open(MODE)).items()})
FEAT=sorted(set(sum(SETS.values(),[])))
RAW={k:[] for k in FEAT}; Ms=[]; LAB=[]; BLKs=[]; shapes=[]; polys=[]; off=0; h=None
for ti,tag in enumerate(tags):
    d=np.load(f'rep/{tag}_stack.npz'); m=d['mask']; H,W=m.shape; h=float(d['h']); shapes.append((off,H,W))
    import os
    if os.path.exists(f'rep/{tag}_v3.npz'): d={**{k:d[k] for k in d.files},**dict(np.load(f'rep/{tag}_v3.npz'))}
    for k in FEAT: RAW[k].append(np.nan_to_num(d[k].ravel().astype(np.float32)))
    Ms.append(m.ravel()); LAB.append(d['lab_any'].ravel())
    Bk=int(round(2000/h)); rr,cc=np.divmod(np.arange(H*W),W); BLKs.append(ti*10**7+(rr//Bk)*1000+(cc//Bk))
    for p in pickle.load(open(f'rep/{tag}_polys.pkl','rb')):
        c=p['cells'][m.ravel()[p['cells']]]
        if len(c): polys.append(dict(type=p['type'],cells=c+off,group=(ti,p['group']),blk=None))
    off+=H*W
RAW={k:np.concatenate(v) for k,v in RAW.items()}; M=np.concatenate(Ms); lab_any=np.concatenate(LAB); BLK=np.concatenate(BLKs)
groups={}
for p in polys: groups.setdefault(p['group'],[]).append(p)
gid=list(groups); gcells={g:np.concatenate([p['cells'] for p in groups[g]]) for g in gid}
gblk=np.array([np.bincount(BLK[gcells[g]]%10**9 if False else np.searchsorted(np.unique(BLK[gcells[g]]),BLK[gcells[g]])).argmax() for g in gid])
gblk=np.array([np.unique(BLK[gcells[g]])[k] for g,k in zip(gid,gblk)])   # block holding most of the group's cells
gidx={g:i for i,g in enumerate(gid)}
BUF=max(1,int(round(250/h)))
def mat(fac,c):
    cols=[]
    for n in fac:
        a=RAW[n][c]
        if n=='aspect':
            flat=a<0; r=np.radians(np.where(flat,0,a)); cols+=[np.where(flat,0,np.sin(r)),np.where(flat,0,np.cos(r))]
        else: cols.append(a)
    return np.stack(cols,1)
def dilate(tbm):
    out=np.zeros_like(tbm)
    for o,H,W in shapes: out[o:o+H*W]=binary_dilation(tbm[o:o+H*W].reshape(H,W),iterations=BUF).ravel()
    return out
def sample(trp,allowed,rng):
    pos=[];wp=[]
    for p in trp:
        c=p['cells'][allowed[p['cells']]]
        if len(c)==0: continue
        s=rng.choice(c,min(CAP,len(c)),replace=False); pos.append(s); wp.append(np.full(len(s),1/len(s)))
    pos=np.concatenate(pos); wp=np.concatenate(wp); return pos,wp/wp.sum()*len(pos)
def wauc(y,s,w): return roc_auc_score(y,s,sample_weight=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum()))
rows=[]; t0=time.time()
RUNS=[int(x) for x in os.environ.get('RUNS','0,1,2,3,4,5,6,7,8,9').split(',')]; SUF=os.environ.get('SUF','')
for rep in range(2):
    rng0=np.random.default_rng(500+rep); ub=np.unique(BLK[M]); rng0.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
    for f in range(5):
        run=rep*5+f
        if run not in RUNS: continue
        tb=np.array([b for b,i in fold.items() if i==f]); te_g={g for g,b in zip(gid,gblk) if b in set(tb.tolist())}; rng=np.random.default_rng(20000+run)
        tbm=np.isin(BLK,tb)&M; allowed=M&~dilate(tbm)
        p_=np.flatnonzero(tbm&~lab_any); neg_te=rng.choice(p_,min(50000,len(p_)),replace=False); neg_tr_pool=np.flatnonzero(allowed&~lab_any); nbg=len(p_)
        for t in TY:
            tep=[p for p in polys if p['type']==t and p['group'] in te_g]; trp=[p for p in polys if p['type']==t and p['group'] not in te_g]
            if len(tep)<3 or len(trp)<10: continue
            cp=np.concatenate([p['cells'] for p in tep]); wc=np.concatenate([np.full(len(p['cells']),1/len(p['cells'])) for p in tep])
            pos,wp=sample(trp,allowed,rng); ng=rng.choice(neg_tr_pool,min(4*len(pos),len(neg_tr_pool)),replace=False)
            Xc=np.r_[pos,ng]; y=np.r_[np.ones(len(pos)),np.zeros(len(ng))]; w=np.r_[wp,np.full(len(ng),len(pos)/len(ng))]
            yy=np.r_[np.ones(len(cp)),np.zeros(len(neg_te))]; ww=np.r_[wc,np.full(len(neg_te),1.0)]
            for sname,fac in SETS.items():
                m=RandomForestClassifier(n_estimators=NT,min_samples_leaf=5,max_features='sqrt',n_jobs=2,random_state=run).fit(mat(fac,Xc),y,sample_weight=w)
                sp=m.predict_proba(mat(fac,cp))[:,1]; sn=m.predict_proba(mat(fac,neg_te))[:,1]; auc=wauc(yy,np.r_[sp,sn],ww)
                vals=np.r_[sn,sp]; wq=np.r_[np.full(len(sn),nbg/len(sn)),np.ones(len(sp))]; o=np.argsort(vals); cw=np.cumsum(wq[o])/wq.sum(); q20=vals[o][min(np.searchsorted(cw,0.8),len(vals)-1)]
                rows.append(dict(region=name,run=run,type=t,set=sname,auc=auc,cap20=(wc*(sp>=q20)).sum()/wc.sum(),n_test=len(tep),n_train=len(trp),n_pos=len(pos)))
        print(name,'run',run,'%.0fs'%(time.time()-t0),flush=True); pd.DataFrame(rows).to_csv(f'rep/cv_{name}.csv' if MODE=='v2' else f'rep/cv_{name}_{os.path.basename(MODE).split(".")[0]}{SUF}.csv',index=False)
print('done',name)
