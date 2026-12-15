# Feasibility: does a fractional terrain derivative improve spatially validated type-specific RF models?
import sys,os,numpy as np,pandas as pd,pickle
sys.path.insert(0,'code'); from s1lib import *
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score
V='v3'; d=__import__('mzdata').load(); names=list(d['names']); S=d['stack']; mask=d['mask']; lab_any=d['lab_any']
FR=np.load('v3/frac/frac_v3_rasters.npz'); polys=pickle.load(open(V+'/polys.pkl','rb')); H,Wd=mask.shape; M=mask.ravel()
POOL=['slope','aspect','curvature','tri','solar','twi','spi','sti','streams','rainfall','Geology','fault','regolith','roads','elevation','pga']
import sys as _s; MODE=_s.argv[1]
P14=[f for f in POOL if f not in ('slope','curvature')]
if MODE=='v3dev':
    SETS={'P16':POOL,'P14':P14}
    for a in (0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.25,1.5): SETS[f'P16+rgrad_{a}']=POOL+[f'rgrad_{a}']
    for a in (0.5,0.6,0.7,0.8,0.9,1.0): SETS[f'P14+rgrad_{a}']=P14+[f'rgrad_{a}']
    REPS=(0,1)
elif MODE=='reps':
    SETS={'P16':POOL,'P14':P14}
    for a in (0.6,0.7,0.75,0.8,0.9,1.25,1.5): SETS[f'P16+fgrad_{a}']=POOL+[f'fgrad_{a}']
    for a in (0.75,0.8): SETS[f'P14+fgrad_{a}']=P14+[f'fgrad_{a}']
    REPS=(2,3,4)
else:
    SETS={'P16':POOL}
    for a in (0.5,0.75,1.25,1.5): SETS[f'P16+glgrad_{a}']=POOL+[f'glgrad_{a}']
    for K in (10,20,80,160): SETS[f'P16+glK{K}_0.75']=POOL+[f'glK{K}_0.75']
    SETS['P14+glgrad_0.75']=P14+['glgrad_0.75']
    REPS=(0,1)
RAW={n:np.nan_to_num(S[names.index(n)].ravel().astype(np.float32)) for n in POOL}
for k in FR.files: RAW[k]=np.nan_to_num(FR[k].ravel().astype(np.float32))
def mat(fac,c):
    cols=[];grp=[]
    for n in fac:
        a=RAW[n][c]
        if n=='Geology':
            for g in range(1,8): cols.append((np.rint(a)==g).astype(np.float32)); grp.append(n)
        elif n=='aspect':
            flat=a<0; r=np.radians(np.where(flat,0,a)); cols+=[np.where(flat,0,np.sin(r)),np.where(flat,0,np.cos(r))]; grp+=[n,n]
        else: cols.append(a); grp.append(n)
    return np.stack(cols,1),np.array(grp)
TY=['RF','DF','Slide']; groups={}
for p in polys: groups.setdefault(p['group'],[]).append(p)
gid=np.array(sorted(groups)); gcells={g:np.concatenate([p['cells'] for p in groups[g]]) for g in gid}
rr,cc=np.divmod(np.arange(M.size),Wd); cx=np.array([np.mean(gcells[g]%Wd) for g in gid]); cy=np.array([np.mean(gcells[g]//Wd) for g in gid])
Bk=160; BLK=(rr//Bk)*1000+(cc//Bk); gblk=(cy//Bk).astype(int)*1000+(cx//Bk).astype(int)
def sample(trp,allowed,rng):
    pos=[];wp=[]
    for p in trp:
        c=p['cells'][allowed[p['cells']]]
        if len(c)==0: continue
        s=rng.choice(c,min(50,len(c)),replace=False); pos.append(s); wp.append(np.full(len(s),1/len(s)))
    pos=np.concatenate(pos); wp=np.concatenate(wp); return pos,wp/wp.sum()*len(pos)
def wauc(y,s,w): return roc_auc_score(y,s,sample_weight=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum()))
rows=[]
for rep in REPS:
    rng0=np.random.default_rng(500+rep); ub=np.unique(BLK[M]); rng0.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
    for f in range(5):
        run=rep*5+f; tb=np.array([b for b,i in fold.items() if i==f]); te_g=set(gid[np.isin(gblk,tb)])
        rng=np.random.default_rng(20000+run)
        tbm=np.isin(BLK,tb)&M; buf=binary_dilation(tbm.reshape(H,Wd),iterations=20).ravel(); allowed=M&~buf
        p_=np.flatnonzero(tbm&~lab_any); neg_te=rng.choice(p_,min(50000,len(p_)),replace=False); neg_tr_pool=np.flatnonzero(allowed&~lab_any); nbg=len(p_)
        for t in TY:
            tep=[p for p in polys if p['type']==t and p['group'] in te_g]
            if not tep: continue
            cp=np.concatenate([p['cells'] for p in tep]); wc=np.concatenate([np.full(len(p['cells']),1/len(p['cells'])) for p in tep])
            trp=[p for p in polys if p['type']==t and p['group'] not in te_g]
            pos,wp=sample(trp,allowed,rng); ng=rng.choice(neg_tr_pool,min(5*len(pos),len(neg_tr_pool)),replace=False)
            Xc=np.r_[pos,ng]; y=np.r_[np.ones(len(pos)),np.zeros(len(ng))]; w=np.r_[wp,np.full(len(ng),len(pos)/len(ng))]
            yy=np.r_[np.ones(len(cp)),np.zeros(len(neg_te))]; ww=np.r_[wc,np.full(len(neg_te),1.0)]
            for sname,fac in SETS.items():
                X,grp=mat(fac,Xc); m=rf(run).fit(X,y,sample_weight=w)
                sp=m.predict_proba(mat(fac,cp)[0])[:,1]; sn=m.predict_proba(mat(fac,neg_te)[0])[:,1]
                auc=wauc(yy,np.r_[sp,sn],ww)
                # capture in top 20% of test area (area-weighted quantile)
                vals=np.r_[sn,sp]; wq=np.r_[np.full(len(sn),nbg/len(sn)),np.ones(len(sp))]; o=np.argsort(vals); cw=np.cumsum(wq[o])/wq.sum()
                q20=vals[o][np.searchsorted(cw,0.8)]; q10=vals[o][np.searchsorted(cw,0.9)]
                cap20=(wc*(sp>=q20)).sum()/wc.sum(); cap10=(wc*(sp>=q10)).sum()/wc.sum()
                imp=np.nan; allimp={}
                fr=[n for n in fac if n.startswith(('fgrad','flap','gl','rgrad','tgrad'))]
                Xt,g2=mat(fac,np.r_[cp,neg_te]); perm=rng.permutation(len(Xt))
                todo=fr
                for n in todo:
                    j=np.flatnonzero(g2==n); Xp=Xt.copy(); Xp[:,j]=Xt[perm][:,j]; allimp[n]=auc-wauc(yy,m.predict_proba(Xp)[:,1],ww)
                if fr: imp=allimp[fr[0]]
                rows.append(dict(run=run,type=t,set=sname,auc=auc,cap10=cap10,cap20=cap20,frac_imp=imp,**{'imp_'+k:v for k,v in allimp.items()}))
        print('run',run,flush=True)
        pd.DataFrame(rows).to_csv(f'v3/frac/frac_cv_{MODE}.csv',index=False)
print('done')
