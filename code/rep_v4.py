# Terrain-only alpha profile under spatial block CV; region may be several tiles joined by '+'
import sys,numpy as np,pandas as pd,pickle,time
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import os
name=sys.argv[1]; tags=sys.argv[2].split('+'); TY=sys.argv[3].split(','); CAP=int(sys.argv[4]); NT=int(sys.argv[5]) if len(sys.argv)>5 else 150
T9=['slope','aspect','curvature','tri','twi','spi','sti','streams','elevation']; T7=[f for f in T9 if f not in ('slope','curvature')]
MODEL=sys.argv[6] if len(sys.argv)>6 else 'rf'; NESTED=(MODEL=='rf') and not (len(sys.argv)>7 and sys.argv[7]=='fixed')
GS='rgrad_0.6'; SETS={'T9':T9,'T9+G*':T9+[GS]}
import json as _j
if os.environ.get('EXTRASETS'): SETS.update({k:T9+v for k,v in _j.load(open(os.environ['EXTRASETS'])).items()})
if os.environ.get('NONEST')=='1': NESTED=False
SC=(25,50,100,250,500,1000)
FAM={'FRAC':[f'rgrad_{a}' for a in (0.4,0.5,0.6,0.7,0.8,0.9)],'SSLOPE':[f'sslope_{c}' for c in SC],'RELIEF':[f'relief_{c}' for c in SC],'TPI':[f'tpi_{c}' for c in SC]} if NESTED else {}
EXTRA=sorted(set(sum(FAM.values(),[])))
FEAT=sorted(set(sum(SETS.values(),[]))|set(EXTRA))
RAW={k:[] for k in FEAT}; Ms=[]; LAB=[]; BLKs=[]; shapes=[]; polys=[]; off=0; h=None
for ti,tag in enumerate(tags):
    d=np.load(f'rep/{tag}_stack.npz'); m=d['mask']; H,W=m.shape; h=float(d['h']); shapes.append((off,H,W))
    d2=np.load(f'rep/{tag}_v3.npz') if os.path.exists(f'rep/{tag}_v3.npz') else None
    mr=m.ravel()
    for k in FEAT: RAW[k].append(np.nan_to_num((d[k] if k in d.files else d2[k]).ravel()[mr].astype(np.float32)))
    Ms.append(m.ravel()); LAB.append(d['lab_any'].ravel())
    Bk=int(round(2000/h)); rr,cc=np.divmod(np.arange(H*W),W); BLKs.append(ti*10**7+(rr//Bk)*1000+(cc//Bk))
    for p in pickle.load(open(f'rep/{tag}_polys.pkl','rb')):
        c=p['cells'][m.ravel()[p['cells']]]
        if len(c): polys.append(dict(type=p['type'],cells=c+off,group=(ti,p['group']),blk=None))
    off+=H*W
RAW={k:np.concatenate(v) for k,v in RAW.items()}; M=np.concatenate(Ms); CM=np.full(M.size,-1,np.int64); CM[M]=np.arange(M.sum()); lab_any=np.concatenate(LAB); BLK=np.concatenate(BLKs)
groups={}
for p in polys: groups.setdefault(p['group'],[]).append(p)
gid=list(groups); gcells={g:np.concatenate([p['cells'] for p in groups[g]]) for g in gid}
gblk=np.array([np.bincount(BLK[gcells[g]]%10**9 if False else np.searchsorted(np.unique(BLK[gcells[g]]),BLK[gcells[g]])).argmax() for g in gid])
gblk=np.array([np.unique(BLK[gcells[g]])[k] for g,k in zip(gid,gblk)])   # block holding most of the group's cells
gidx={g:i for i,g in enumerate(gid)}; GB={g:b for g,b in zip(gid,gblk)}
BUF=max(1,int(round(250/h)))
def mat(fac,c):
    cols=[]
    for n in fac:
        a=RAW[n][CM[c]]
        if n=='aspect':
            flat=a<0; r=np.radians(np.where(flat,0,a)); cols+=[np.where(flat,0,np.sin(r)),np.where(flat,0,np.cos(r))]
        else: cols.append(a)
    return np.stack(cols,1)
def dilate(tbm):
    out=np.zeros_like(tbm)
    for o,H,W in shapes: out[o:o+H*W]=binary_dilation(tbm[o:o+H*W].reshape(H,W),iterations=BUF).ravel()
    return out
def sample(trp,allowed,rng):
    pos=[];wp=[];pb=[]
    for p in trp:
        c=p['cells'][allowed[p['cells']]]
        if len(c)==0: continue
        s=rng.choice(c,min(CAP,len(c)),replace=False); pos.append(s); wp.append(np.full(len(s),1/len(s))); pb.append(np.full(len(s),GB[p['group']]))
    pos=np.concatenate(pos); wp=np.concatenate(wp); sample.pb=np.concatenate(pb); return pos,wp/wp.sum()*len(pos)
def wauc(y,s,w): return roc_auc_score(y,s,sample_weight=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum()))
rows=[]; t0=time.time()
R0=int(os.environ.get('REP0','0'))
for rep in range(R0,R0+int(os.environ.get('NREP','2'))):
    rng0=np.random.default_rng(500+rep); ub=np.unique(BLK[M]); rng0.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
    for f in range(int(os.environ.get('FOLD0','0')),int(os.environ.get('FOLD0','0'))+int(os.environ.get('NFOLD','5'))):
        run=rep*5+f; tb=np.array([b for b,i in fold.items() if i==f]); te_g={g for g,b in zip(gid,gblk) if b in set(tb.tolist())}; rng=np.random.default_rng(20000+run)
        tbm=np.isin(BLK,tb)&M; allowed=M&~dilate(tbm)
        p_=np.flatnonzero(tbm&~lab_any); neg_te=rng.choice(p_,min(50000,len(p_)),replace=False); neg_tr_pool=np.flatnonzero(allowed&~lab_any); nbg=len(p_)
        for t in TY:
            tep=[p for p in polys if p['type']==t and p['group'] in te_g]; trp=[p for p in polys if p['type']==t and p['group'] not in te_g]
            if len(tep)<3 or len(trp)<10: continue
            cp=np.concatenate([p['cells'] for p in tep]); wc=np.concatenate([np.full(len(p['cells']),1/len(p['cells'])) for p in tep])
            pos,wp=sample(trp,allowed,rng); ng=rng.choice(neg_tr_pool,min(4*len(pos),len(neg_tr_pool)),replace=False)
            Xc=np.r_[pos,ng]; y=np.r_[np.ones(len(pos)),np.zeros(len(ng))]; w=np.r_[wp,np.full(len(ng),len(pos)/len(ng))]
            yy=np.r_[np.ones(len(cp)),np.zeros(len(neg_te))]; ww=np.r_[wc,np.full(len(neg_te),1.0)]
            def fit(fac,X_,y_,w_,nt=NT):
                if MODEL=='gbm': return HistGradientBoostingClassifier(max_iter=200,random_state=run).fit(mat(fac,X_),y_,sample_weight=w_)
                return RandomForestClassifier(n_estimators=nt,min_samples_leaf=5,max_features='sqrt',n_jobs=2,random_state=run).fit(mat(fac,X_),y_,sample_weight=w_)
            todo=dict(SETS); chosen={}
            if FAM:
                xb=np.r_[sample.pb,BLK[ng]]                     # block of each training cell; positives take their group's block
                trb=np.unique(xb); r2=np.random.default_rng(777+run); r2.shuffle(trb); hA=trb[:len(trb)//2]; hB=trb[len(trb)//2:]
                inA=np.isin(xb,hA); inB=~inA
                nearB=dilate(np.isin(BLK,hB)&M)[Xc]; nearA=dilate(np.isin(BLK,hA)&M)[Xc]   # 250 m buffer between inner halves
                SPL=((inA&~nearB,inB),(inB&~nearA,inA))
                for fam,cands in FAM.items():
                    sc=[]
                    for cnd in cands:
                        v=[]
                        for tr_,te_ in SPL:
                            if y[te_].sum()<3 or (y[te_]==0).sum()<3 or y[tr_].sum()<3: continue
                            mm=fit(T9+[cnd],Xc[tr_],y[tr_],w[tr_],60); v.append(roc_auc_score(y[te_],mm.predict_proba(mat(T9+[cnd],Xc[te_]))[:,1],sample_weight=w[te_]))
                        sc.append(np.mean(v) if v else -1)
                    best=cands[int(np.argmax(sc))]; chosen[fam]=best; todo[f'T9+{fam}']=T9+[best]
                C3=[chosen['SSLOPE'],chosen['RELIEF'],chosen['TPI']]; todo['T9+C3']=T9+C3; todo['T9+C3+G*']=T9+C3+[GS]; chosen['C3']='|'.join(C3)
            for sname,fac in todo.items():
                m=fit(fac,Xc,y,w)
                sp=m.predict_proba(mat(fac,cp))[:,1]; sn=m.predict_proba(mat(fac,neg_te))[:,1]; auc=wauc(yy,np.r_[sp,sn],ww)
                vals=np.r_[sn,sp]; wq=np.r_[np.full(len(sn),nbg/len(sn)),np.ones(len(sp))]; o=np.argsort(vals); cw=np.cumsum(wq[o])/wq.sum(); q20=vals[o][min(np.searchsorted(cw,0.8),len(vals)-1)]
                rows.append(dict(region=name,run=run,type=t,set=sname,model=MODEL,chosen=chosen.get(sname.split('+')[-1] if not sname.startswith('T9+C3') else 'C3',''),auc=auc,cap20=(wc*(sp>=q20)).sum()/wc.sum(),n_test=len(tep),n_train=len(trp),n_pos=len(pos)))
        print(name,'run',run,'%.0fs'%(time.time()-t0),flush=True); pd.DataFrame(rows).to_csv(f'rep/v4_{name}_{MODEL}{"" if NESTED or MODEL!="rf" else "_fixed"}{os.environ.get('SUF','')}.csv',index=False)
print('done',name)
