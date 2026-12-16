# Realised test/train ratios after buffering, per region and fold evaluation (cells of the analysis domain)
import sys,numpy as np,pandas as pd
from scipy.ndimage import binary_dilation
REG={'mz12':['mz12'],'nv30':['nv30'],'waR10':['waR10'],'waT10':['waT10'],'dk':['dkA','dkB','dkC','dkD'],'wc':['wc']}
rows=[]
for name,tags in REG.items():
    Ms=[];BLKs=[];shapes=[];off=0
    for ti,tag in enumerate(tags):
        d=np.load(f'rep/{tag}_stack.npz'); m=d['mask']; H,W=m.shape; h=float(d['h']); shapes.append((off,H,W)); Ms.append(m.ravel())
        Bk=int(round(2000/h)); rr,cc=np.divmod(np.arange(H*W),W); BLKs.append(ti*10**7+(rr//Bk)*1000+(cc//Bk)); off+=H*W
    M=np.concatenate(Ms); BLK=np.concatenate(BLKs); BUF=max(1,int(round(250/h)))
    for rep in range(2):
        rng0=np.random.default_rng(500+rep); ub=np.unique(BLK[M]); rng0.shuffle(ub); fold={b:i%5 for i,b in enumerate(ub)}
        for f in range(5):
            tb=np.array([b for b,i in fold.items() if i==f]); tbm=np.isin(BLK,tb)&M; dil=np.zeros_like(tbm)
            for o,H,W in shapes: dil[o:o+H*W]=binary_dilation(tbm[o:o+H*W].reshape(H,W),iterations=BUF).ravel()
            allowed=M&~dil; rows.append(dict(region=name,run=rep*5+f,test_cells=int(tbm.sum()),train_cells=int(allowed.sum()),ratio=tbm.sum()/allowed.sum()))
    print(name,'done',flush=True)
T=pd.DataFrame(rows); T.to_csv('outputs/realised_ratios.csv',index=False); print(T.groupby('region').ratio.agg(['mean','min','max']).round(4))
