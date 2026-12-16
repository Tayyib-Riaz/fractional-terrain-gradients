import pandas as pd,numpy as np,glob,sys
from scipy import stats
R=0.28   # largest regional mean of the realised test/train cell ratio after buffering (outputs/realised_ratios.csv)
def load(name,model='rf',fixed=False):
    fs=sorted(glob.glob(f'rep/v3_{name}_{model}{"_fixed" if fixed else ""}*.csv')); fs=[f for f in fs if (('_fixed' in f)==fixed)]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None
def ct(d):
    d=np.asarray(d); n=len(d); s=d.std(ddof=1); se=s*np.sqrt(1/n+R); return d.mean(),s/np.sqrt(n),se,(2*stats.t.sf(abs(d.mean()/se),n-1) if s>0 else 1),(d>0).sum(),n
def summary(D,base='T9'):
    out=[]
    for t in D.type.unique():
        b=D[(D.type==t)&(D.set==base)].set_index('run').auc
        for s in D.set.unique():
            if s==base: continue
            x=D[(D.type==t)&(D.set==s)].set_index('run').auc; i=x.index.intersection(b.index)
            m,se,sec,p,npos,n=ct(x.loc[i]-b.loc[i]); ch=D[(D.type==t)&(D.set==s)].chosen.dropna().astype(str)
            out.append(dict(type=t,set=s,base_auc=b.mean(),d=m,se=se,se_c=sec,p=p,pos=f'{npos}/{n}',chosen=ch.value_counts().head(2).to_dict() if len(ch) and ch.iloc[0] not in ('','nan') else ''))
    return pd.DataFrame(out)
if __name__=='__main__':
    for nm in sys.argv[1:]:
        model='gbm' if nm.endswith(':gbm') else 'rf'; fx=nm.endswith(':fixed'); n=nm.split(':')[0]
        D=load(n,model,fx)
        if D is None: print(nm,'missing'); continue
        S=summary(D); print(f'\n##### {nm}  runs={D.run.nunique()}'); pd.set_option('display.width',250); print(S.to_string(index=False,float_format=lambda v:f'{v:+.4f}' if abs(v)<0.5 else f'{v:.3f}'))
