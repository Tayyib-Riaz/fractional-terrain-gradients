import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
CAT={'Geology':list(range(1,8))}
# ---------------- sparse fuzzy additive (zero-order TSK) model ----------------
class SFAM:
    """Zero-order Takagi-Sugeno model with single-antecedent rules:
       logit p(x) = b + sum_j sum_k w_jk mu_jk(x_j);  mu_jk = triangular Ruspini partition (5 sets) fitted on training data.
       Weighted logistic loss + group-lasso penalty lam * sum_j sqrt(K_j) ||w_j||  (convex; solved by FISTA)."""
    def __init__(self,lam=1e-3,K=5,iters=400): self.lam=lam; self.K=K; self.iters=iters
    def _basis(self,Xd):
        B=[];G=[]
        for gi,(n,kind,par) in enumerate(self.spec):
            x=Xd[n]
            if kind=='cat': M=np.stack([(np.rint(x)==c).astype(float) for c in par],1)
            elif kind=='circ':
                ctr=np.arange(0,360,45); dd=np.abs(((x[:,None]-ctr[None,:])+180)%360-180); M=np.clip(1-dd/45,0,1); M[x<0]=0
            else:
                c=par; M=np.zeros((len(x),len(c)))
                xc=np.clip(x,c[0],c[-1])
                for k in range(len(c)):
                    if k>0: m=(xc>=c[k-1])&(xc<=c[k]); M[m,k]=(xc[m]-c[k-1])/max(c[k]-c[k-1],1e-12)
                    if k<len(c)-1: m=(xc>=c[k])&(xc<=c[k+1]); M[m,k]=np.maximum(M[m,k],(c[k+1]-xc[m])/max(c[k+1]-c[k],1e-12))
            B.append(M); G+= [gi]*M.shape[1]
        return np.concatenate(B,1),np.array(G)
    def fit(self,Xd,y,w,fac):
        self.fac=fac; self.spec=[]
        for n in fac:
            x=Xd[n]
            if n in CAT: self.spec.append((n,'cat',CAT[n]))
            elif n=='aspect': self.spec.append((n,'circ',None))
            else:
                q=np.unique(np.quantile(x,[0.02,0.25,0.5,0.75,0.98]))
                self.spec.append((n,'cont',q if len(q)>=2 else np.array([x.min(),x.max()+1e-6])))
        B,G=self._basis(Xd); self.mu=B.mean(0); B=B-self.mu; self.G=G
        w=w/w.mean(); n=len(y)
        Lc=0.25*np.linalg.norm((B*np.sqrt(w)[:,None]).T@(B*np.sqrt(w)[:,None]),2)/n+1e-9; step=1/Lc
        beta=np.zeros(B.shape[1]); b0=np.log(np.average(y,weights=w)/(1-np.average(y,weights=w))); z=beta.copy(); zb=b0; t=1
        gsz={g:np.sqrt((G==g).sum()) for g in np.unique(G)}
        for it in range(self.iters):
            eta=zb+B@z; p=1/(1+np.exp(-eta)); r=w*(p-y)/n
            gz=B.T@r; gb=r.sum()
            nb=z-step*gz; nbb=zb-step*gb
            for g,sz in gsz.items():
                m=G==g; nm=np.linalg.norm(nb[m]); thr=step*self.lam*sz
                nb[m]=0 if nm<=thr else nb[m]*(1-thr/nm)
            tn=(1+np.sqrt(1+4*t*t))/2; z=nb+(t-1)/tn*(nb-beta); zb=nbb+(t-1)/tn*(nbb-b0); beta,b0,t=nb,nbb,tn
        self.beta=beta; self.b0=b0
        self.selected=[self.fac[g] for g in np.unique(G) if np.linalg.norm(beta[G==g])>1e-8]
        return self
    def predict(self,Xd):
        B,_=self._basis(Xd); return 1/(1+np.exp(-(self.b0+(B-self.mu)@self.beta)))
# ---------------- metrics ----------------
def metrics(y,s,w,thr):
    w=w/w[y==1].sum()*0.5*np.where(y==1,1,1); w=np.where(y==1,w,w/w[y==0].sum()*0.5*w[y==1].sum()/0.5) if False else w
    wp=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum())   # balanced weights: each class sums to 1
    out=dict(auc=roc_auc_score(y,s,sample_weight=wp),pr_auc=average_precision_score(y,s,sample_weight=wp))
    pred=s>=thr; tp=(wp*(pred&(y==1))).sum(); fn=(wp*(~pred&(y==1))).sum(); fp=(wp*(pred&(y==0))).sum(); tn=(wp*(~pred&(y==0))).sum()
    rec=tp/(tp+fn); spe=tn/(tn+fp); pre=tp/(tp+fp) if tp+fp>0 else 0
    out.update(precision=pre,recall=rec,specificity=spe,f1=2*pre*rec/(pre+rec) if pre+rec>0 else 0,bal_acc=(rec+spe)/2,tss=rec+spe-1,
               mcc=(tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) if min(tp+fp,tp+fn,tn+fp,tn+fn)>0 else 0,
               brier=float((wp*(np.clip(s,0,1)-y)**2).sum()/wp.sum()))
    return out
def best_thr(y,s,w):
    wp=np.where(y==1,w/w[y==1].sum(),w/w[y==0].sum()); qs=np.unique(np.quantile(s,np.linspace(0.02,0.98,97))); best=(-9,0.5)
    for q in qs:
        pr=s>=q; tss=(wp*(pr&(y==1))).sum()+(wp*(~pr&(y==0))).sum()-1
        if tss>best[0]: best=(tss,q)
    return best[1]
def rf(seed,trees=300): return RandomForestClassifier(n_estimators=trees,min_samples_leaf=5,max_features='sqrt',n_jobs=-1,random_state=seed)
def gbm(seed): return HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=seed)
