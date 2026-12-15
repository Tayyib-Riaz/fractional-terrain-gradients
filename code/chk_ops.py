import sys; sys.path.insert(0,'code')
import numpy as np
from scipy.ndimage import distance_transform_edt
d=__import__('mzdata').load(); names=list(d['names']); S=d['stack']; mask=d['mask']; dx=12.5
z=S[names.index('elevation')].astype(float); idx=distance_transform_edt(~mask,return_distances=False,return_indices=True); zf=z[tuple(idx)]
def gl(zf,a,L):
    w=np.ones(L+1)
    for k in range(1,L+1): w[k]=w[k-1]*(k-1-a)/k
    out2=np.zeros_like(zf)
    for ax in (0,1):
        l=np.zeros_like(zf); r=np.zeros_like(zf)
        for k,wk in enumerate(w): l+=wk*np.roll(zf,k,axis=ax); r+=wk*np.roll(zf,-k,axis=ax)
        out2+=(0.5*(np.abs(l)+np.abs(r))/dx**a)**2
    return np.sqrt(out2),w.sum()
m=mask
for L in (10,40,160):
    g0,s=gl(zf,0.75,L); g1,_=gl(zf+1000,0.75,L); gflat,_=gl(np.full_like(zf,1500.),0.75,L)
    print(f'GL a=0.75 K={L}: sum(w)={s:.4f}  response to flat 1500 m surface={gflat[m].mean():.2f}  median G={np.median(g0[m]):.2f}  corr(G, G with +1000 m offset)={np.corrcoef(g0[m],g1[m])[0,1]:.3f}  corr(G,elevation)={np.corrcoef(g0[m],z[m])[0,1]:.3f}')
P=128; zp=np.pad(zf,P,mode='reflect'); Hp,Wp=zp.shape
ky=np.fft.fftfreq(Hp,d=dx)*2*np.pi; kx=np.fft.fftfreq(Wp,d=dx)*2*np.pi; KX,KY=np.meshgrid(kx,ky); F=np.fft.fft2(zp); K=np.hypot(KX,KY); K[0,0]=1
def G(sym): return np.hypot(np.real(np.fft.ifft2(sym[0]*F)),np.real(np.fft.ifft2(sym[1]*F)))[P:-P,P:-P][m]
sl=np.tan(np.radians(S[names.index('slope')][m]))
for a in (0.75,0.8,1.0):
    left=G(((1j*KX)**a,(1j*KY)**a)); right=G(((-1j*KX)**a,(-1j*KY)**a)); riesz=G((1j*KX*K**(a-1),1j*KY*K**(a-1)))
    print(f'a={a}: corr(left,right)={np.corrcoef(left,right)[0,1]:.3f} corr(left,isotropic Riesz grad)={np.corrcoef(left,riesz)[0,1]:.3f} corr(riesz,tan slope)={np.corrcoef(riesz,sl)[0,1]:.3f} corr(left,elev)={np.corrcoef(left,z[m])[0,1]:.3f}')
# rotation test on synthetic cone + sinusoid
n=512; y,x=np.mgrid[:n,:n]*dx; c=n*dx/2; r=np.hypot(x-c,y-c); cone=np.maximum(0,2000-0.5*r)
Fc=np.fft.fft2(cone); kx=np.fft.fftfreq(n,d=dx)*2*np.pi; KX,KY=np.meshgrid(kx,kx); K=np.hypot(KX,KY); K[0,0]=1
th=np.degrees(np.arctan2(y-c,x-c)); ring=(r>800)&(r<1200)
for nm,sx,sy in (('one-sided Weyl',(1j*KX)**0.8,(1j*KY)**0.8),('isotropic Riesz grad',1j*KX*K**-0.2,1j*KY*K**-0.2)):
    g=np.hypot(np.real(np.fft.ifft2(sx*Fc)),np.real(np.fft.ifft2(sy*Fc)))[ring]; t=th[ring]
    q=[g[(t>=a)&(t<a+45)].mean() for a in range(-180,180,45)]
    print(nm,'cone a=0.8, mean G by azimuth octant:',np.round(q,2),'max/min=%.2f'%(max(q)/min(q)))
