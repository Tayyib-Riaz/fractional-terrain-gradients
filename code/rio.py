import tifffile,numpy as np,warnings,logging
logging.getLogger('tifffile').setLevel(logging.ERROR)
def read(f):
    t=tifffile.TiffFile(f); p=t.pages[0]
    tfw=[float(x) for x in open(f[:-4]+'.tfw').read().split()]
    nod=None
    if 42113 in [k.code for k in p.tags.values()]:
        tg=[k for k in p.tags.values() if k.code==42113][0]
        try: nod=float(str(tg.value).strip('\x00'))
        except: nod=None
    H,W=p.shape[:2]
    if p.bitspersample==4:
        fh=t.filehandle; offs=p.dataoffsets; cnts=p.databytecounts
        def unpack(raw,h,w):
            rb=(w+1)//2; b=np.frombuffer(raw,np.uint8)[:h*rb].reshape(h,rb)
            o=np.empty((h,rb*2),np.uint8); o[:,0::2]=b>>4; o[:,1::2]=b&15; return o[:,:w]
        if p.is_tiled:
            TH,TW=p.tilelength,p.tilewidth; nx=(W+TW-1)//TW; ny=(H+TH-1)//TH
            a=np.zeros((ny*TH,nx*TW),np.uint8)
            for k,(o,c) in enumerate(zip(offs,cnts)):
                if c==0: continue
                fh.seek(o); i,j=divmod(k,nx); a[i*TH:(i+1)*TH,j*TW:(j+1)*TW]=unpack(fh.read(c),TH,TW)
            a=a[:H,:W]
        else:
            buf=b''.join((fh.seek(o),fh.read(c))[1] for o,c in zip(offs,cnts)); a=unpack(buf,H,W)
    else: a=p.asarray()
    a=a.astype(np.float64)
    if nod is not None and nod>-1e30: a[a==nod]=np.nan
    a[a<-1e30]=np.nan
    return a,tfw
def utm(lon,lat,zone=43):
    a=6378137.0; f=1/298.257223563; e2=f*(2-f); ep2=e2/(1-e2); k0=0.9996
    lon0=np.radians((zone-1)*6-180+3); phi=np.radians(lat); lam=np.radians(lon)
    N=a/np.sqrt(1-e2*np.sin(phi)**2); T=np.tan(phi)**2; C=ep2*np.cos(phi)**2; A=np.cos(phi)*(lam-lon0)
    e4=e2*e2; e6=e4*e2
    M=a*((1-e2/4-3*e4/64-5*e6/256)*phi-(3*e2/8+3*e4/32+45*e6/1024)*np.sin(2*phi)+(15*e4/256+45*e6/1024)*np.sin(4*phi)-(35*e6/3072)*np.sin(6*phi))
    x=k0*N*(A+(1-T+C)*A**3/6+(5-18*T+T*T+72*C-58*ep2)*A**5/120)+500000
    y=k0*(M+N*np.tan(phi)*(A*A/2+(5-T+9*C+4*C*C)*A**4/24+(61-58*T+T*T+600*C-330*ep2)*A**6/720))
    return x,y
