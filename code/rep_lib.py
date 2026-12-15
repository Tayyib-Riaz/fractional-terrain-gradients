# Generic replication helpers: local metric grid, terrain factors, D8 flow, rasterisation, fractional gradients
import numpy as np, heapq
from scipy.ndimage import map_coordinates, distance_transform_edt, binary_dilation
from matplotlib.path import Path
R=6371008.8
def lonlat_to_xy(lon,lat,lon0,lat0): return R*np.cos(np.radians(lat0))*np.radians(lon-lon0), R*np.radians(lat-lat0)
def resample_lonlat(dem,lon_ul,lat_ul,dlon,dlat,h):
    """dem in geographic grid (row 0 = north). Returns metric grid z (row 0 = north), x0,y0 (UL cell centre), lon0,lat0."""
    Hg,Wg=dem.shape; lat0=lat_ul-dlat*Hg/2; lon0=lon_ul+dlon*Wg/2
    xmin,_=lonlat_to_xy(lon_ul,lat0,lon0,lat0); xmax,_=lonlat_to_xy(lon_ul+dlon*Wg,lat0,lon0,lat0)
    _,ymax=lonlat_to_xy(lon0,lat_ul,lon0,lat0); _,ymin=lonlat_to_xy(lon0,lat_ul-dlat*Hg,lon0,lat0)
    xs=np.arange(xmin+h/2,xmax,h); ys=np.arange(ymax-h/2,ymin,-h); X,Y=np.meshgrid(xs,ys)
    lon=lon0+np.degrees(X/(R*np.cos(np.radians(lat0)))); lat=lat0+np.degrees(Y/R)
    col=(lon-lon_ul)/dlon-0.5; row=(lat_ul-lat)/dlat-0.5
    d=dem.astype(float); bad=~np.isfinite(d); d[bad]=np.nanmean(d)
    z=map_coordinates(d,[row,col],order=1,mode='nearest'); m=map_coordinates(bad.astype(float),[row,col],order=1,mode='nearest')<0.01
    z[~m]=np.nan; return z,xs,ys,lon0,lat0
def terrain(z,h,thr_area=12.5e4):
    valid=np.isfinite(z); zf=np.where(valid,z,np.nanmean(z)); H,W=z.shape
    p=np.pad(zf,1,mode='edge'); z1,z2,z3=p[:-2,:-2],p[:-2,1:-1],p[:-2,2:]; z4,z5,z6=p[1:-1,:-2],p[1:-1,1:-1],p[1:-1,2:]; z7,z8,z9=p[2:,:-2],p[2:,1:-1],p[2:,2:]
    G=(z6-z4)/(2*h); Hh=(z2-z8)/(2*h); D=((z4+z6)/2-z5)/h**2; E=((z2+z8)/2-z5)/h**2
    slope=np.degrees(np.arctan(np.hypot(G,Hh))); aspect=(np.degrees(np.arctan2(-G,Hh))+360)%360; aspect[slope<1]=-1
    curv=-2*(D+E)*100
    tri=np.sqrt(sum((zz-z5)**2 for zz in (z1,z2,z3,z4,z6,z7,z8,z9)))/ (8*h) 
    acc,dist_stream=d8(zf,valid,h,thr_area)
    a=acc*h; tb=np.tan(np.radians(np.maximum(slope,0.1)))
    twi=np.log(a/tb); spi=np.log(np.maximum(a*tb,1e-6)); sti=(a/22.13)**0.6*(np.sin(np.radians(slope))/0.0896)**1.3
    out=dict(slope=slope,aspect=aspect,curvature=curv,tri=tri,twi=twi,spi=spi,sti=sti,streams=dist_stream,elevation=zf)
    for k in out: out[k]=np.where(valid,out[k],np.nan).astype(np.float32)
    return out
def d8(zf,valid,h,thr_area):
    H,W=zf.shape; filled=np.where(valid,zf,np.inf); done=~valid.copy(); pq=[]
    edge=np.zeros((H,W),bool); edge[0,:]=edge[-1,:]=edge[:,0]=edge[:,-1]=True; edge|=valid&binary_dilation(~valid)
    for r,c in zip(*np.nonzero(edge&valid)): heapq.heappush(pq,(zf[r,c],r,c)); done[r,c]=True
    NB=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    while pq:
        e,r,c=heapq.heappop(pq)
        for dr,dc in NB:
            rr,cc=r+dr,c+dc
            if 0<=rr<H and 0<=cc<W and not done[rr,cc]:
                done[rr,cc]=True; filled[rr,cc]=max(zf[rr,cc],e+1e-4); heapq.heappush(pq,(filled[rr,cc],rr,cc))
    idx=np.arange(H*W).reshape(H,W); rec=np.full(H*W,-1); best=np.zeros(H*W); F=np.where(valid,filled,np.inf)
    for dr,dc in NB:
        dist=np.hypot(dr,dc)*h; sh=np.full((H,W),np.inf); sidx=np.full((H,W),-1)
        rs=slice(max(dr,0),H+min(dr,0)); rd=slice(max(-dr,0),H+min(-dr,0)); cs=slice(max(dc,0),W+min(dc,0)); cd=slice(max(-dc,0),W+min(-dc,0))
        sh[rd,cd]=F[rs,cs]; sidx[rd,cd]=idx[rs,cs]; g=((F-sh)/dist).ravel(); upd=(g>best)&np.isfinite(g); best[upd]=g[upd]; rec[upd]=sidx.ravel()[upd]
    order=np.argsort(-np.where(valid.ravel(),F.ravel(),-np.inf)); order=order[valid.ravel()[order]]
    acc=np.ones(H*W); rv=rec
    for i in order:
        j=rv[i]
        if j>=0: acc[j]+=acc[i]
    stream=(acc*h*h>=thr_area)&valid.ravel(); dstr=distance_transform_edt(~stream.reshape(H,W))*h
    return acc.reshape(H,W),dstr
def frac_grad(z,valid,h,alphas,P=128):
    idx=distance_transform_edt(~valid,return_distances=False,return_indices=True); zf=z[tuple(idx)]
    zp=np.pad(zf,P,mode='reflect'); Hp,Wp=zp.shape
    ky=np.fft.fftfreq(Hp,d=h)*2*np.pi; kx=np.fft.fftfreq(Wp,d=h)*2*np.pi; KX,KY=np.meshgrid(kx,ky); Fz=np.fft.fft2(zp); out={}
    for a in alphas:
        gx=np.real(np.fft.ifft2((1j*KX)**a*Fz)); gy=np.real(np.fft.ifft2((1j*KY)**a*Fz)); g=np.hypot(gx,gy)[P:-P,P:-P]; g[~valid]=np.nan; out[f'fgrad_{a}']=g.astype(np.float32)
    return out
def rasterize(recs,xs,ys,to_xy):
    """recs: list of rings (lon,lat). Returns list of flat cell-index arrays (at least the centroid cell)."""
    H,W=len(ys),len(xs); h=xs[1]-xs[0]; cells=[]
    for rings in recs:
        if not rings: cells.append(np.array([],int)); continue
        xy=[np.c_[to_xy(r[:,0],r[:,1])] for r in rings]; allp=np.vstack(xy)
        c0=int(np.floor((allp[:,0].min()-xs[0])/h)); c1=int(np.ceil((allp[:,0].max()-xs[0])/h)); r0=int(np.floor((ys[0]-allp[:,1].max())/h)); r1=int(np.ceil((ys[0]-allp[:,1].min())/h))
        c0,r0=max(c0,0),max(r0,0); c1,r1=min(c1,W-1),min(r1,H-1)
        if c1<c0 or r1<r0: cells.append(np.array([],int)); continue
        cc,rr=np.meshgrid(np.arange(c0,c1+1),np.arange(r0,r1+1)); pts=np.c_[xs[cc.ravel()],ys[rr.ravel()]]
        inside=np.zeros(len(pts),bool)
        for ring in xy:
            if len(ring)>=3: inside^=Path(ring).contains_points(pts)
        sel=(rr.ravel()*W+cc.ravel())[inside]
        if len(sel)==0:
            cx,cy=allp.mean(0); c=int(round((cx-xs[0])/h)); r=int(round((ys[0]-cy)/h))
            sel=np.array([r*W+c]) if (0<=r<H and 0<=c<W) else np.array([],int)
        cells.append(sel)
    return cells
