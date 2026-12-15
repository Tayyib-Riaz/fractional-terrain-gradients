import struct,numpy as np
def read_points(shp):
    b=open(shp,'rb').read(); st=struct.unpack('>i',b[24:28])[0]*2; typ=struct.unpack('<i',b[32:36])[0]
    pts=[]; o=100
    while o<len(b):
        n,l=struct.unpack('>2i',b[o:o+8]); o+=8; t=struct.unpack('<i',b[o:o+4])[0]
        if t in (1,11,21): pts.append(struct.unpack('<2d',b[o+4:o+20]))
        else: pts.append((np.nan,np.nan))
        o+=l*2
    return typ,np.array(pts)
def read_dbf(f):
    b=open(f,'rb').read(); n=struct.unpack('<I',b[4:8])[0]; hl,rl=struct.unpack('<HH',b[8:12])
    fl=[]; o=32
    while b[o]!=0x0D:
        name=b[o:o+11].split(b'\0')[0].decode(); t=chr(b[o+11]); ln=b[o+16]; dc=b[o+17]; fl.append((name,t,ln,dc)); o+=32
    rows={f[0]:[] for f in fl}
    for i in range(n):
        r=b[hl+i*rl+1:hl+(i+1)*rl]; p=0
        for name,t,ln,dc in fl:
            v=r[p:p+ln].decode('latin1').strip(); p+=ln
            if t in 'NF':
                try: v=float(v)
                except: v=np.nan
            rows[name].append(v)
    return fl,rows
def read_polys(shp):
    """Return list of parts per record: [[(N,2) ring arrays], ...] for polygon/polyline shapefiles (types 5,15,25,3,13,23) and points."""
    b=open(shp,'rb').read(); o=100; recs=[]
    while o<len(b):
        n,l=struct.unpack('>2i',b[o:o+8]); o+=8; t=struct.unpack('<i',b[o:o+4])[0]
        if t in (5,15,25,3,13,23):
            nparts,npts=struct.unpack('<2i',b[o+36:o+44]); parts=list(struct.unpack(f'<{nparts}i',b[o+44:o+44+4*nparts]))
            p0=o+44+4*nparts; xy=np.frombuffer(b[p0:p0+16*npts],dtype='<f8').reshape(npts,2)
            rings=[xy[parts[i]:(parts[i+1] if i+1<nparts else npts)] for i in range(nparts)]; recs.append(rings)
        elif t in (1,11,21): recs.append([np.array([struct.unpack('<2d',b[o+4:o+20])])])
        else: recs.append([])
        o+=l*2
    return recs
