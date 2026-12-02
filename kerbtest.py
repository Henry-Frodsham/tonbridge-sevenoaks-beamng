import build3 as b, numpy as np, math, tifffile, logging
logging.getLogger("tifffile").setLevel(logging.ERROR)
from region import E0, N0
cache={}
def r1(prod,x,y):
    E,N=x+E0,y+N0; e,n=int(E//2000*2000),int(N//2000*2000)
    k=(prod,e,n)
    if k not in cache:
        a=tifffile.imread(f"cache3/lidar/{prod}/{e}_{n}.tif").astype(np.float32); a[a<-1e4]=np.nan; cache[k]=a
    a=cache[k]; fx=E-e-0.5; fy=(n+2000-N)-0.5; i,j=int(fx),int(fy); tx,ty=fx-i,fy-j
    if not (0<=i<1999 and 0<=j<1999): return np.nan
    return (a[j,i]*(1-tx)+a[j,i+1]*tx)*(1-ty)+(a[j+1,i]*(1-tx)+a[j+1,i+1]*tx)*ty
def profile(pts, prod, half=9.0):
    rs=b.resample(pts,3.0); offs=np.arange(-half,half+0.01,0.25); P=[]
    for k in range(1,len(rs)-1):
        (x,y)=rs[k]; dx,dy=rs[k+1][0]-rs[k-1][0],rs[k+1][1]-rs[k-1][1]; L=math.hypot(dx,dy)
        if L<1e-6: continue
        nx,ny=-dy/L,dx/L
        z=np.array([r1(prod,x+nx*o,y+ny*o) for o in offs])
        if np.isnan(z).any(): continue
        P.append(z-z[len(z)//2])
    if not P: return None,None
    return offs, np.median(np.array(P),axis=0)
if __name__=="__main__":
    import sys
    names=sys.argv[1:] or ["High Street","Shipbourne Road","Pembury Road","London Road","Quarry Hill Road","Vale Road"]
    for nm in names:
        ws=[w for w in b.load("highways") if w["type"]=="way" and w["tags"].get("name")==nm and w["tags"].get("highway") in b.ROAD]
        pts=[]
        for w in ws:
            g=[(q["x"],q["y"]) for q in w["geometry"] if q]
            if g and -1500<g[0][0]<2500 and 2000<g[0][1]<5500 and b.polyline_len(g)>60: pts=g; wid=w["tags"].get("width"); hw=w["tags"]["highway"]; break
        if not pts: continue
        for prod in ("dtm","lz"):
            o,m=profile(pts,prod)
            if m is None: continue
            print(nm,hw,prod, " ".join(f"{v:+.2f}" for v in m[::2]))
