import osmium, glob, collections, sys
from fetch3 import osm_bbox
S,W,N,E=osm_bbox()
C=collections.Counter()
class H(osmium.SimpleHandler):
    def node(self,n):
        if not n.tags: return
        lat,lon=n.location.lat,n.location.lon
        if not (S<=lat<=N and W<=lon<=E): return
        t=dict(n.tags)
        for k in ("traffic_calming","traffic_sign","highway","crossing","junction","road_marking","barrier","railway"):
            if k in t: C[("node",k,t[k] if k!="traffic_sign" else t[k][:25])]+=1
    def way(self,w):
        t=dict(w.tags)
        if "highway" not in t: return
        for k in t:
            if k.startswith(("parking:","turn:lanes","lanes","maxspeed","traffic_calming","junction","overtaking","lit","sidewalk","cycleway","busway","width","placement","change:")):
                C[("way",k.split(":")[0] if k.startswith("parking") else k, "")]+=1
for f in sorted(glob.glob("cache3/pbf/*.osm.pbf")):
    H().apply_file(f)
for k,v in sorted(C.items(), key=lambda kv:-kv[1]):
    if v>=3: print(v,k)
