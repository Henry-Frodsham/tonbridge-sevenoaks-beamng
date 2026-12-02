import osmium, glob, collections
from fetch3 import osm_bbox
S,W,N,E=osm_bbox()
C=collections.Counter(); ex={}
class H(osmium.SimpleHandler):
    def _chk(self, kind, o, lat, lon):
        t=dict(o.tags)
        hit=[k for k in t if k.startswith("area:highway") or "yellow" in t[k] or "box_junction" in k or k=="road_marking" or t.get("barrier")=="kerb" or k=="kerb"]
        if any("yellow_box" in v or v=="box" for v in t.values()): hit.append("yellowbox:"+str([kv for kv in t.items() if "box" in kv[1]]))
        for h in hit:
            C[(kind,h if not h.startswith("yellowbox") else "yellowbox")]+=1
            ex.setdefault((kind,h[:40]), (o.id, t))
    def node(self,n):
        if n.tags and S<=n.location.lat<=N and W<=n.location.lon<=E: self._chk("n",n,0,0)
    def way(self,w):
        if not w.tags: return
        try:
            lat,lon=w.nodes[0].lat,w.nodes[0].lon
        except Exception: return
        if S<=lat<=N and W<=lon<=E: self._chk("w",w,lat,lon)
for f in glob.glob("cache3/pbf/*.osm.pbf"):
    H().apply_file(f, locations=True, idx="flex_mem")
print(C.most_common(30))
for k,v in list(ex.items())[:12]: print(k, v)
