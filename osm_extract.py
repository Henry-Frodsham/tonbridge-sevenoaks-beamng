"""Cut the level's OSM layers out of Geofabrik extracts (cache3/pbf/*.osm.pbf) into Overpass-style JSON.

Replaces the Overpass fetch in fetch3.py (the public Overpass servers time out on an area this size).
Output: cache3/<layer>.json with {"elements": [...]} -- ways carry 'nodes' + 'geometry', relations carry
members with geometry, nodes carry lat/lon.  Map data (c) OpenStreetMap contributors, ODbL.
"""
import glob, json, os, sys, time
import osmium
from fetch3 import osm_bbox, CACHE

S, W, N, E = osm_bbox()

HW = None  # any highway
LANDUSE_NAT = {"wood", "water", "scrub", "heath", "grassland", "wetland"}
LEISURE = {"park", "pitch", "golf_course", "common", "recreation_ground", "garden", "playground", "sports_centre"}
AMEN = {"parking", "school", "hospital", "grave_yard"}
BARRIER = {"hedge", "wall", "retaining_wall", "fence", "city_wall", "guard_rail", "kerb"}


def way_layers(t):
    L = []
    if "highway" in t:
        L.append("highways")
    if "building" in t:
        L.append("buildings")
    if "landuse" in t or t.get("natural") in LANDUSE_NAT or t.get("leisure") in LEISURE or t.get("amenity") in AMEN:
        L.append("landuse")
    if t.get("natural") == "water" or t.get("landuse") in ("reservoir", "basin") or \
            t.get("waterway") in ("river", "stream", "canal", "weir", "dam", "lock_gate", "riverbank"):
        L.append("water")
    if t.get("railway") in ("rail", "preserved", "light_rail", "platform") or \
            (t.get("public_transport") == "platform" and "railway" in t):
        L.append("railways")
    if t.get("barrier") in BARRIER or t.get("natural") in ("tree_row", "cliff") or t.get("man_made") in ("embankment", "bridge"):
        L.append("barriers")
    return L


def rel_layers(t):
    if t.get("type") != "multipolygon":
        return []
    L = []
    if "building" in t:
        L.append("buildings")
    if "landuse" in t or t.get("natural") in ("wood", "water", "scrub") or \
            t.get("leisure") in ("park", "golf_course", "common") or t.get("amenity") == "parking":
        L.append("landuse")
    if t.get("natural") == "water" or t.get("landuse") in ("reservoir", "basin") or t.get("waterway") == "riverbank":
        L.append("water")
    return L


def node_wanted(t):
    return (t.get("natural") == "tree" or "traffic_calming" in t or "traffic_sign" in t or
            t.get("highway") in ("turning_circle", "speed_camera") or
            t.get("highway") in ("crossing", "traffic_signals", "street_lamp", "mini_roundabout", "give_way", "stop", "bus_stop") or
            t.get("railway") in ("level_crossing", "crossing", "signal") or
            t.get("amenity") in ("post_box", "telephone", "bench", "fuel") or
            t.get("barrier") in ("gate", "bollard", "lift_gate", "kissing_gate", "stile", "cycle_barrier", "block",
                                 "swing_gate", "entrance", "turnstile", "motorcycle_barrier"))


def inside(lat, lon):
    return S <= lat <= N and W <= lon <= E


class RelPass(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rels = {}
        self.need = set()

    def relation(self, r):
        t = dict(r.tags)
        L = rel_layers(t)
        if L:
            mem = [(m.type, m.ref, m.role) for m in r.members]
            self.rels[r.id] = (t, mem, L)
            for ty, ref, _ in mem:
                if ty == "w":
                    self.need.add(ref)


class MainPass(osmium.SimpleHandler):
    def __init__(self, need, out, seen):
        super().__init__()
        self.need, self.out, self.seen = need, out, seen
        self.wgeom = {}

    def node(self, n):
        if not n.tags or not inside(n.location.lat, n.location.lon):
            return
        t = dict(n.tags)
        if node_wanted(t) and ("n", n.id) not in self.seen:
            self.seen.add(("n", n.id))
            self.out["points"].append({"type": "node", "id": n.id, "lat": n.location.lat, "lon": n.location.lon, "tags": t})

    def way(self, w):
        L = way_layers(w.tags) if w.tags else []
        if not L and w.id not in self.need:
            return
        geom, ids = [], []
        for nd in w.nodes:
            ids.append(nd.ref)
            if nd.location.valid():
                geom.append({"lat": nd.location.lat, "lon": nd.location.lon})
            else:
                geom.append(None)
        if w.id in self.need:
            self.wgeom[w.id] = geom
        if L and ("w", w.id) not in self.seen and any(g and inside(g["lat"], g["lon"]) for g in geom):
            self.seen.add(("w", w.id))
            el = {"type": "way", "id": w.id, "tags": dict(w.tags), "nodes": ids, "geometry": geom}
            for l in L:
                self.out[l].append(el)


def main():
    t0 = time.time()
    out = {k: [] for k in ("highways", "buildings", "landuse", "water", "railways", "points", "barriers")}
    seen = set()
    for f in sorted(glob.glob(os.path.join(CACHE, "pbf", "*.osm.pbf"))):
        print("reading", os.path.basename(f), flush=True)
        rp = RelPass()
        rp.apply_file(f)
        mp = MainPass(rp.need, out, seen)
        mp.apply_file(f, locations=True, idx="flex_mem")
        for rid, (t, mem, L) in rp.rels.items():
            if ("r", rid) in seen:
                continue
            members, hit = [], False
            for ty, ref, role in mem:
                if ty != "w" or ref not in mp.wgeom:
                    continue
                g = mp.wgeom[ref]
                hit = hit or any(p and inside(p["lat"], p["lon"]) for p in g)
                members.append({"type": "way", "ref": ref, "role": role, "geometry": g})
            if hit:
                seen.add(("r", rid))
                el = {"type": "relation", "id": rid, "tags": t, "members": members}
                for l in L:
                    out[l].append(el)
    for k, v in out.items():
        json.dump({"elements": v}, open(os.path.join(CACHE, k + ".json"), "w", encoding="utf-8"))
        print(f"  {k}: {len(v)}")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
