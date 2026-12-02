"""Public road corridor width from HM Land Registry INSPIRE parcels (cache3/parcels.json).

The highway is the land between the private parcels on either side. For each OSM road way, cross-section rays
every 5 m find the first private parcel on each side (up to 16 m). Where both sides hit on most sections, the
median gap is the boundary-to-boundary corridor and its midpoint the corridor centre.
Output cache3/corridor_widths.json {way_id: [corridor_width, centre_shift (+ = left of way direction), hit_fraction]}
build3.py turns that into a carriageway width (corridor minus two footways) where LIDAR failed or is implausible.
"""
import json, math, os, sys
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, LineString
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build3 as b

RAY = 16.0


def main(only=None):
    rings = json.load(open(os.path.join(HERE, "cache3", "parcels.json")))
    polys = []
    for r in rings:
        if len(r) >= 4:
            p = Polygon(r)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 4:
                polys.append(p)
    tree = STRtree(polys)
    print("parcels", len(polys), flush=True)
    out = {}
    n = 0
    for w in b.load("highways"):
        t = w.get("tags", {})
        hw = t.get("highway")
        if w["type"] != "way" or hw not in b.ROAD or hw in ("track", "pedestrian", "service", "motorway", "trunk"):
            continue
        if only and w["id"] not in only:
            continue
        g = [(q["x"], q["y"]) for q in w.get("geometry") or [] if q]
        if len(g) < 2 or b.polyline_len(g) < 20:
            continue
        rs = b.resample(g, 5.0)
        dl, dr, tot = [], [], 0
        for k in range(1, len(rs) - 1):
            (x, y) = rs[k]
            dx, dy = rs[k + 1][0] - rs[k - 1][0], rs[k + 1][1] - rs[k - 1][1]
            L = math.hypot(dx, dy)
            if L < 1e-6:
                continue
            nx, ny = -dy / L, dx / L
            tot += 1
            hits = []
            for s in (1, -1):
                ray = LineString([(x + nx * s * 0.5, y + ny * s * 0.5), (x + nx * s * RAY, y + ny * s * RAY)])
                best = None
                for i in tree.query(ray):
                    inter = polys[i].intersection(ray)
                    if inter.is_empty:
                        continue
                    for c in (getattr(inter, "geoms", [inter])):
                        for px, py in c.coords:
                            d = math.hypot(px - x, py - y)
                            if best is None or d < best:
                                best = d
                hits.append(best)
            if hits[0] is not None and hits[1] is not None and hits[0] > 1.0 and hits[1] > 1.0:
                dl.append(hits[0]); dr.append(hits[1])
        if tot < 3 or len(dl) < 0.5 * tot:
            continue
        cw = float(np.median(np.array(dl) + np.array(dr)))
        sh = float(np.median((np.array(dl) - np.array(dr)) / 2))
        out[w["id"]] = [round(cw, 2), round(sh, 2), round(len(dl) / tot, 2)]
        n += 1
        if n % 1000 == 0:
            print(n, flush=True)
    return out


if __name__ == "__main__":
    only = {int(v) for v in os.environ.get("CW_WAYS", "").split(",") if v}
    out = main(only or None)
    if not only:
        json.dump(out, open(os.path.join(HERE, "cache3", "corridor_widths.json"), "w"))
    else:
        for k, v in out.items(): print(k, v)
    print("ways", len(out))
