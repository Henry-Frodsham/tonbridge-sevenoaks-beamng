"""python nearest_way.py X Y [R] -> OSM highways within R m of a level point (name, tags)."""
import sys, json, math
from region import E0, N0
from pyproj import Transformer
tf = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
x, y = float(sys.argv[1]), float(sys.argv[2]); R = float(sys.argv[3]) if len(sys.argv) > 3 else 25
out = []
for w in json.load(open('cache3/highways.json'))['elements']:
    g = w.get('geometry') or []
    P = [tf.transform(q['lon'], q['lat']) for q in g]
    P = [(a - E0, b - N0) for a, b in P]
    best = 1e9
    for (ax, ay), (bx, by) in zip(P, P[1:]):
        dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy or 1
        t = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / L2))
        best = min(best, math.hypot(ax + t * dx - x, ay + t * dy - y))
    if best < R: out.append((round(best, 1), w['id'], w['tags']))
for o in sorted(out, key=lambda o: o[0]): print(o)
