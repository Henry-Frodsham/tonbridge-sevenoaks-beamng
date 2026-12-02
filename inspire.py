"""HM Land Registry INSPIRE Index Polygons (freehold title extents, OGL) -> cache3/parcels.json in level coordinates.
Download: https://use-land-property-data.service.gov.uk/datasets/inspire (per council zip, cookie redirect)."""
import glob, json, os, re
from region import E0, N0
LIM = 8150.0
HERE = os.path.dirname(os.path.abspath(__file__))
out = []
seen = set()
for f in glob.glob(os.path.join(HERE, "cache3", "inspire", "*", "*.gml")):
    s = open(f, encoding="utf-8").read()
    for m in re.finditer(r"<gml:exterior><gml:LinearRing><gml:posList>([^<]+)</gml:posList>", s):
        v = list(map(float, m.group(1).split()))
        ring = [(round(v[i] - E0, 2), round(v[i + 1] - N0, 2)) for i in range(0, len(v) - 1, 2)]
        xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
        if max(xs) < -LIM or min(xs) > LIM or max(ys) < -LIM or min(ys) > LIM:
            continue
        key = (round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1), len(ring))
        if key in seen:
            continue
        seen.add(key)
        out.append(ring)
    print(os.path.basename(os.path.dirname(f)), len(out), flush=True)
json.dump(out, open(os.path.join(HERE, "cache3", "parcels.json"), "w"))
print("parcels in level:", len(out))
