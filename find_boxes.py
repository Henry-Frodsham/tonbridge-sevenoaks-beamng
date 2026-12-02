"""Find yellow box junctions from Mapillary street photos.

Candidates: every signalled junction (signals.json of the last build) and every junction of busier roads in the
town centres. For each, up to 3 recent photos taken 5-20 m away looking into the junction are downloaded and scored by
the fraction of saturated-yellow pixels in the road area of the frame (a box is a dense lattice of yellow lines; kerb
double yellows score far lower). High scorers are written to cache3/box_candidates.json with their photos, for review.
Imagery (c) Mapillary contributors, CC BY-SA.
"""
import json, math, os, sys, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from pyproj import Transformer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build3 as b
TOK = open(os.path.join(HERE, "mapillary_token.txt")).read().strip()
OUT = os.path.join(HERE, "cache3", "box_photos")
os.makedirs(OUT, exist_ok=True)
from region import E0, N0, LEVEL
to_ll = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)

# ---- candidate junctions: nodes where >= 3 roads meet with at least one of rank >= 5, in built-up areas
hw = [w for w in b.load("highways") if w["type"] == "way" and w.get("tags", {}).get("highway") in b.ROAD
      and b.ROAD[w["tags"]["highway"]][3] and w["tags"]["highway"] not in ("service", "track")]
cnt, rank, pos = {}, {}, {}
for w in hw:
    r = b.ROAD[w["tags"]["highway"]][4]
    ids = w.get("nodes") or []
    for k, n in enumerate(ids):
        g = w["geometry"][k] if k < len(w["geometry"]) else None
        if g is None:
            continue
        m = 2 if 0 < k < len(ids) - 1 else 1
        cnt[n] = cnt.get(n, 0) + m
        rank[n] = max(rank.get(n, 0), r)
        pos[n] = (g["x"], g["y"])
bld = [(sum(x for x, _ in r) / len(r), sum(y for _, y in r) / len(r)) for el in b.load("buildings") for r in b.outer_rings(el) if len(r) > 2]
grid = {}
for x, y in bld:
    grid[(int(x // 100), int(y // 100))] = grid.get((int(x // 100), int(y // 100)), 0) + 1
cands = {}
for n, c in cnt.items():
    if c >= 3 and rank.get(n, 0) >= 5:
        x, y = pos[n]
        dens = sum(grid.get((int(x // 100) + i, int(y // 100) + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1))
        if dens >= 40 and b.inb(x, y):
            cands[n] = (x, y)
sig = os.path.join(HERE, "build", "levels", LEVEL, "signals.json")
if os.path.exists(sig):
    S = json.load(open(sig))
    grp = {}
    for i in S["instances"]:
        grp.setdefault(i["group"], []).append(i["pos"][:2])
    for g, v in grp.items():
        x, y = sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v)
        n = min(cands, key=lambda k: math.hypot(cands[k][0] - x, cands[k][1] - y)) if cands else None
        if n is None or math.hypot(cands[n][0] - x, cands[n][1] - y) > 25:
            cands["sig_" + g] = (x, y)
# merge candidates closer than 20 m
keys = list(cands)
merged = {}
for k in keys:
    x, y = cands[k]
    if any(math.hypot(x - a, y - b_) < 20 for a, b_ in merged.values()):
        continue
    merged[k] = (x, y)
print(len(merged), "candidate junctions", flush=True)


def score(fn):
    im = np.asarray(Image.open(fn).convert("HSV").resize((256, 192))).astype(np.float32)
    h, s, v = im[..., 0] * 360 / 255, im[..., 1] / 255, im[..., 2] / 255
    road = np.zeros(h.shape, bool)
    road[96:170, 20:236] = True                        # road area in front of the car, above bonnet / overlay
    yel = (h > 38) & (h < 62) & (s > 0.42) & (v > 0.45)
    return float((yel & road).sum() / road.sum())


def job(item):
    key, (x, y) = item
    lon, lat = to_ll.transform(x + E0, y + N0)
    d = 0.00035
    q = {"access_token": TOK, "fields": "id,thumb_1024_url,computed_compass_angle,captured_at,computed_geometry,is_pano",
         "bbox": f"{lon - d},{lat - d * 0.63},{lon + d},{lat + d * 0.63}", "limit": "200"}
    try:
        r = json.load(urllib.request.urlopen("https://graph.mapillary.com/images?" + urllib.parse.urlencode(q), timeout=60))["data"]
    except Exception as ex:
        return key, x, y, []
    cand = []
    for im in r:
        g = im.get("computed_geometry")
        if not g or im.get("is_pano") or im.get("computed_compass_angle") is None:
            continue
        ex, ny = to_bng.transform(*g["coordinates"])
        ex -= E0
        ny -= N0
        dist = math.hypot(ex - x, ny - y)
        a = math.radians(im["computed_compass_angle"])
        tow = ((x - ex) * math.sin(a) + (y - ny) * math.cos(a)) / max(dist, 1)
        if 5 < dist < 20 and tow > 0.75:
            cand.append((im["captured_at"], im["id"], im["thumb_1024_url"], im["computed_compass_angle"]))
    cand.sort(reverse=True)
    picked = []
    for c in cand:
        if all(abs((c[3] - p[3] + 180) % 360 - 180) > 60 for p in picked):
            picked.append(c)
        if len(picked) == 3:
            break
    res = []
    for c in picked:
        fn = os.path.join(OUT, f"{key}_{c[1]}.jpg")
        try:
            if not os.path.exists(fn):
                urllib.request.urlretrieve(c[2], fn)
            res.append((fn, score(fn), c[0]))
        except Exception:
            pass
    return key, x, y, res


with ThreadPoolExecutor(6) as ex:
    results = list(ex.map(job, merged.items()))
rows = []
for key, x, y, res in results:
    if res:
        rows.append({"key": str(key), "x": x, "y": y, "best": max(s for _, s, _ in res),
                     "photos": [(os.path.basename(f), round(s, 4)) for f, s, _ in res]})
rows.sort(key=lambda r: -r["best"])
json.dump(rows, open(os.path.join(HERE, "cache3", "box_candidates.json"), "w"), indent=1)
print(len(rows), "junctions with photos; top scores:", [(r["key"], round(r["best"], 3)) for r in rows[:25]])
