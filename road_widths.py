"""Measure real carriageway widths (and centreline offsets) from the 1 m LIDAR DTM.

For every OSM road way, cross-sections every 3 m are sampled from the 1 m bare-earth model and median-stacked
(cars, noise and drives cancel out). On a cambered UK street the lowest point either side of the crown is the
channel at the kerb face, so the two channel minima give the kerb-to-kerb width, and their midpoint gives how far
the OSM centreline is off the true centre. Output: cache3/road_widths.json {way_id: [width, shift]} for roads where
both channels were found convincingly (shift: + = true centre lies to the left of the way direction).
"""
import glob, json, math, os, sys
import numpy as np
import tifffile, logging
from scipy import ndimage
logging.getLogger("tifffile").setLevel(logging.ERROR)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from region import E0, N0

# 1 m DTM mosaic (south-up, origin SW corner of the level square)
HALF = 8192
M = np.full((2 * HALF, 2 * HALF), np.nan, dtype=np.float32)
EB, NB = int(E0 - HALF), int(N0 - HALF)
PROD = os.environ.get("RW_PROD", "dtm")
PCT = float(os.environ.get("RW_PCT", "50"))
for f in glob.glob(os.path.join(HERE, "cache3", "lidar", PROD, "*.tif")):
    e, n = map(int, os.path.basename(f)[:-4].split("_"))
    a = tifffile.imread(f).astype(np.float32)
    a[a < -1e4] = np.nan
    a = a[::-1]
    h, w = a.shape
    r0, c0 = n - NB, e - EB
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + h, 2 * HALF), min(c0 + w, 2 * HALF)
    if rr1 > rr0 and cc1 > cc0:
        M[rr0:rr1, cc0:cc1] = a[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
print("mosaic loaded", flush=True)


def sample(xs, ys):
    """Level coords -> bilinear heights (cell centres at integer + 0.5)."""
    cols = xs + HALF - 0.5
    rows = ys + HALF - 0.5
    return ndimage.map_coordinates(M, [rows, cols], order=1, mode="nearest", cval=np.nan)


import build3 as b                          # for load() / ROAD defaults (no build is run)

DEF = {k: v[0] for k, v in b.ROAD.items()}
out = {}
stats = {"ways": 0, "measured": 0}
for w in b.load("highways"):
    t = w.get("tags", {})
    hw = t.get("highway")
    if w["type"] != "way" or hw not in DEF or hw in ("track", "pedestrian", "service") or t.get("bridge") not in (None, "no") \
            or t.get("tunnel") not in (None, "no"):
        continue
    g = [(q["x"], q["y"]) for q in w.get("geometry") or [] if q]
    if len(g) < 2 or b.polyline_len(g) < 20:
        continue
    stats["ways"] += 1
    wd = DEF[hw]
    rs = b.resample(g, 3.0)
    offs = np.arange(-(wd / 2 + 4), wd / 2 + 4 + 0.01, 0.25)
    prof = []
    for k in range(1, len(rs) - 1):
        (x, y) = rs[k]
        dx, dy = rs[k + 1][0] - rs[k - 1][0], rs[k + 1][1] - rs[k - 1][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        nx, ny = -dy / L, dx / L
        z = sample(np.array([x + nx * o for o in offs]), np.array([y + ny * o for o in offs]))
        if np.isnan(z).any():
            continue
        # remove the along-slope tilt across the section (roads on hillsides)
        prof.append(z - z[len(z) // 2])
    if len(prof) < 5:
        continue
    P = np.percentile(np.array(prof), PCT, axis=0)
    P = np.convolve(np.pad(P, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    c = len(offs) // 2
    res = []
    for side in (1, -1):
        idx = [i for i in range(len(offs)) if 1.2 <= side * offs[i] <= wd / 2 + 3.5]
        if not idx:
            break
        i_min = min(idx, key=lambda i: P[i])
        o_min = offs[i_min]
        # channel: lower than the crown and the ground rises again beyond it (kerb + footway)
        beyond = [i for i in range(len(offs)) if side * offs[i] > side * o_min and side * offs[i] <= side * o_min + 2.0]
        rise = max((P[i] for i in beyond), default=P[i_min]) - P[i_min]
        drop = P[c] - P[i_min]
        if rise < 0.02 or drop < 0.008:
            break
        res.append(o_min)
    if len(res) != 2:
        continue
    width = res[0] - res[1]
    shift = (res[0] + res[1]) / 2
    if not (0.65 * wd <= width <= 1.6 * wd) or abs(shift) > 2.5:
        continue
    out[w["id"]] = [round(float(width), 2), round(float(shift), 2)]
    stats["measured"] += 1
json.dump(out, open(os.path.join(HERE, "cache3", os.environ.get("RW_OUT", "road_widths.json")), "w"))
ws = np.array([v[0] for v in out.values()])
print(stats, "width p10/50/90:", np.percentile(ws, [10, 50, 90]).round(2) if len(ws) else None)
