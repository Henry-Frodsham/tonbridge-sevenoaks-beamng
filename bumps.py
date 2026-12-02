"""Road roughness meter for a built level: walks every drivable decal at 1 m on the final terrain."""
import json, glob, math, sys, numpy as np
from region import LEVEL
L = sys.argv[1] if len(sys.argv) > 1 else 'build/levels/' + LEVEL
box = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
raw = open(L + '/theTerrain.ter', 'rb').read(); n = 8192
Q = np.frombuffer(raw, dtype='<u2', count=n * n, offset=5).reshape(n, n)
t = [json.loads(l) for l in open(L + '/main/MissionGroup/level_objects/terrain/items.level.json')][0]
H = Q.astype(np.float32) / 65535 * t['maxHeight'] + t['position'][2]
def h(x, y):
    fx, fy = (x + 8192) / 2, (y + 8192) / 2; i, j = int(fx), int(fy); tx, ty = fx - i, fy - j
    return (H[j, i] * (1 - tx) + H[j, i + 1] * tx) * (1 - ty) + (H[j + 1, i] * (1 - tx) + H[j + 1, i + 1] * tx) * ty
roads = [json.loads(l) for f in glob.glob(L + '/main/MissionGroup/roads/roads_*/items.level.json') for l in open(f)]
tot = 0; d2s = []; worst = []
for r in roads:
    if r.get('drivability', 0) <= 0: continue
    nd = r['nodes']
    if box and not any(box[0] <= q[0] <= box[2] and box[1] <= q[1] <= box[3] for q in nd): continue
    if max(q[2] - h(q[0], q[1]) for q in nd) > 1.0: continue          # bridge decks
    pts = []
    for a, b in zip(nd, nd[1:]):
        L_ = math.hypot(b[0] - a[0], b[1] - a[1]); m = max(1, int(L_))
        for k in range(m): pts.append((a[0] + (b[0] - a[0]) * k / m, a[1] + (b[1] - a[1]) * k / m))
    if len(pts) < 7: continue
    z = np.array([h(x, y) for x, y in pts])
    d2 = z[:-6] - 2 * z[3:-3] + z[6:]          # curvature over 3 m
    tot += len(pts); d2s.append(np.abs(d2))
    k = int(np.argmax(np.abs(d2)))
    worst.append((abs(d2[k]), round(pts[k + 3][0]), round(pts[k + 3][1]), r['__parent']))
a = np.concatenate(d2s)
print(f"{tot/1000:.0f} km  rms curvature {np.sqrt((a**2).mean())*100:.2f} cm/3m^2   kinks >5cm: {(a>0.05).sum()}  >10cm: {(a>0.10).sum()}  >20cm: {(a>0.2).sum()}")
worst.sort(reverse=True)
print("worst:", [(round(w[0], 2),) + w[1:] for w in worst[:8]])
# where are the kinks? distance to the nearest road end node
ends = np.array([q[:2] for r in roads if r.get('drivability', 0) > 0 for q in (r['nodes'][0], r['nodes'][-1])])
from scipy.spatial import cKDTree
T = cKDTree(ends)
hist = np.zeros(6)
for r in roads:
    if r.get('drivability', 0) <= 0: continue
    nd = r['nodes']
    if box and not any(box[0] <= q[0] <= box[2] and box[1] <= q[1] <= box[3] for q in nd): continue
    if max(q[2] - h(q[0], q[1]) for q in nd) > 1.0: continue
    pts = []
    for a, b in zip(nd, nd[1:]):
        L_ = math.hypot(b[0] - a[0], b[1] - a[1]); m = max(1, int(L_))
        for k in range(m): pts.append((a[0] + (b[0] - a[0]) * k / m, a[1] + (b[1] - a[1]) * k / m))
    if len(pts) < 7: continue
    z = np.array([h(x, y) for x, y in pts]); d2 = np.abs(z[:-6] - 2 * z[3:-3] + z[6:])
    for k in np.nonzero(d2 > 0.05)[0]:
        d, _ = T.query(pts[k + 3]); hist[min(int(d // 5), 5)] += 1
print("kinks >5cm by distance to junction/end node (0-5,5-10,..,25+ m):", hist.astype(int))
