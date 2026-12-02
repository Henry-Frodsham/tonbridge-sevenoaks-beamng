"""QA: how many sign posts stand on a carriageway (any drivable decal) in the last build."""
import json, glob, math, sys
from collections import defaultdict
from region import LEVEL
L = 'build/levels/' + LEVEL
roads = [json.loads(l) for f in glob.glob(L + '/main/MissionGroup/roads/roads_*/items.level.json') for l in open(f)]
G = defaultdict(list)
for r in roads:
    if r.get('drivability', 0) <= 0: continue
    for a, b in zip(r['nodes'], r['nodes'][1:]):
        for i in range(int(min(a[0], b[0]) // 20) - 1, int(max(a[0], b[0]) // 20) + 2):
            for j in range(int(min(a[1], b[1]) // 20) - 1, int(max(a[1], b[1]) // 20) + 2):
                G[(i, j)].append((a, b))
S = json.load(open('signs_debug.json'))
on = 0
for x, y, *_ in S:
    for a, b in G.get((int(x // 20), int(y // 20)), ()):
        dx, dy = b[0] - a[0], b[1] - a[1]; L2 = dx * dx + dy * dy or 1e-9
        t = max(0, min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L2))
        if math.hypot(x - a[0] - t * dx, y - a[1] - t * dy) < (a[3] + b[3]) / 4:
            on += 1; break
print(f"{len(S)} sign posts, {on} on a carriageway")
