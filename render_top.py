"""Top-down render of a window of the built level: road decals (grey), paint + signs + buildings from the meshes."""
import sys, re, glob, json, math
from PIL import Image, ImageDraw
from region import LEVEL
L = 'build/levels/' + LEVEL
cx, cy, half, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
S = 1400; sc = S / (2 * half)
def px(x, y): return ((x - cx + half) * sc, (cy + half - y) * sc)
img = Image.new('RGB', (S, S), (70, 95, 60)); d = ImageDraw.Draw(img)
COL = {"tw_paint_white": (250, 250, 250), "tw_paint_yellow": (250, 200, 30), "tw_sign_red": (220, 30, 30),
       "tw_sign_blue": (40, 80, 220), "tw_sign_white": (255, 255, 255), "tw_sign_black": (0, 0, 0), "tw_sign_post": (120, 120, 120),
       "tw_hump": (120, 70, 40), "tw_beacon": (255, 150, 0), "tw_signal_pole": (30, 30, 30),
       "tw_fence": (230, 160, 60), "tw_hedge": (20, 140, 20), "tw_brick_red": (180, 40, 30), "tw_pavement": (190, 190, 180), "tw_asphalt_fill": (60, 60, 64), "tw_kerb": (240, 240, 230), "tw_deck": (90, 90, 95)}
roads = [json.loads(l) for f in glob.glob(L + '/main/MissionGroup/roads/*/items.level.json') for l in open(f)]
for r in roads:
    if r['class'] != 'DecalRoad': continue
    nd = r['nodes']
    if not any(abs(q[0] - cx) < half + 50 and abs(q[1] - cy) < half + 50 for q in nd): continue
    m = r['material']
    col = (60, 60, 64) if 'asphalt' in m else ((200, 190, 160) if 'paving' in m else ((150, 110, 60) if 'dirt' in m else None)) if ('asphalt' in m or 'paving' in m or 'dirt' in m) else ((255, 255, 255) if 'zebra' in m or 'white' in m else ((240, 190, 20) if 'yellow' in m else None))
    if col is None: continue
    for a, b in zip(nd, nd[1:]):
        d.line([px(*a[:2]), px(*b[:2])], fill=col, width=max(1, int(a[3] * sc)))
TILE = 512
for f in glob.glob(L + '/art/shapes/generated/t*.dae'):
    m = re.search(r't(\d\d)_(\d\d)([cvd])\.dae', f); tx, ty = int(m.group(1)) - 20, int(m.group(2)) - 20
    ox, oy = tx * TILE + TILE / 2, ty * TILE + TILE / 2
    if abs(ox - cx) > half + TILE or abs(oy - cy) > half + TILE: continue
    s = open(f).read()
    for g in re.finditer(r'<geometry id="(g\d+)".*?</geometry>', s, re.S):
        body = g.group(0)
        mat = re.search(r'<triangles material="([^"]+)"', body).group(1)
        if mat in COL: col = COL[mat]
        elif f.endswith('d.dae'): col = (90, 90, 95)
        elif mat in COL: col = COL[mat]
        elif mat.startswith(('tw_roof', 'tw_stucco', 'tw_tile', 'tw_sand', 'tw_clad')): col = (150, 110, 95)
        else: continue
        P = list(map(float, re.search(r'pa" count="\d+">([^<]*)<', body).group(1).split()))
        I = list(map(int, re.search(r'<p>([^<]*)</p>', body).group(1).split()))
        for k in range(0, len(I), 3):
            pts = [(P[3 * i] + ox, P[3 * i + 1] + oy) for i in I[k:k + 3]]
            if all(abs(x - cx) > half or abs(y - cy) > half for x, y in pts): continue
            d.polygon([px(*q) for q in pts], fill=col)
import os
if os.path.exists('signs_debug.json'):
    for x, y, nx, ny in json.load(open('signs_debug.json')):
        if abs(x - cx) < half and abs(y - cy) < half:
            a = px(x, y); b = px(x + nx * 3, y + ny * 3)
            d.line([a, b], fill=(255, 0, 255), width=3); d.ellipse([a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5], fill=(255, 0, 255))
img.save(out)
