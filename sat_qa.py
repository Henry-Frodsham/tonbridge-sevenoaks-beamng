"""Compare the built level against aerial imagery (cache3/sat, see sat_fetch.py) and LIDAR.

  python sat_qa.py index                 # parse the last build once -> cache3/sat_map.pkl
  python sat_qa.py scan [x0,y0,x1,y1]    # 25 m cells + per-decal strips -> cache3/sat_qa/cells.npz, lines.json
  python sat_qa.py hotspots              # cluster + rank -> cache3/sat_qa/hotspots.json
  python sat_qa.py crop X Y HALF out.png # imagery with the map drawn over it: THE tool for confirming anything

What the automatic flags are worth (checked by eye on the v9 build, 2026-12-02):
  dense_paint_unmapped  useful: lots of paint in the middle of the carriageway and none in the map -> found the
                        missing TW box junction, hatched centre strips, chevrons, car-park bays
  paint_missing/unseen  noisy (parked cars, kerbs, summer canopy read as paint); use to choose where to look
  road_on_grass         mostly pale concrete car parks; low value
  centre_line_*         per-decal straightened-strip test; ~50% false positives at 0.3 m/px
Paint is ~1 px wide at 0.3 m/px and yellow is indistinguishable from white in this imagery, so every finding must be
confirmed with `crop` (and ideally a Mapillary photo).  Cells with low local contrast (cloud/haze, `sharp` < 100)
are excluded; about half of the rural area is cloudy in the Esri mosaic.
The imagery is used for analysis only; fixes must come from open data (OSM, LIDAR, Mapillary, hand-checked lists)."""
import sys, os, re, glob, json, math, pickle
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from region import LEVEL
L = 'build/levels/' + LEVEL
SAT, T, PX = 'cache3/sat', 500, 1667
RES = T / PX
OUT = 'cache3/sat_qa'
CELL = 25

DECAL = {'tw_asphalt_res': 'road', 'tw_asphalt_main': 'road', 'tw_dirt_road': 'dirt', 'tw_paving': 'paving',
         'tw_line_white': 'white', 'tw_zebra': 'white', 'tw_line_yellow_double': 'yellow'}
MESH = {'tw_paint_white': 'white', 'tw_paint_yellow': 'yellow', 'tw_asphalt_fill': 'road', 'tw_deck': 'road',
        'tw_hump': 'hump', 'tw_pavement': 'pave', 'tw_kerb': 'kerb', 'tw_hedge': 'hedge', 'tw_fence': 'fence'}
ROOF = ('tw_roof',)


def tile_of(x, y): return int(math.floor(x / T)), int(math.floor(y / T))


def index():
    V = {}                                           # (ix, iy) -> {'lines': [(cls, pts[n,2], w[n])], 'tris': {cls: [arr]}}
    def slot(k): return V.setdefault(k, {'lines': [], 'tris': {}})
    for f in glob.glob(L + '/main/MissionGroup/roads/**/items.level.json', recursive=True):
        for l in open(f):
            r = json.loads(l)
            if r.get('class') != 'DecalRoad' or r['material'] not in DECAL: continue
            nd = np.array([q[:4] for q in r['nodes']], float)
            keys = {tile_of(x, y) for x, y in nd[:, :2]}
            for k in list(keys):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1): keys.add((k[0] + dx, k[1] + dy))
            for k in keys: slot(k)['lines'].append((DECAL[r['material']], nd[:, :2], nd[:, 3]))
    TILE = 512
    files = glob.glob(L + '/art/shapes/generated/t*.dae')
    for n, f in enumerate(files):
        m = re.search(r't(\d\d)_(\d\d)([cvd])\.dae', f)
        if not m: continue
        ox, oy = (int(m.group(1)) - 20) * TILE + TILE / 2, (int(m.group(2)) - 20) * TILE + TILE / 2
        s = open(f).read()
        for g in re.finditer(r'<geometry id="g\d+".*?</geometry>', s, re.S):
            body = g.group(0)
            mat = re.search(r'<triangles material="([^"]+)"', body).group(1)
            cls = MESH.get(mat) or ('roof' if mat.startswith(ROOF) else None)
            if cls is None and f.endswith('d.dae'): cls = 'road'
            if cls is None: continue
            P = np.array(re.search(r'pa" count="\d+">([^<]*)<', body).group(1).split(), np.float32).reshape(-1, 3)
            I = np.array(re.search(r'<p>([^<]*)</p>', body).group(1).split(), np.int64)
            stride = 1
            mi = re.findall(r'<input semantic="(\w+)"[^>]*offset="(\d+)"', re.search(r'<triangles.*?</triangles>', body, re.S).group(0))
            if mi: stride = max(int(o) for _, o in mi) + 1
            I = I[::stride].reshape(-1, 3)
            tri = P[I][:, :, :2] + np.array([ox, oy], np.float32)
            if cls in ('roof', 'hedge', 'fence', 'kerb'):           # vertical faces are useless top-down
                a = np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) -
                           (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
                tri = tri[a > 0.02] if cls != 'fence' else tri
            c = tri.mean(1)
            kx, ky = np.floor(c[:, 0] / T).astype(int), np.floor(c[:, 1] / T).astype(int)
            for k in set(zip(kx.tolist(), ky.tolist())):
                sel = (kx == k[0]) & (ky == k[1])
                slot(k)['tris'].setdefault(cls, []).append(tri[sel])
        if n % 200 == 0: print('mesh', n, len(files), flush=True)
    for v in V.values():
        v['tris'] = {c: np.concatenate(a) for c, a in v['tris'].items()}
    sg = json.load(open('signs_debug.json'))
    for s in sg:
        slot(tile_of(s[0], s[1])).setdefault('signs', []).append(s)
    pickle.dump(V, open('cache3/sat_map.pkl', 'wb'), protocol=4)
    print('tiles', len(V))


def raster_tile(V, ix, iy, x0=None, y0=None, half=None, S=None):
    """Map class masks for a window (defaults to the tile).  Returns dict cls -> bool array [S, S] (row 0 = north)."""
    if x0 is None: x0, y0, size, S = ix * T, iy * T, T, PX
    else: size = 2 * half; x0, y0 = x0 - half, y0 - half
    sc = S / size
    def px(p): return [((x - x0) * sc, (y0 + size - y) * sc) for x, y in p]
    out = {}
    keys = {(ix, iy)} if half is None else {(a, b) for a in range(int(math.floor(x0 / T)), int(math.floor((x0 + size) / T)) + 1)
                                            for b in range(int(math.floor(y0 / T)), int(math.floor((y0 + size) / T)) + 1)}
    imgs = {}
    def im(c):
        if c not in imgs: imgs[c] = Image.new('1', (S, S), 0)
        return ImageDraw.Draw(imgs[c])
    seen = set()
    for k in keys:
        v = V.get(k)
        if not v: continue
        for cls, pts, w in v['lines']:
            key = (cls, id(pts))
            if key in seen: continue
            seen.add(key)
            if pts[:, 0].max() < x0 - 20 or pts[:, 0].min() > x0 + size + 20 or pts[:, 1].max() < y0 - 20 or pts[:, 1].min() > y0 + size + 20: continue
            d = im(cls); P = px(pts)
            for i in range(len(P) - 1):
                wd = max(1, int(round(0.5 * (w[i] + w[i + 1]) * sc)))
                d.line([P[i], P[i + 1]], fill=1, width=wd)
                if cls in ('road', 'dirt', 'paving') and wd > 3:
                    r = wd / 2; d.ellipse([P[i][0] - r, P[i][1] - r, P[i][0] + r, P[i][1] + r], fill=1)
        for cls, tri in v['tris'].items():
            if not len(tri): continue
            d = im(cls)
            for t in tri:
                d.polygon(px(t), fill=1)
    for c, i in imgs.items(): out[c] = np.array(i, bool)
    return out


def lidar_window(x0, y0, size, S):
    """Canopy height (fz - dtm) and structure height (lz - dtm) resampled to the window (nearest)."""
    if not hasattr(lidar_window, 'g'):
        lidar_window.g = {k: np.load(f'cache3/grid_{k}.npy', mmap_mode='r') for k in ('dtm', 'fz', 'lz')}
    g = lidar_window.g
    xs = x0 + (np.arange(S) + 0.5) * size / S
    ys = y0 + size - (np.arange(S) + 0.5) * size / S
    jx = np.clip(np.round((xs + 8192) / 2).astype(int), 0, 8191)
    jy = np.clip(np.round((ys + 8192) / 2).astype(int), 0, 8191)
    i0, i1, j0, j1 = jy.min(), jy.max() + 1, jx.min(), jx.max() + 1
    sub = {k: np.asarray(a[i0:i1, j0:j1]) for k, a in g.items()}
    ry, rx = jy - i0, jx - j0
    dtm = sub['dtm'][np.ix_(ry, rx)]
    return sub['fz'][np.ix_(ry, rx)] - dtm, sub['lz'][np.ix_(ry, rx)] - dtm


def classify(rgb):
    """Imagery classes.  rgb uint8 [S,S,3]."""
    a = rgb.astype(np.int16)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    V = mx; Sat = (mx - mn) * 255 // np.maximum(mx, 1)
    def tophat(ch, k=5):
        im = Image.fromarray(np.clip(ch, 0, 255).astype(np.uint8))
        return ch - np.array(im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k)), np.int16)
    # paint is ~1 px wide at 0.3 m: thin bright ridges (5 px opening removes car roofs, keeps lines)
    white = (tophat(V) > 22) & (V > 85) & (Sat < 70)
    Yc = (R + G) // 2 - B
    yellow = (tophat(Yc) > 14) & (Yc > 28) & (R > 80) & (G > 0.6 * R)
    exg = 2 * G - R - B
    from scipy.ndimage import uniform_filter
    Vf = V.astype(np.float32)
    tex = uniform_filter(np.abs(Vf - uniform_filter(Vf, 5)), 7)
    green = (exg > 8) & (V > 85) & (tex < 3.8)            # smooth bright grass/crops, not tree crowns
    grey = (Sat < 38) & (V > 55) & (V < 175) & ~green
    return {'white': white, 'yellow': yellow, 'green': green, 'grey': grey}


def dilate(m, r):
    if r <= 0: return m
    from scipy.ndimage import distance_transform_edt
    if r <= 3:
        from scipy.ndimage import maximum_filter
        return maximum_filter(m, size=2 * r + 1)
    return distance_transform_edt(~m) <= r


def cell_sum(m):
    n = PX // round(CELL / RES)                    # 20 cells of 25 m in a 500 m tile
    k = PX // n
    return m[:n * k, :n * k].reshape(n, k, n, k).sum((1, 3))


def scan_tile(args):
    ix, iy, v = args
    fn = f'{SAT}/s_{ix}_{iy}.jpg'
    if not os.path.exists(fn): return [], {}
    M = raster_tile({(ix, iy): v}, ix, iy)
    z = np.zeros((PX, PX), bool)
    road = M.get('road', z) | M.get('dirt', z)
    if road.sum() < 2000: return [], {}
    rgb = np.array(Image.open(fn).convert('RGB'))
    if rgb.shape[:2] != (PX, PX): return [], {}
    C = classify(rgb)
    chm, nds = lidar_window(ix * T, iy * T, T, PX)
    from scipy.ndimage import distance_transform_edt
    open_sky = chm < 1.5                                   # nothing above the road surface in LIDAR
    din = distance_transform_edt(road & ~M.get('pave', z) & ~M.get('kerb', z))
    vis = (din >= 2) & open_sky
    centre = (din >= 7) & open_sky                         # >2.1 m from the kerb: out of the parked-car band
    MP = M.get('white', z) | M.get('yellow', z)
    near_map = dilate(MP, 3)                               # +-0.9 m tolerance
    paint = C['white'] | C['yellow']
    from scipy.ndimage import uniform_filter
    Vv = rgb.max(-1).astype(np.float32); hp = Vv - uniform_filter(Vv, 9)
    sharp_px = np.sqrt(uniform_filter(hp * hp, 61)) >= 10      # local contrast: False under cloud / haze
    f = dict(vis=cell_sum(vis), cen=cell_sum(centre),
             ip=cell_sum(paint & centre), ip_miss=cell_sum(paint & centre & ~near_map),
             mp=cell_sum(MP & centre), mp_unseen=cell_sum(MP & centre & ~dilate(paint, 3)),
             green=cell_sum(vis & C['green'] & ~M.get('dirt', z)), dirt=cell_sum(M.get('dirt', z) & vis))
    n = f['vis'].shape[0]; k = PX // n
    f['sharp'] = (hp[:n * k, :n * k].reshape(n, k, n, k).std((1, 3)) * 10).astype(int)   # x10; < 100 = cloud/haze
    # centre-line check: straighten the imagery along each carriageway decal (+-2.4 m, 0.15 m across, 0.3 m along),
    # average along the decal -> a painted line is a narrow peak in the mean cross profile; cars/kerbs are wide or
    # sit at the band edge.  Only the part of the decal inside this tile, open sky, sharp imagery.
    from scipy.ndimage import map_coordinates
    LAT = np.arange(-2.4, 2.401, 0.15); c0 = len(LAT) // 2
    okf = (open_sky & sharp_px).astype(np.float32); MPf = MP.astype(np.float32)
    LS = {}
    for cls, pts, w in v['lines']:
        if cls != 'road' or len(pts) < 2 or np.median(w) < 4.5: continue
        seg = np.diff(pts, axis=0); L = np.hypot(seg[:, 0], seg[:, 1]); cum = np.r_[0, np.cumsum(L)]
        ds = np.arange(0.15, cum[-1], 0.3)
        i = np.clip(np.searchsorted(cum, ds) - 1, 0, len(L) - 1); t = (ds - cum[i]) / np.maximum(L[i], 1e-6)
        P = pts[i] + t[:, None] * seg[i]; Tn = seg[i] / np.maximum(L[i], 1e-6)[:, None]
        X = P[:, None, 0] - Tn[:, None, 1] * LAT[None]; Y = P[:, None, 1] + Tn[:, None, 0] * LAT[None]
        Cc = (X - ix * T) / RES; Rr = (iy * T + T - Y) / RES
        ins = (Cc[:, c0] >= 0) & (Cc[:, c0] < PX - 1) & (Rr[:, c0] >= 0) & (Rr[:, c0] < PX - 1)
        if ins.sum() < 100: continue
        Cc, Rr, Pi = Cc[ins], Rr[ins], P[ins]
        good = map_coordinates(okf, [Rr[:, c0], Cc[:, c0]], order=0) > 0.5
        if good.sum() < 100: continue
        Sv = map_coordinates(Vv, [Rr.ravel(), Cc.ravel()], order=1).reshape(Rr.shape)[good]
        Sm = map_coordinates(MPf, [Rr.ravel(), Cc.ravel()], order=0).reshape(Rr.shape)[good]
        prof, mprof = Sv.mean(0), Sm.mean(0)
        k = int(np.argmax(prof[c0 - 7:c0 + 8])) + c0 - 7            # peak within +-1.05 m of the centre
        side = np.r_[prof[max(k - 10, 0):max(k - 3, 0)], prof[k + 4:k + 11]]
        prom = float(prof[k] - np.median(side)) if len(side) else 0.0
        edge = abs(k - c0) == 7
        kf = int(np.argmax(prof[2:-2])) + 2                       # strongest ridge anywhere in +-2.1 m
        sf = np.r_[prof[max(kf - 10, 0):max(kf - 3, 0)], prof[kf + 4:kf + 11]]
        prom_f = float(prof[kf] - np.median(sf)) if len(sf) else 0.0
        # lateral registration: wide strip (+-(w/2 + 3) m), imagery ridge profile vs map paint profile
        hw = float(np.median(w)) / 2 + 3.0
        LW = np.arange(-hw, hw + 1e-6, 0.15)
        Pg, Tg = Pi[good], None
        ii = np.flatnonzero(ins)[good]
        Tg = Tn[ii]
        XW = Pg[:, None, 0] - Tg[:, None, 1] * LW[None]; YW = Pg[:, None, 1] + Tg[:, None, 0] * LW[None]
        CW = np.clip((XW - ix * T) / RES, 0, PX - 1); RW = np.clip((iy * T + T - YW) / RES, 0, PX - 1)
        pw = map_coordinates(Vv, [RW.ravel(), CW.ravel()], order=1).reshape(RW.shape).mean(0)
        mw_ = map_coordinates(MPf, [RW.ravel(), CW.ravel()], order=0).reshape(RW.shape).mean(0)
        shift, corr = 0.0, 0.0
        if mw_.max() > 0.2 and len(pw) > 30:
            from scipy.ndimage import median_filter
            ridge = pw - median_filter(pw, 9)                      # thin bright lines only
            a = ridge - ridge.mean(); b = mw_ - mw_.mean()
            best = (-1e9, 0)
            for sft in range(-20, 21):                             # +-3 m
                if sft >= 0: num = (a[sft:] * b[:len(b) - sft]).sum()
                else: num = (a[:sft] * b[-sft:]).sum()
                best = max(best, (num, sft))
            den = np.sqrt((a * a).sum() * (b * b).sum()) or 1
            shift, corr = best[1] * 0.15, float(best[0] / den)
        mid = Pg[len(Pg) // 2]
        key = f'{pts[0][0]:.1f},{pts[0][1]:.1f},{pts[-1][0]:.1f},{pts[-1][1]:.1f}'
        LS[key + f'@{ix},{iy}'] = [int(good.sum()), round(prom, 2), int(edge), round(float(mprof[c0 - 7:c0 + 8].max()), 3),
                                   round(float(np.median(w)), 2), round(float(mid[0]), 1), round(float(mid[1]), 1),
                                   round(shift, 2), round(corr, 3), round(float(LAT[kf]), 2), round(prom_f, 2)]
    rows = []
    nc = f['vis'].shape[0]
    for r in range(nc):
        for c in range(nc):
            if f['vis'][r, c] < 200: continue
            x = ix * T + (c + 0.5) * CELL; y = iy * T + T - (r + 0.5) * CELL
            rows.append([x, y] + [int(f[k][r, c]) for k in f])
    return rows, LS


def scan():
    from multiprocessing import Pool
    V = pickle.load(open('cache3/sat_map.pkl', 'rb'))
    os.makedirs(OUT, exist_ok=True)
    tiles = sorted(V.keys())
    if len(sys.argv) > 2:
        bx = list(map(float, sys.argv[2].split(',')))
        tiles = [k for k in tiles if bx[0] <= k[0] * T < bx[2] and bx[1] <= k[1] * T < bx[3]]
    rows = []; LS = {}
    with Pool(int(os.environ.get('SAT_PROCS', '8'))) as pool:
        for n, (r, ls) in enumerate(pool.imap_unordered(scan_tile, ((ix, iy, V[(ix, iy)]) for ix, iy in tiles), chunksize=2)):
            rows += r
            LS.update(ls)
            if n % 50 == 0: print(n, len(tiles), len(rows), flush=True)
    keys = ['x', 'y', 'vis', 'cen', 'ip', 'ip_miss', 'mp', 'mp_unseen', 'green', 'dirt', 'sharp']
    np.savez_compressed(f'{OUT}/cells' + ('_part' if len(sys.argv) > 2 else '') + '.npz', data=np.array(rows, np.float32), keys=np.array(keys))
    json.dump(LS, open(f'{OUT}/lines' + ('_part' if len(sys.argv) > 2 else '') + '.json', 'w'))
    print('cells', len(rows), 'decals', len(LS))


def crop(cx, cy, half, out, S=1400):
    V = pickle.load(open('cache3/sat_map.pkl', 'rb'))
    x0, y0, size = cx - half, cy - half, 2 * half
    # mosaic imagery
    canvas = Image.new('RGB', (S, S), (0, 0, 0))
    sc = S / size
    for ix in range(int(math.floor(x0 / T)), int(math.floor((x0 + size) / T)) + 1):
        for iy in range(int(math.floor(y0 / T)), int(math.floor((y0 + size) / T)) + 1):
            fn = f'{SAT}/s_{ix}_{iy}.jpg'
            if not os.path.exists(fn): continue
            im = Image.open(fn).convert('RGB')
            w = int(round(T * sc))
            im = im.resize((w, w), Image.LANCZOS)
            canvas.paste(im, (int(round((ix * T - x0) * sc)), int(round((y0 + size - (iy * T + T)) * sc))))
    M = raster_tile(V, 0, 0, cx, cy, half, S)
    a = np.array(canvas).astype(np.float32)
    def edge(m):
        return m & ~(np.array(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0)
    def paint(mask, col, alpha=1.0):
        a[mask] = a[mask] * (1 - alpha) + np.array(col, np.float32) * alpha
    z = np.zeros((S, S), bool)
    road = M.get('road', z) | M.get('dirt', z)
    paint(edge(road), (0, 255, 255))
    paint(edge(M.get('pave', z)), (255, 160, 0), 0.8)
    paint(edge(M.get('roof', z)), (255, 60, 60), 0.9)
    paint(M.get('white', z), (255, 0, 255), 0.85)
    paint(M.get('yellow', z) , (0, 90, 255), 0.85)
    paint(M.get('hump', z), (255, 120, 0), 0.5)
    paint(edge(M.get('dirt', z)), (200, 120, 40))
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for k in V:
        for s in V[k].get('signs', []):
            if abs(s[0] - cx) < half and abs(s[1] - cy) < half:
                p = ((s[0] - x0) * sc, (y0 + size - s[1]) * sc)
                d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=(255, 0, 0), width=2)
                d.line([p, (p[0] + s[2] * 14, p[1] - s[3] * 14)], fill=(255, 0, 0), width=2)
    d.text((6, 6), f'({cx:.0f},{cy:.0f}) +-{half:.0f} m  cyan=map carriageway  magenta=map white  blue=map yellow  orange=pavement  red=roof/sign', fill=(255, 255, 0))
    img.save(out)


FLAGS = {   # name: (test on cell dict c, excess score)
    'dense_paint_unmapped': (lambda c: (c['sharp'] >= 100) & (c['cen'] >= 600) & (c['ip'] >= 0.18 * c['cen']) & (c['mp'] < 0.05 * c['cen']),
                             lambda c: c['ip']),
    'paint_missing':        (lambda c: (c['sharp'] >= 100) & (c['ip_miss'] >= 60) & (c['ip_miss'] >= 0.06 * c['cen']), lambda c: c['ip_miss']),
    'paint_unseen':         (lambda c: (c['sharp'] >= 100) & (c['mp'] >= 60) & (c['mp_unseen'] >= 0.75 * c['mp']), lambda c: c['mp_unseen']),
    'road_on_grass':        (lambda c: (c['sharp'] >= 100) & (c['green'] >= 300) & (c['green'] >= 0.35 * c['vis']), lambda c: c['green']),
}


def hotspots(fn=f'{OUT}/cells.npz'):
    """Cluster flagged 25 m cells (8-connected) -> cache3/sat_qa/hotspots.json, ranked by summed excess."""
    from scipy.ndimage import label
    z = np.load(fn); D = z['data']; K = [str(k) for k in z['keys']]
    c = {k: D[:, i] for i, k in enumerate(K)}
    gi = np.round((c['x'] + 8192 - CELL / 2) / CELL).astype(int); gj = np.round((c['y'] + 8192 - CELL / 2) / CELL).astype(int)
    N = int(16384 / CELL) + 2
    out = {'cells': int(len(D)), 'cloudy_cells': int((c['sharp'] < 100).sum()), 'flags': {}}
    for name, (test, score) in FLAGS.items():
        f = test(c); sc = score(c)
        G = np.zeros((N, N), bool); G[gj[f], gi[f]] = True
        lab, n = label(G, structure=np.ones((3, 3)))
        L = lab[gj, gi]
        H = []
        for k in range(1, n + 1):
            m = (L == k) & f
            w = sc[m]
            H.append(dict(x=float((c['x'][m] * w).sum() / w.sum()), y=float((c['y'][m] * w).sum() / w.sum()),
                          cells=int(m.sum()), score=float(w.sum())))
        H.sort(key=lambda h: -h['score'])
        out['flags'][name] = H
        print(name, 'cells', int(f.sum()), 'clusters', n)
    lf = fn.replace('cells', 'lines').replace('.npz', '.json')
    if os.path.exists(lf):
        LS = json.load(open(lf))
        ph, mi = [], []
        for k, (n, prom, edge, mp, w, x, y, shift, corr, kf, pf) in LS.items():
            if n < 200: continue
            if mp >= 0.25 and (prom < 3 or (edge and prom < 6)):
                ph.append(dict(x=x, y=y, samples=n, prominence=prom, width=w, key=k))
            if mp < 0.03 and prom >= 14 and not edge and w >= 6:
                mi.append(dict(x=x, y=y, samples=n, prominence=prom, width=w, key=k))
        out['flags']['centre_line_not_in_imagery'] = sorted(ph, key=lambda d: -d['samples'])
        out['flags']['centre_line_missing_in_map'] = sorted(mi, key=lambda d: -d['prominence'])
        print('centre line: not in imagery', len(ph), ' missing in map', len(mi), ' of', len(LS))
    json.dump(out, open(f'{OUT}/hotspots.json', 'w'), indent=0)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'index': index()
    elif cmd == 'scan': scan()
    elif cmd == 'hotspots': hotspots(*sys.argv[2:3])
    elif cmd == 'crop': crop(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
