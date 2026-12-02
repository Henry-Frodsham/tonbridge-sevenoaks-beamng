"""Build a BeamNG.drive level of Tonbridge + Sevenoaks (v3) from ./cache3 (see fetch3.py, lidar.py).

usage: python build3.py [output.zip] [--clip x0,y0,x1,y1]

The level is laid out on the British National Grid (EPSG:27700, OSTN15 transformation): level (0,0)
is region.E0/N0 (E 555500 N 151500), x = east, y = north, 2 m terrain grid straight from Environment Agency LIDAR.

Only vanilla content is referenced: /assets/... textures and meshes, plus a few
shapes/textures that live inside vanilla levels (template, east_coast_usa).
Map data (c) OpenStreetMap contributors, ODbL. LIDAR (c) Environment Agency, OGL v3.
"""
import json, math, os, sys, struct, zlib, zipfile, uuid, hashlib, time, random, shutil
from collections import defaultdict
import numpy as np
import pyproj
from pyproj import Transformer
from scipy import ndimage
import uk_road
import walkways
import streetscape
import furniture
import uk_signs
import region

HERE = os.path.dirname(os.path.abspath(__file__))
GRIDS = os.path.join(HERE, "cache3")
CACHE = os.environ.get("TW_OSM_CACHE") or GRIDS
VENDOR = os.path.join(HERE, "vendor")
BUILD = os.path.join(HERE, "build")
LEVEL = region.LEVEL
LP = f"/levels/{LEVEL}"
CLIP = None
_args = sys.argv[1:]
if "--clip" in _args:
    k = _args.index("--clip")
    CLIP = tuple(float(v) for v in _args[k + 1].split(","))
    _args = _args[:k] + _args[k + 2:]
OUT_ZIP = _args[0] if _args else os.path.join(HERE, LEVEL + ".zip")

# ----------------------------------------------------------------------------- world
E0, N0 = region.E0, region.N0
pyproj.network.set_network_enabled(True)          # fetches the OSTN15 grid once
_TF = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
TER_SIZE = 8192
SQ = 2.0
TER_ORIGIN = -TER_SIZE * SQ / 2.0
LIMIT = 8100.0
TILE = 512.0
SHIFT = (0.0, 0.0)          # OSM -> LIDAR registration, measured in main()

L_GRASS, L_ASPHALT, L_CONCRETE, L_FOREST, L_GRAVEL, L_MUD, L_FIELD = range(7)
TERRAIN_MATS = ["tw_grass", "tw_asphalt", "tw_concrete", "tw_forest", "tw_gravel", "tw_mud", "tw_field"]


def proj(lat, lon):
    e, n = _TF.transform(lon, lat)
    return (e - E0 + SHIFT[0], n - N0 + SHIFT[1])


# Town centres (lat, lon, radius of the "central" zone in m): stucco, shopfronts, double yellows
CENTRES_LL = [(51.1960, 0.2745, 800.0, "tonbridge"), (51.2720, 0.1905, 700.0, "sevenoaks")]
CENTRES = []


def centre_info(x, y):
    """(distance to the nearest centre, scaled so each centre's zone radius maps to 1100 m; centre key)"""
    best = (1e9, None)
    for cx, cy, r, k in CENTRES:
        d = math.hypot(x - cx, y - cy) * 1100.0 / r
        if d < best[0]:
            best = (d, k)
    return best


def pid():
    return str(uuid.uuid4())


def rnd(v, n=3):
    return round(float(v), n)


def hsh(s):
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)


_LOADED = {}


def load(name):
    """OSM elements with every lat/lon projected in one batch: geometry points and nodes get 'x', 'y'."""
    if name in _LOADED:
        return _LOADED[name]
    p = os.path.join(CACHE, name + ".json")
    if not os.path.exists(p):
        print(f"  (missing {name}.json, skipping)")
        return []
    els = json.load(open(p, encoding="utf-8"))["elements"]
    refs = []
    for el in els:
        if "lat" in el:
            refs.append(el)
        for g in el.get("geometry") or []:
            if g:
                refs.append(g)
        for m in el.get("members") or []:
            for g in m.get("geometry") or []:
                if g:
                    refs.append(g)
    if refs:
        lon = np.array([r["lon"] for r in refs])
        lat = np.array([r["lat"] for r in refs])
        E, N = _TF.transform(lon, lat)
        X = E - E0 + SHIFT[0]
        Y = N - N0 + SHIFT[1]
        for r, x, y in zip(refs, X.tolist(), Y.tolist()):
            r["x"], r["y"] = x, y
    _LOADED[name] = els
    return els


def inb(x, y, lim=LIMIT):
    if CLIP is not None:
        return CLIP[0] <= x <= CLIP[2] and CLIP[1] <= y <= CLIP[3]
    return abs(x) < lim and abs(y) < lim


# ----------------------------------------------------------------------------- geometry
def signed_area(p):
    a = 0.0
    n = len(p)
    for i in range(n):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def centroid(p):
    return (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p))


def clean_ring(p, tol=0.05):
    out = []
    for q in p:
        if not out or math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > tol:
            out.append(q)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= tol:
        out.pop()
    changed = True
    while changed and len(out) >= 3:
        changed = False
        n = len(out)
        for i in range(n):
            a, b, c = out[i - 1], out[i], out[(i + 1) % n]
            cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cr) < 0.02 * max(1e-6, math.hypot(c[0] - a[0], c[1] - a[1])):
                out.pop(i)
                changed = True
                break
    return out


def point_in_poly(x, y, poly):
    c = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            c = not c
        j = i
    return c


def seg_intersect(p1, p2, p3, p4):
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def is_simple(poly):
    n = len(poly)
    if n > 40:
        return False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if seg_intersect(a, b, poly[j], poly[(j + 1) % n]):
                return False
    return True


def inset_polygon(poly, d):
    """Miter-inset a CCW polygon by d. Returns None if the result is invalid."""
    n = len(poly)
    lines = []
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1e-6:
            return None
        nx, ny = -(y2 - y1) / L, (x2 - x1) / L        # inward normal (left of a CCW edge)
        lines.append(((x1 + nx * d, y1 + ny * d), ((x2 - x1) / L, (y2 - y1) / L)))
    out = []
    for i in range(n):
        (p, u), (q, v) = lines[i - 1], lines[i]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-6:
            out.append(q)
            continue
        t = ((q[0] - p[0]) * v[1] - (q[1] - p[1]) * v[0]) / den
        P = (p[0] + u[0] * t, p[1] + u[1] * t)
        if math.hypot(P[0] - poly[i][0], P[1] - poly[i][1]) > 3.5 * d:
            return None
        out.append(P)
    a0 = signed_area(poly)
    a1 = signed_area(out)
    if a1 <= 0.12 * a0 or not is_simple(out):
        return None
    for q in out:
        if not point_in_poly(q[0], q[1], poly):
            return None
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        c, e = out[i], out[(i + 1) % n]
        if (b[0] - a[0]) * (e[0] - c[0]) + (b[1] - a[1]) * (e[1] - c[1]) <= 0:
            return None
    return out


def earclip(poly):
    n = len(poly)
    if n < 3:
        return []
    idx = list(range(n))
    tris = []

    def convex(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 1e-9

    def inside(p, a, b, c):
        d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])
        d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1])
        d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        m = len(idx)
        done = False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if not convex(a, b, c):
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            done = True
            break
        if not done:
            break
    if len(idx) >= 3:
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def resample(pts, step):
    out = [pts[0]]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        L = math.hypot(bx - ax, by - ay)
        n = max(1, int(math.ceil(L / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    return out


def resample_uniform(pts, step):
    """Points every `step` metres of arc length (plus the end point), independent of the input vertex spacing."""
    out = [pts[0]]
    acc = 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        L = math.hypot(bx - ax, by - ay)
        pos = step - acc
        while pos < L:
            out.append((ax + (bx - ax) * pos / L, ay + (by - ay) * pos / L))
            pos += step
        acc = (acc + L) % step
    if math.hypot(out[-1][0] - pts[-1][0], out[-1][1] - pts[-1][1]) > step * 0.3:
        out.append(pts[-1])
    else:
        out[-1] = pts[-1]
    return out


def simplify(pts, tol):
    """Douglas-Peucker."""
    if len(pts) < 3:
        return list(pts)
    (ax, ay), (bx, by) = pts[0], pts[-1]
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) or 1e-9
    k, dm = 0, -1.0
    for i in range(1, len(pts) - 1):
        d = abs((pts[i][0] - ax) * dy - (pts[i][1] - ay) * dx) / L
        if d > dm:
            k, dm = i, d
    if dm <= tol:
        return [pts[0], pts[-1]]
    return simplify(pts[:k + 1], tol)[:-1] + simplify(pts[k:], tol)


def polyline_len(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def normals(pts):
    """Per-vertex left normals."""
    n = len(pts)
    res = []
    for i in range(n):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1.0
        res.append((-dy / L, dx / L))
    return res


def offset_line(pts, d):
    ns = normals(pts)
    return [(p[0] + n[0] * d, p[1] + n[1] * d) for p, n in zip(pts, ns)]


def point_at_dist_from_end(pts, d, from_end=True):
    """Walk d metres in from one end; returns (point, unit direction pointing towards that end)."""
    seq = pts[::-1] if from_end else pts
    acc = 0.0
    for a, b in zip(seq, seq[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + L >= d and L > 1e-6:
            t = (d - acc) / L
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            return p, ((a[0] - b[0]) / L, (a[1] - b[1]) / L)
        acc += L
    return None, None


# ----------------------------------------------------------------------------- rasters
def to_px(x, y):
    return ((x - TER_ORIGIN) / SQ, (y - TER_ORIGIN) / SQ)


def fill_polygon(arr, pts, value):
    if len(pts) < 3:
        return
    P = [to_px(x, y) for x, y in pts]
    ys = [p[1] for p in P]
    y0 = max(int(math.ceil(min(ys))), 0)
    y1 = min(int(math.floor(max(ys))), TER_SIZE - 1)
    m = len(P)
    edges = [(P[k], P[(k + 1) % m]) for k in range(m) if P[k][1] != P[(k + 1) % m][1]]
    for row in range(y0, y1 + 1):
        yc = row
        xs = []
        for (ax, ay), (bx, by) in edges:
            if (ay <= yc < by) or (by <= yc < ay):
                xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            c0 = max(int(math.ceil(xs[k])), 0)
            c1 = min(int(math.floor(xs[k + 1])), TER_SIZE - 1)
            if c1 >= c0:
                arr[row, c0:c1 + 1] = value


def raster_poly(pts, pad=0):
    """Rasterise a polygon into a local window: returns (j0, i0, bool mask) or None."""
    if len(pts) < 3:
        return None
    P = [to_px(x, y) for x, y in pts]
    i0 = max(int(math.floor(min(p[0] for p in P))) - pad, 0)
    i1 = min(int(math.ceil(max(p[0] for p in P))) + pad, TER_SIZE - 1)
    j0 = max(int(math.floor(min(p[1] for p in P))) - pad, 0)
    j1 = min(int(math.ceil(max(p[1] for p in P))) + pad, TER_SIZE - 1)
    if i1 < i0 or j1 < j0:
        return None
    m = np.zeros((j1 - j0 + 1, i1 - i0 + 1), dtype=bool)
    n = len(P)
    edges = [(P[k], P[(k + 1) % n]) for k in range(n) if P[k][1] != P[(k + 1) % n][1]]
    for row in range(j0, j1 + 1):
        yc = row
        xs = []
        for (ax, ay), (bx, by) in edges:
            if (ay <= yc < by) or (by <= yc < ay):
                xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            c0 = max(int(math.ceil(xs[k])), i0)
            c1 = min(int(math.floor(xs[k + 1])), i1)
            if c1 >= c0:
                m[row - j0, c0 - i0:c1 - i0 + 1] = True
    return j0, i0, m


def fill_thick_line(arr, pts, width, value):
    hw = width / 2.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        nx, ny = -dy / L * hw, dx / L * hw
        fill_polygon(arr, [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)], value)
    if hw > 1.0:
        for x, y in pts:
            fill_polygon(arr, [(x + hw * math.cos(a * math.pi / 4), y + hw * math.sin(a * math.pi / 4)) for a in range(8)], value)


def px_index(x, y):
    i = min(max(int((x - TER_ORIGIN) / SQ + 0.5), 0), TER_SIZE - 1)
    j = min(max(int((y - TER_ORIGIN) / SQ + 0.5), 0), TER_SIZE - 1)
    return j, i


def mask_at(arr, x, y):
    return arr[px_index(x, y)]


def dilate(mask, r):
    m = mask.copy()
    for _ in range(r):
        n = m.copy()
        n[1:, :] |= m[:-1, :]
        n[:-1, :] |= m[1:, :]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = n
    return m


# ----------------------------------------------------------------------------- OSM polygons
def join_rings(segments):
    segs = [list(s) for s in segments if len(s) >= 2]
    rings = []
    while segs:
        cur = segs.pop()
        changed = True
        while changed and cur[0] != cur[-1]:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                elif s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                elif s[-1] == cur[0]:
                    cur = s[:-1] + cur
                elif s[0] == cur[0]:
                    cur = s[::-1][:-1] + cur
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if len(cur) >= 4 and cur[0] == cur[-1]:
            rings.append(cur)
    return rings


def outer_rings(el, role="outer"):
    if el["type"] == "way":
        if role != "outer":
            return []
        g = [p for p in (el.get("geometry") or []) if p]
        if len(g) >= 4 and (g[0]["lat"], g[0]["lon"]) == (g[-1]["lat"], g[-1]["lon"]):
            return [[(p["x"], p["y"]) for p in g[:-1]]]
        return []
    segs = []
    for m in el.get("members", []):
        if m.get("role") == role and m.get("geometry"):
            segs.append([(round(p["x"], 3), round(p["y"], 3)) for p in m["geometry"] if p])
    return [r[:-1] for r in join_rings(segs)]


def way_pts(el):
    return [(g["x"], g["y"]) for g in (el.get("geometry") or []) if g]


# ----------------------------------------------------------------------------- mesh + collada
class Mesh:
    MAXV = 60000

    def __init__(self):
        self.parts = {}      # (mat, chunk) -> [P, N, U, I]
        self.cur = {}

    def _part(self, mat, need):
        c = self.cur.get(mat, 0)
        p = self.parts.get((mat, c))
        if p is not None and len(p[0]) + need > self.MAXV:
            c += 1
            p = None
        if p is None:
            p = self.parts[(mat, c)] = ([], [], [], [])
            self.cur[mat] = c
        return p

    def poly(self, mat, verts, uvs, hint=None):
        """Planar convex polygon (3+ verts), flat shaded."""
        n = len(verts)
        nx = ny = nz = 0.0
        for i in range(n):
            x1, y1, z1 = verts[i]
            x2, y2, z2 = verts[(i + 1) % n]
            nx += (y1 - y2) * (z1 + z2)
            ny += (z1 - z2) * (x1 + x2)
            nz += (x1 - x2) * (y1 + y2)
        L = math.sqrt(nx * nx + ny * ny + nz * nz)
        if L < 1e-9:
            return
        nx, ny, nz = nx / L, ny / L, nz / L
        if hint is not None and nx * hint[0] + ny * hint[1] + nz * hint[2] < 0:
            verts = verts[::-1]
            uvs = uvs[::-1]
            nx, ny, nz = -nx, -ny, -nz
        P, N, U, I = self._part(mat, n)
        b = len(P)
        for v, uv in zip(verts, uvs):
            P.append(v)
            N.append((nx, ny, nz))
            U.append(uv)
        for k in range(1, n - 1):
            I.extend((b, b + k, b + k + 1))

    def indexed(self, mat, verts, uvs, tris, normal):
        P, N, U, I = self._part(mat, len(verts))
        b = len(P)
        P.extend(verts)
        N.extend([normal] * len(verts))
        U.extend(uvs)
        for t in tris:
            I.extend((b + t[0], b + t[1], b + t[2]))

    def box(self, mat, cx, cy, z0, z1, hx, hy, ang, s=2.0):
        c, sn = math.cos(ang), math.sin(ang)
        corners = [(cx + c * a - sn * b, cy + sn * a + c * b) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        for i in range(4):
            (x1, y1), (x2, y2) = corners[i], corners[(i + 1) % 4]
            L = math.hypot(x2 - x1, y2 - y1)
            self.poly(mat, [(x1, y1, z0), (x2, y2, z0), (x2, y2, z1), (x1, y1, z1)],
                      [(0, z0 / s), (L / s, z0 / s), (L / s, z1 / s), (0, z1 / s)], ((y2 - y1), -(x2 - x1), 0))
        self.poly(mat, [(x, y, z1) for x, y in corners], [(x / s, y / s) for x, y in corners], (0, 0, 1))

    def nverts(self):
        return sum(len(p[0]) for p in self.parts.values())


def write_dae(path, mesh, name="mesh"):
    keys = sorted(mesh.parts)
    mats = sorted(set(k[0] for k in keys))
    o = ['<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
         '<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>\n<library_effects>\n']
    for m in mats:
        o.append(f'<effect id="{m}-fx"><profile_COMMON><technique sid="c"><lambert><diffuse><color>0.8 0.8 0.8 1</color></diffuse></lambert></technique></profile_COMMON></effect>\n')
    o.append('</library_effects>\n<library_materials>\n')
    for m in mats:
        o.append(f'<material id="{m}" name="{m}"><instance_effect url="#{m}-fx"/></material>\n')
    o.append('</library_materials>\n<library_geometries>\n')
    for k, (m, c) in enumerate(keys):
        P, N, U, I = mesh.parts[(m, c)]
        n = len(P)
        g = f"g{k}"
        o.append(f'<geometry id="{g}" name="{g}"><mesh>\n<source id="{g}p"><float_array id="{g}pa" count="{n*3}">')
        o.append(" ".join(f"{a:.2f} {b:.2f} {cc:.2f}" for a, b, cc in P))
        o.append(f'</float_array><technique_common><accessor source="#{g}pa" count="{n}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>\n')
        o.append(f'<source id="{g}n"><float_array id="{g}na" count="{n*3}">')
        o.append(" ".join(f"{a:.2f} {b:.2f} {cc:.2f}" for a, b, cc in N))
        o.append(f'</float_array><technique_common><accessor source="#{g}na" count="{n}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>\n')
        o.append(f'<source id="{g}t"><float_array id="{g}ta" count="{n*2}">')
        o.append(" ".join(f"{a:.3f} {b:.3f}" for a, b in U))
        o.append(f'</float_array><technique_common><accessor source="#{g}ta" count="{n}" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>\n')
        o.append(f'<vertices id="{g}v"><input semantic="POSITION" source="#{g}p"/></vertices>\n')
        o.append(f'<triangles material="{m}" count="{len(I)//3}"><input semantic="VERTEX" source="#{g}v" offset="0"/><input semantic="NORMAL" source="#{g}n" offset="0"/><input semantic="TEXCOORD" source="#{g}t" offset="0" set="0"/><p>')
        o.append(" ".join(map(str, I)))
        o.append('</p></triangles>\n</mesh></geometry>\n')
    o.append('</library_geometries>\n<library_visual_scenes><visual_scene id="scene" name="scene">\n')
    o.append(f'<node id="{name}" name="{name}" type="NODE">\n')
    for k, (m, c) in enumerate(keys):
        o.append(f'<instance_geometry url="#g{k}"><bind_material><technique_common><instance_material symbol="{m}" target="#{m}"/></technique_common></bind_material></instance_geometry>\n')
    o.append('</node>\n</visual_scene></library_visual_scenes>\n<scene><instance_visual_scene url="#scene"/></scene>\n</COLLADA>\n')
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(o))


class Tiles:
    """Per-tile collidable + visual-only meshes, in tile-local coordinates."""

    def __init__(self):
        self.t = {}

    def get(self, x, y, visual=False, deck=False):
        k = (int(math.floor(x / TILE)), int(math.floor(y / TILE)))
        if k not in self.t:
            self.t[k] = (Mesh(), Mesh(), Mesh())
        return self.t[k][2 if deck else (1 if visual else 0)], k[0] * TILE + TILE / 2, k[1] * TILE + TILE / 2


class DeckTiles:
    """View of Tiles that puts geometry into the per-tile deck meshes (collidable, and road decals render on them)."""

    def __init__(self, tiles):
        self.tiles = tiles

    def get(self, x, y, visual=False):
        return self.tiles.get(x, y, deck=True)


# ----------------------------------------------------------------------------- heightmap
def catmull_matrix(src, dst):
    s0, ds = src[0], src[1] - src[0]
    n = len(src)
    W = np.zeros((len(dst), n))
    t = (np.asarray(dst) - s0) / ds
    i1 = np.clip(np.floor(t).astype(int), 0, n - 2)
    f = t - i1
    w = [(-0.5 * f**3 + f**2 - 0.5 * f), (1.5 * f**3 - 2.5 * f**2 + 1),
         (-1.5 * f**3 + 2 * f**2 + 0.5 * f), (0.5 * f**3 - 0.5 * f**2)]
    rows = np.arange(len(dst))
    for k, off in enumerate((-1, 0, 1, 2)):
        np.add.at(W, (rows, np.clip(i1 + off, 0, n - 1)), w[k])
    return W


def load_grids():
    """LIDAR rasters on the terrain vertex grid (see lidar.py)."""
    g = {k: np.load(os.path.join(GRIDS, f"grid_{k}.npy")) for k in ("dtm", "lz", "fz", "veg")}
    assert g["dtm"].shape == (TER_SIZE, TER_SIZE)
    # light 3x3 smoothing of the bare-earth model: LIDAR noise reads as gravel-road chatter at 2 m
    D = g["dtm"].astype(np.float32)
    P = np.pad(D, 1, mode="edge")
    g["H"] = ((4 * D + P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 8.0).astype(np.float32)
    g["nds"] = np.clip(g["lz"] - g["dtm"], -5, 300).astype(np.float32)      # building / structure height
    g["chm"] = np.clip(g["fz"] - g["dtm"], -5, 300).astype(np.float32)      # canopy height
    return g


def bilinear(H, x, y):
    fx, fy = (x - TER_ORIGIN) / SQ, (y - TER_ORIGIN) / SQ
    ix = min(max(int(math.floor(fx)), 0), TER_SIZE - 2)
    iy = min(max(int(math.floor(fy)), 0), TER_SIZE - 2)
    tx = min(max(fx - ix, 0.0), 1.0)
    ty = min(max(fy - iy, 0.0), 1.0)
    a = H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx
    b = H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx
    return float(a * (1 - ty) + b * ty)


def flatten_corridors(H, corridors):
    """corridors: (pts, flat_half_width, blend). Smooths each long profile and levels the cross-section."""
    num = np.zeros_like(H)
    den = np.zeros_like(H)
    amax = np.zeros_like(H)
    for c in corridors:
        pts, half, blend = c[:3]
        offs = c[3] if len(c) > 3 else None
        zprof = c[4] if len(c) > 4 else None
        caps = c[5] if len(c) > 5 else (True, True)       # False: the strip stops dead at that end (bridge decks)
        rs = resample_uniform(pts, 4.0)
        if len(rs) < 2:
            continue
        if zprof is not None:
            offs = None
        h0 = np.array([bilinear(H, x, y) for x, y in rs]) if zprof is None else np.asarray(zprof, dtype=float)
        k = 3           # LIDAR is already the real road surface: only iron out noise (+-12 m)
        if zprof is not None:
            hs_ = h0
        elif len(h0) > 3:
            pad = np.pad(h0, k, mode="edge")
            hs_ = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
            w = np.clip(np.minimum(np.arange(len(h0)), np.arange(len(h0))[::-1]) / 6.0, 0, 1)
            hs_ = h0 * (1 - w) + hs_ * w           # ends pinned so neighbouring pieces agree
        else:
            hs_ = h0
        if offs:
            # bridge approach ramps: (from_end, dz, fade length, distance already covered on earlier pieces)
            xs_, ys_ = np.array([q[0] for q in rs]), np.array([q[1] for q in rs])
            s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs_), np.diff(ys_)))])
            for from_end, s0, ds, off in offs:
                hs_ = hs_ + np.interp(((s[-1] - s) if from_end else s) + s0, ds, off, right=0.0)
        R = half + blend
        prio = 12.0 if offs else 1.0            # bridge approaches win wherever corridors overlap
        for i in range(len(rs) - 1):
            (ax, ay), (bx, by) = rs[i], rs[i + 1]
            x0 = max(int(math.floor((min(ax, bx) - R - TER_ORIGIN) / SQ)), 0)
            x1 = min(int(math.ceil((max(ax, bx) + R - TER_ORIGIN) / SQ)), TER_SIZE - 1)
            y0 = max(int(math.floor((min(ay, by) - R - TER_ORIGIN) / SQ)), 0)
            y1 = min(int(math.ceil((max(ay, by) + R - TER_ORIGIN) / SQ)), TER_SIZE - 1)
            if x1 < x0 or y1 < y0:
                continue
            X = TER_ORIGIN + np.arange(x0, x1 + 1) * SQ
            Y = TER_ORIGIN + np.arange(y0, y1 + 1) * SQ
            XX, YY = np.meshgrid(X, Y)
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy or 1e-9
            traw = ((XX - ax) * dx + (YY - ay) * dy) / L2
            t = np.clip(traw, 0, 1)
            d = np.hypot(XX - (ax + t * dx), YY - (ay + t * dy))
            wgt = np.clip((R - d) / blend, 0, 1)
            wgt = wgt * wgt * (3 - 2 * wgt)
            if i == 0 and not caps[0]:
                wgt = np.where(traw < 0, 0.0, wgt)
            if i == len(rs) - 2 and not caps[1]:
                wgt = np.where(traw > 1, 0.0, wgt)
            h = hs_[i] + t * (hs_[i + 1] - hs_[i])
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            iw = prio * wgt / (d * d + 1.0)      # own centreline dominates; junctions blend smoothly
            num[sl] += iw * h
            den[sl] += iw
            np.maximum(amax[sl], wgt, out=amax[sl])
    target = np.where(den > 1e-6, num / np.maximum(den, 1e-6), H)
    return (H * (1 - amax) + target * amax).astype(np.float32)


def solve_road_profiles(pieces, Hd, node_z, stats):
    """One smooth longitudinal profile for the whole road network (Whittaker smoother on a graph).

    Unknowns: road height every 4 m along every on-ground piece; junction nodes are shared unknowns. Minimises
    w_data * (z - LIDAR road surface)^2 + lambda * (second difference)^2, so LIDAR noise, parked-car residue and the
    junction kinks of per-piece smoothing are ironed out while real hills stay. Deck-end nodes are pinned to the deck,
    bridge approach ramps enter as targets. Roundabout rings get a much stiffer lambda (they come out near-planar)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    idx, keyseq = {}, []

    def var(key):
        if key not in idx:
            idx[key] = len(idx)
        return idx[key]
    wsum, wt = defaultdict(float), defaultdict(float)
    rr, cc, vv = [], [], []
    nrow = 0
    out = {}
    for p in pieces:
        if p.deck is not None:
            continue
        rs = resample_uniform(p.pts, 4.0)
        n = len(rs)
        if n < 2:
            continue
        keys = []
        for k in range(n):
            if k == 0 and p.nids[0] is not None:
                keys.append(("n", p.nids[0]))
            elif k == n - 1 and p.nids[-1] is not None:
                keys.append(("n", p.nids[-1]))
            else:
                keys.append(("p", p.idx, k))
        vs = [var(kk) for kk in keys]
        ns = normals(rs)
        q = max(p.width * 0.3, 0.8)
        tgt = np.array([(bilinear(Hd, x, y) * 2 + bilinear(Hd, x + nx * q, y + ny * q) + bilinear(Hd, x - nx * q, y - ny * q)) / 4
                        for (x, y), (nx, ny) in zip(rs, ns)])
        wd = np.ones(n)
        if p.offs:
            xs_, ys_ = np.array([a[0] for a in rs]), np.array([a[1] for a in rs])
            s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs_), np.diff(ys_)))])
            for from_end, s0, ds, off in p.offs:
                d = ((s[-1] - s) if from_end else s) + s0
                tgt = tgt + np.interp(d, ds, off, right=0.0)
                wd = np.maximum(wd, np.where(d <= ds[-1], 25.0, 1.0))      # ramps must hold
        for v, t_, w_ in zip(vs, tgt, wd):
            wsum[v] += w_
            wt[v] += w_ * t_
        lam = 2500.0 if p.roundabout else (400.0 if p.rank >= 5 else 200.0)
        sl = math.sqrt(lam)
        for k in range(1, n - 1):
            for v, c in ((vs[k - 1], 1.0), (vs[k], -2.0), (vs[k + 1], 1.0)):
                rr.append(nrow)
                cc.append(v)
                vv.append(c * sl)
            nrow += 1
        out[p.idx] = vs
    for nid, z in node_z.items():
        if ("n", nid) in idx:
            v = idx[("n", nid)]
            wsum[v] += 1e5
            wt[v] += 1e5 * z
    N = len(idx)
    R = coo_matrix((vv, (rr, cc)), shape=(max(nrow, 1), N)).tocsr()
    W = coo_matrix(([wsum[i] for i in range(N)], (range(N), range(N))), shape=(N, N)).tocsr()
    b = np.array([wt[i] for i in range(N)])
    z = spsolve((W + R.T @ R).tocsc(), b)
    stats["profile_unknowns"] = N
    return {pi: z[vs] for pi, vs in out.items()}


# ----------------------------------------------------------------------------- roads
ROAD = {
    # hw: (width, material, renderPriority, drivable, rank)
    "motorway": (11.0, "tw_asphalt_main", 14, True, 9),
    "trunk": (9.0, "tw_asphalt_main", 14, True, 8),
    "primary": (8.0, "tw_asphalt_main", 13, True, 7),
    "secondary": (7.5, "tw_asphalt_main", 13, True, 6),
    "tertiary": (7.0, "tw_asphalt_main", 12, True, 5),
    "motorway_link": (6.0, "tw_asphalt_main", 12, True, 6),
    "trunk_link": (6.0, "tw_asphalt_main", 12, True, 6),
    "primary_link": (6.0, "tw_asphalt_main", 12, True, 6),
    "secondary_link": (6.0, "tw_asphalt_main", 12, True, 5),
    "tertiary_link": (6.0, "tw_asphalt_main", 12, True, 4),
    "unclassified": (5.8, "tw_asphalt_res", 11, True, 4),
    "residential": (5.8, "tw_asphalt_res", 11, True, 3),
    "road": (5.8, "tw_asphalt_res", 11, True, 3),
    "busway": (6.0, "tw_asphalt_res", 11, True, 3),
    "living_street": (5.0, "tw_asphalt_res", 11, True, 2),
    "service": (3.8, "tw_asphalt_res", 10, True, 1),
    "pedestrian": (6.0, "tw_paving", 10, False, 0),
    "track": (3.0, "tw_asphalt_res", 10, True, 0),       # user: no unsurfaced roads in Tonbridge / TW
}
UNPAVED = {"gravel", "dirt", "unpaved", "ground", "grass", "fine_gravel", "compacted", "earth", "mud", "sand"}
MPH = 0.44704
# how attractive a road class is to AI traffic (BeamNG traffic avoids < ~0.5 when spawning / routing)
DRIVABILITY = {"motorway": 1.0, "trunk": 1.0, "primary": 1.0, "secondary": 1.0, "tertiary": 0.9,
               "motorway_link": 1.0, "trunk_link": 1.0, "primary_link": 0.9, "secondary_link": 0.9, "tertiary_link": 0.8,
               "unclassified": 0.75, "residential": 0.7, "road": 0.7, "busway": 0.3, "living_street": 0.5,
               "service": 0.35, "track": 0.1}


def speed_limit(t, hw, urban, oneway):
    """UK speed limit in m/s: OSM maxspeed when tagged, otherwise the national defaults for the road class."""
    import re
    for key in ("maxspeed", "maxspeed:type", "source:maxspeed"):
        v = (t.get(key) or "").strip().lower()
        if not v:
            continue
        m = re.match(r"^(\d+(?:\.\d+)?)\s*(mph|km/h|kmh)?$", v)
        if m:
            n = float(m.group(1))
            if m.group(2) == "mph" or (m.group(2) is None and n in (5, 10, 15, 20, 30, 40, 50, 60, 70)):
                return max(n, 5) * MPH          # UK: unit-less values are almost always mph typed lazily
            return max(n, 8) / 3.6
        if "motorway" in v or "nsl_dual" in v:
            return 70 * MPH
        if "nsl_single" in v or v in ("national", "gb:national"):
            return 60 * MPH
        if "zone20" in v or "20" in v:
            return 20 * MPH
        if "urban" in v or "zone30" in v:
            return 30 * MPH
    if hw == "motorway":
        return 70 * MPH
    if hw.endswith("_link"):
        return 40 * MPH if not urban else 30 * MPH
    if hw in ("living_street",):
        return 10 * MPH
    if hw == "service":
        return (5 if t.get("service") in ("driveway", "parking_aisle", "drive-through") else 15) * MPH
    if hw == "track":
        return 10 * MPH
    if urban:
        return (40 if hw == "trunk" else 30) * MPH
    if hw == "trunk":
        return (70 if oneway else 60) * MPH
    if hw in ("primary", "secondary"):
        return 60 * MPH
    if hw == "tertiary":
        return 50 * MPH
    return 40 * MPH                     # rural lanes: national limit applies, nobody drives them at 60


def lane_split(t, lanes, oneway):
    """(lanes with the way direction, lanes against it)."""
    def gi(k):
        try:
            return int((t.get(k) or "0").split(";")[0])
        except ValueError:
            return 0
    if oneway:
        return max(1, lanes or 1), 0
    f, b = gi("lanes:forward"), gi("lanes:backward")
    if f and b:
        return f, b
    if lanes >= 2:
        if f:
            return f, max(1, lanes - f)
        if b:
            return max(1, lanes - b), b
        return (lanes + 1) // 2, max(1, lanes // 2)
    return 1, 1


class Piece:
    pass


class SegIndex:
    def __init__(self, cell=16.0):
        self.cell = cell
        self.g = defaultdict(list)

    def add(self, ax, ay, bx, by, half, ref):
        c = self.cell
        r = half + 1.0
        for i in range(int(math.floor((min(ax, bx) - r) / c)), int(math.floor((max(ax, bx) + r) / c)) + 1):
            for j in range(int(math.floor((min(ay, by) - r) / c)), int(math.floor((max(ay, by) + r) / c)) + 1):
                self.g[(i, j)].append((ax, ay, bx, by, half, ref))

    def inside(self, x, y, margin=0.0, exclude=None):
        for s in self.g.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))), ()):
            if exclude is not None and s[5] == exclude:
                continue
            ax, ay, bx, by, half, _ = s
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            if math.hypot(x - ax - t * dx, y - ay - t * dy) < half + margin:
                return True
        return False

    def nearest(self, x, y):
        best, bs = 1e9, None
        for s in self.g.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))), ()):
            ax, ay, bx, by, half, ref = s
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            d = math.hypot(x - ax - t * dx, y - ay - t * dy) - half
            if d < best:
                best, bs = d, s
        return best, bs


def sidewalk_sides(t):
    sw = t.get("sidewalk", t.get("sidewalk:both", ""))
    l = t.get("sidewalk:left", "")
    r = t.get("sidewalk:right", "")
    if sw in ("no", "none", "separate"):
        L = R = False
    elif sw == "left":
        L, R = True, False
    elif sw == "right":
        L, R = False, True
    elif sw in ("both", "yes"):
        L = R = True
    else:
        L = R = None
    if l in ("yes", "separate", "no"):
        L = l == "yes"
    if r in ("yes", "separate", "no"):
        R = r == "yes"
    return L, R


def density_grid(rings):
    """Building coverage fraction per 32 m cell, blurred over ~160 m."""
    n = int(TER_SIZE * SQ / 32)
    D = np.zeros((n, n), dtype=np.float32)
    for ring, _, _ in rings:
        a = abs(signed_area(ring))
        cx, cy = centroid(ring)
        i, j = int((cx - TER_ORIGIN) / 32), int((cy - TER_ORIGIN) / 32)
        if 0 <= i < n and 0 <= j < n:
            D[j, i] += a / (32 * 32)
    for _ in range(4):
        P = np.pad(D, 1, mode="edge")
        D = (P[:-2, :-2] + P[:-2, 1:-1] + P[:-2, 2:] + P[1:-1, :-2] + P[1:-1, 1:-1] + P[1:-1, 2:]
             + P[2:, :-2] + P[2:, 1:-1] + P[2:, 2:]) / 9.0
    return D


def density_at(D, x, y):
    i, j = int((x - TER_ORIGIN) / 32), int((y - TER_ORIGIN) / 32)
    if 0 <= i < D.shape[1] and 0 <= j < D.shape[0]:
        return float(D[j, i])
    return 0.0


def build_pieces(density):
    def wanted(el):
        t = el.get("tags", {})
        if el["type"] != "way" or t.get("highway") not in ROAD or t.get("area") == "yes":
            return False
        if t.get("tunnel") in ("yes", "culvert"):          # building_passage etc. stay
            return False
        return True
    ways = [el for el in load("highways") if wanted(el)]
    use = defaultdict(int)
    for w in ways:
        for n in set(w.get("nodes", [])):
            use[n] += 1
    pieces = []
    nodepos = {}
    for w in ways:
        t = w["tags"]
        hw = t["highway"]
        width, mat, prio, drivable, rank = ROAD[hw]
        # (surface=unpaved etc. deliberately ignored: everything is drawn surfaced)
        try:
            lanes = int(t.get("lanes", "0").split(";")[0])
        except ValueError:
            lanes = 0
        if lanes >= 3:
            width = max(width, lanes * 3.3)
        elif lanes == 1 and hw not in ("service", "track"):
            width = min(width, 4.5)
        w_tag = parse_len(t.get("width"))
        if w_tag and 2.5 <= w_tag <= 20:
            width = w_tag
        if hw == "service" and t.get("service") in ("driveway", "parking_aisle"):
            width = 3.2 if t["service"] == "driveway" else 5.0
        oneway = t.get("oneway") in ("yes", "1", "true", "-1") or t.get("junction") in ("roundabout", "circular")
        geom = w.get("geometry") or []
        nids = w.get("nodes") or [None] * len(geom)
        seq = []
        for g, n in zip(geom, nids):
            if g is None:
                seq.append(None)
                continue
            p = (g["x"], g["y"])
            if n is not None:
                nodepos[n] = p
            seq.append((p, n) if inb(*p) else None)
        if t.get("oneway") == "-1":
            seq = seq[::-1]
        runs, cur = [], []
        for s in seq:
            if s is None:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
            else:
                if cur and math.hypot(s[0][0] - cur[-1][0][0], s[0][1] - cur[-1][0][1]) < 0.3:
                    continue
                cur.append(s)
        if len(cur) >= 2:
            runs.append(cur)
        for run in runs:
            start = 0
            for i in range(1, len(run)):
                if i == len(run) - 1 or (run[i][1] is not None and use[run[i][1]] >= 2) or (i - start) >= 100:
                    part = run[start:i + 1]
                    if len(part) >= 2:
                        p = Piece()
                        p.idx = len(pieces)
                        p.way = w["id"]
                        p.hw, p.tags, p.width, p.mat, p.prio = hw, t, width, mat, prio
                        p.drivable, p.rank, p.oneway, p.lanes = drivable, rank, oneway, lanes
                        p.roundabout = t.get("junction") in ("roundabout", "circular")
                        p.pts = [q[0] for q in part]
                        p.nids = [q[1] for q in part]
                        mid = p.pts[len(p.pts) // 2]
                        p.urban = density_at(density, *mid) > 0.06
                        p.centre = centre_info(*mid)[0]
                        p.bridge = t.get("bridge") not in (None, "no") or t.get("man_made") == "bridge"
                        try:
                            p.layer = int(t.get("layer", "0"))
                        except ValueError:
                            p.layer = 0
                        p.deck = None          # per-point deck heights, filled in when LIDAR confirms a bridge
                        L, R = sidewalk_sides(t)
                        eligible = (p.urban and 2 <= rank <= 7 and hw not in ("trunk", "motorway")
                                    and not hw.endswith("_link") and mat != "tw_dirt_road")
                        p.pave_l = L if L is not None else eligible
                        p.pave_r = R if R is not None else eligible
                        if hw in ("service", "track", "pedestrian", "motorway", "trunk"):
                            p.pave_l = bool(L)
                            p.pave_r = bool(R)
                        p.pw = 2.2 if rank >= 5 else 1.8
                        # what the AI navgraph needs
                        p.way_sign = -1 if t.get("oneway") == "-1" else 1      # piece order vs OSM way order
                        p.speed = speed_limit(t, hw, p.urban, oneway)
                        drv = DRIVABILITY.get(hw, 0.5)
                        if hw == "service" and t.get("service") in ("driveway", "parking_aisle", "drive-through"):
                            drv = 0.1
                        if mat == "tw_dirt_road":
                            drv = min(drv, 0.2)
                        p.driv = drv
                        p.gated = (t.get("access") in ("private", "no", "customers", "delivery") or
                                   t.get("motor_vehicle") in ("private", "no") or t.get("motorcar") in ("private", "no"))
                        p.lf, p.lb = lane_split(t, lanes, oneway)
                        p.rural_hedge = ((not p.urban) and 3 <= rank <= 7 and hw not in ("trunk", "motorway")
                                         and not hw.endswith("_link"))
                        pieces.append(p)
                    start = i
    print(f"  {len(ways)} ways -> {len(pieces)} road pieces")
    return pieces, nodepos


# ----------------------------------------------------------------------------- traffic signals
SIG_HEAD = "/art/shapes/objects/trafficlight_city1.dae"     # vanilla 3-aspect head, lamps driven by instanceColor


def build_signals(pieces, ends_at, pt_tags, tiles, stats):
    """OSM traffic signals -> BeamNG signals.json (what the AI obeys) + signal heads, poles and stop lines.

    UK mapping practice is one highway=traffic_signals node per stop line with traffic_signals:direction; junction
    nodes tagged as a whole and signalised pedestrian crossings are handled too. Approaches that lead to the same
    junction (or cluster of junction nodes: dual carriageways) form one controller group; approaches running along
    the same axis share a phase, cross axes alternate. Lone crossings get a vehicle phase and an all-red phase.
    """
    occ = defaultdict(list)
    for p in pieces:
        if p.drivable:
            for i, n in enumerate(p.nids):
                if n is not None:
                    occ[n].append((p, i))

    def n_ends(nid):
        """Real road ends at a node: driveways, parking aisles and tracks don't make a signalled junction."""
        return sum(1 for q, _ in ends_at.get(nid, ()) if q.drivable and q.hw != "track" and
                   q.tags.get("service") not in ("driveway", "parking_aisle", "drive-through"))

    def node_xy(nid):
        p, i = occ[nid][0]
        return p.pts[i]

    src = {}
    for nid, t in pt_tags.items():
        if nid in occ and inb(*node_xy(nid)) and t.get("highway") == "traffic_signals" and \
                t.get("traffic_signals") not in ("emergency", "ramp_meter", "blinker", "level_crossing"):
            src[nid] = t
    src_xy = [node_xy(n) for n in src]
    for nid, t in pt_tags.items():
        if nid in src or nid not in occ or t.get("highway") != "crossing":
            continue
        if t.get("crossing") == "traffic_signals" or t.get("crossing_ref") in ("pelican", "puffin", "toucan", "pegasus"):
            x, y = node_xy(nid)
            if inb(x, y) and all(math.hypot(x - a, y - b) > 30 for a, b in src_xy):
                src[nid] = dict(t, _crossing="1")

    def travel_dir(p, i, sgn):
        pts = p.pts
        j = i - sgn
        if not (0 <= j < len(pts)):
            j, i = i, i + sgn
        (ax, ay), (bx, by) = pts[j], pts[i]
        L = math.hypot(bx - ax, by - ay) or 1.0
        return (bx - ax) / L, (by - ay) / L

    def walk_back(p, i, sgn, dist):
        """Point dist metres upstream of vertex i (travel along index order when sgn=+1) + travel direction."""
        pts = p.pts
        x, y = pts[i]
        ux, uy = travel_dir(p, i, sgn)
        k, rem = i, dist
        while rem > 1e-6:
            k2 = k - sgn
            if not (0 <= k2 < len(pts)):
                break
            (ax, ay), (bx, by) = pts[k], pts[k2]
            L = math.hypot(bx - ax, by - ay)
            if L < 1e-6:
                k = k2
                continue
            ux, uy = (ax - bx) / L, (ay - by) / L
            if L >= rem:
                x, y = ax + (bx - ax) * rem / L, ay + (by - ay) * rem / L
                rem = 0.0
                break
            rem -= L
            k = k2
            x, y = bx, by
        return x, y, ux, uy

    def downstream_junction(p, i, sgn, limit=35.0):
        acc, cur, ci, cs = 0.0, p, i, sgn
        for _ in range(8):
            pts = cur.pts
            end = len(pts) - 1 if cs == 1 else 0
            k = ci
            while k != end:
                acc += math.hypot(pts[k + cs][0] - pts[k][0], pts[k + cs][1] - pts[k][1])
                k += cs
            if acc > limit:
                return None, None
            nid = cur.nids[end]
            if nid is None:
                return None, None
            if n_ends(nid) >= 3:
                return nid, acc
            nxt = [(q, e) for q, e in ends_at.get(nid, ()) if q is not cur and q.drivable]
            if len(nxt) != 1:
                return None, None
            cur, at_end = nxt[0]
            ci, cs = (len(cur.pts) - 1, -1) if at_end else (0, 1)
        return None, None

    # ---- approaches (one per stop line per direction)
    apps = {}
    for nid, t in src.items():
        d = (t.get("traffic_signals:direction") or t.get("direction") or "").lower()
        junction = n_ends(nid) >= 3
        if junction:
            back = max(q.width for q, _ in ends_at[nid] if q.drivable) / 2 + 2.0
        elif d in ("forward", "backward") and not t.get("_crossing"):
            back = 0.6                           # the node IS the stop line
        else:
            back = 2.5                           # crossing: stop line just before the studs
        for p, i in occ[nid]:
            for sgn in (1, -1):
                if (sgn == 1 and i == 0) or (sgn == -1 and i == len(p.pts) - 1):
                    continue                     # nothing arrives at this vertex from that side on this piece
                if p.oneway and sgn == -1:
                    continue
                if d in ("forward", "backward") and (d == "forward") != (sgn * p.way_sign == 1):
                    continue
                x, y, ux, uy = walk_back(p, i, sgn, back)
                jn, jd = (nid, 0.0) if junction else downstream_junction(p, i, sgn)
                key = (p.idx, sgn, jn) if jn is not None else (p.idx, sgn, round(x / 25), round(y / 25))
                a = {"p": p, "sgn": sgn, "x": x, "y": y, "ux": ux, "uy": uy, "jn": jn, "jd": jd or 0.0, "src": nid,
                     "shuttle": t.get("traffic_signals") == "bridge"}
                # two signal nodes on one approach (stop line + junction node): keep the upstream one
                if key not in apps or a["jd"] > apps[key]["jd"]:
                    apps[key] = a
    apps = list(apps.values())

    # ---- group approaches into intersections (union-find over anchors)
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)
    anchors = {}
    for k, a in enumerate(apps):
        anc = ("j", a["jn"]) if a["jn"] is not None else ("x", a["src"])
        a["anc"] = anc
        anchors[anc] = node_xy(a["jn"]) if a["jn"] is not None else node_xy(a["src"])
    # merging too much only adds phases (safe); merging too little lets conflicting approaches show green together
    shuttle_anc = {a["anc"] for a in apps if a["shuttle"]}
    al = list(anchors.items())
    for i1 in range(len(al)):
        for i2 in range(i1 + 1, len(al)):
            (k1, (x1, y1)), (k2, (x2, y2)) = al[i1], al[i2]
            if k1 in shuttle_anc and k2 in shuttle_anc:
                lim = 250.0                       # both ends of a one-lane bridge
            elif k1[0] == "j" and k2[0] == "j":
                lim = 50.0
            elif k1[0] == "x" and k2[0] == "x":
                lim = 35.0
            else:
                lim = 45.0
            if math.hypot(x1 - x2, y1 - y2) < lim:
                union(k1, k2)
    groups_ = defaultdict(list)
    for a in apps:
        groups_[find(a["anc"])].append(a)

    # ---- controllers / sequences / instances
    ids = [0]

    def nid_():
        ids[0] += 1
        return ids[0]
    ctrl_by_key, controllers, sequences, instances, statics, markings = {}, [], [], [], [], []

    def controller(slot, green, red=2.0, dummy=False):
        key = (slot, green, red, dummy)
        if key not in ctrl_by_key:
            cid = nid_()
            ctrl_by_key[key] = cid
            if dummy:     # all-red time for pedestrians: a controller with no signals attached
                controllers.append({"id": cid, "name": f"uk_allred_{int(green)}", "type": "lightsBasic", "isSimple": False,
                                    "defaultIndex": 1, "states": [{"state": "redTrafficLight", "duration": green}]})
            else:         # UK: red -> red+amber -> green -> amber -> red
                controllers.append({"id": cid, "name": f"uk_{slot}_{int(green)}_{int(red)}", "type": "lightsBasicEU",
                                    "isSimple": False, "defaultIndex": 4,
                                    "states": [{"state": "redYellowTrafficLight", "duration": 2},
                                               {"state": "greenTrafficLight", "duration": green},
                                               {"state": "yellowTrafficLight", "duration": 3},
                                               {"state": "redTrafficLight", "duration": red}]})
        return ctrl_by_key[key]

    def duration(cid):
        c = next(c for c in controllers if c["id"] == cid)
        return float(sum(s["duration"] for s in c["states"]))

    def head(name, x, y, z, ux, uy):
        """Signal head facing the oncoming traffic, on a pole just behind it. Lamps face object +x, and BeamNG's
        rotationMatrix rows are the object axes (both read off west_coast_usa's placements of this head), so row 0 = -u."""
        statics.append({"class": "TSStatic", "persistentId": pid(), "__parent": "traffic_signals",
                        "position": [rnd(x), rnd(y), rnd(z + 2.75)],
                        "rotationMatrix": [rnd(-ux, 5), rnd(-uy, 5), 0, rnd(uy, 5), rnd(-ux, 5), 0, 0, 0, 1],
                        "shapeName": SIG_HEAD, "dynamic": True, "annotation": "TRAFFIC_SIGNALS",
                        "instanceColor": [0, 0, 0, 1], "instanceColor1": [0, 0, 0, 1], "instanceColor2": [0, 0, 0, 1],
                        "signalInstance": name, "useInstanceRenderData": True, "collisionType": "None",
                        "decalType": "None"})
        px, py = x + ux * 0.42, y + uy * 0.42
        mesh, ox, oy = tiles.get(px, py)
        mesh.box("tw_signal_pole", px - ox, py - oy, z - 0.4, z + 3.35, 0.065, 0.065, math.atan2(uy, ux), s=0.5)
        stats["signal_heads"] += 1

    for gi, (gk, ga) in enumerate(sorted(groups_.items(), key=lambda kv: str(kv[0]))):
        shuttle = any(a["shuttle"] for a in ga)
        phases = []
        for a in sorted(ga, key=lambda a: -a["p"].rank):
            for ph in phases:
                dot = ph[0][0] * a["ux"] + ph[0][1] * a["uy"]
                if dot > 0.6 or (dot < -0.6 and not shuttle):
                    ph[1].append(a)
                    break
            else:
                phases.append(((a["ux"], a["uy"]), [a]))
        is_jn = any(a["jn"] is not None for a in ga)
        seq_id = nid_()
        ph_json = []
        for slot, (_, pa) in enumerate(phases):
            rank = max(a["p"].rank for a in pa)
            if shuttle:
                green, red = 20.0, 8.0
            elif len(phases) == 1:
                green, red = 32.0, 2.0
            else:
                green, red = (26.0 if rank >= 5 else 16.0), 2.0
            cid = controller(slot, green, red)
            ph_json.append({"controllerIds": [cid], "totalDuration": duration(cid)})
            for k, a in enumerate(pa):
                p = a["p"]
                ux, uy = a["ux"], a["uy"]
                lx, ly = -uy, ux                          # left of the direction of travel (UK: the near side)
                lane = 0.0 if p.oneway else p.width / 4
                sx, sy = a["x"] + lx * lane, a["y"] + ly * lane
                name = f"tw_sig_{gi}_{slot}_{k}"
                instances.append({"id": nid_(), "name": name, "pos": [rnd(sx), rnd(sy), rnd(p.zf(sx, sy) + 0.3)],
                                  "dir": [rnd(ux, 5), rnd(uy, 5), 0.0], "group": f"tw_group_{gi}",
                                  "controllerId": cid, "sequenceId": seq_id, "startDisabled": False})
                # primary signal on the near-side kerb just past the stop line
                near_pave = p.pave_l if a["sgn"] == 1 else p.pave_r
                side = p.width / 2 + (p.pw * 0.6 if near_pave else 0.7)
                hx, hy = a["x"] + lx * side + ux * 0.8, a["y"] + ly * side + uy * 0.8
                hz = p.zf(a["x"] + lx * (p.width / 2 - 0.3), a["y"] + ly * (p.width / 2 - 0.3)) + (0.12 if near_pave else 0.0)
                head(name, hx, hy, hz, ux, uy)
                if p.oneway and (p.lf >= 2 or p.width >= 7.5):        # off-side repeater on multi-lane one-ways
                    hx2, hy2 = a["x"] - lx * side + ux * 0.8, a["y"] - ly * side + uy * 0.8
                    head(name, hx2, hy2, hz, ux, uy)
                # stop line across the lanes this signal controls
                e0 = -(p.width / 2 - 0.2) if p.oneway else 0.15
                e1 = p.width / 2 - 0.2
                pa_, pb_ = (a["x"] + lx * e0, a["y"] + ly * e0), (a["x"] + lx * e1, a["y"] + ly * e1)
                markings.append(decal("markings", "tw_line_white",
                                      [[rnd(q[0]), rnd(q[1]), rnd(p.zf(*q)), 0.3] for q in (pa_, pb_)], 22, 1.2))
                stats["signal_approaches"] += 1
        if len(phases) == 1 and not shuttle:
            cid = controller("ped", 12.0, dummy=True)       # pedestrian stage: everything red
            ph_json.append({"controllerIds": [cid], "totalDuration": duration(cid)})
        sequences.append({"id": seq_id, "name": f"tw_seq_{gi}", "ignoreTimer": False, "phases": ph_json,
                          "startDisabled": False, "startTime": 0})
        stats["signal_junctions" if is_jn else "signal_crossings_standalone"] += 1
    sig_junctions = {a["jn"] for a in apps if a["jn"] is not None}
    return ({"instances": instances, "controllers": controllers, "sequences": sequences},
            statics, markings, sig_junctions)


# ----------------------------------------------------------------------------- decal helpers
def decal(parent, mat, nodes, prio, tex_len, extra=None):
    o = {"class": "DecalRoad", "persistentId": pid(), "__parent": parent, "position": nodes[0][:3],
         "material": mat, "improvedSpline": True, "breakAngle": 3, "renderPriority": prio,
         "textureLength": tex_len, "distanceFade": [1000, 400], "startEndFade": [0, 0],
         "decalBias": 0.0015, "nodes": nodes}
    if extra:
        o.update(extra)
    return o


def hatched_centres():
    """data/hatched_centres.json -> [{'way', 'pts' (level polyline of the OSM way between from_m and to_m), 'width'}]"""
    fn = os.path.join(HERE, "data", "hatched_centres.json")
    if not os.path.exists(fn):
        return []
    want = {e["way"]: e for e in json.load(open(fn))}
    out = []
    for w in load("highways"):
        e = want.get(w["id"])
        if not e:
            continue
        g = [(q["x"], q["y"]) for q in w.get("geometry") or [] if q]
        rs = resample(g, 1.0)
        acc, sub = 0.0, []
        for k, q in enumerate(rs):
            if k:
                acc += math.dist(rs[k - 1], q)
            if e["from_m"] <= acc <= e["to_m"]:
                sub.append(q)
        if len(sub) >= 2:
            out.append({"way": w["id"], "pts": sub, "width": e.get("width", 1.5)})
    return out


def runs_where(pts, keep):
    out, cur = [], []
    for p, k in zip(pts, keep):
        if k:
            cur.append(p)
        else:
            if len(cur) >= 2:
                out.append(cur)
            cur = []
    if len(cur) >= 2:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- materials
def pbr(name, folder, base, tint=None, has_ao=True, extra=None, rough=True, nm=True):
    st = {"baseColorMap": f"{folder}/{base}_b.color.png"}
    if nm:
        st["normalMap"] = f"{folder}/{base}_nm.normal.png"
    if rough:
        st["roughnessMap"] = f"{folder}/{base}_r.data.png"
    if has_ao:
        st["ambientOcclusionMap"] = f"{folder}/{base}_ao.data.png"
    if tint:
        st["baseColorFactor"] = list(tint) + [1]
    m = {"name": name, "mapTo": name, "class": "Material", "persistentId": pid(),
         "Stages": [st, {}, {}, {}], "version": 1.5}
    if extra:
        m.update(extra)
    return m


def static_materials():
    T = "/assets/materials/tileable"
    M = {}

    def add(m):
        M[m["name"]] = m
    add(pbr("tw_brick_red", f"{T}/brick/brick_plain", "t_bricks_red_01"))
    add(pbr("tw_brick_brown", f"{T}/brick/brick_plain", "t_bricks_red_01", tint=(0.72, 0.62, 0.55)))
    add(pbr("tw_brick_yellow", f"{T}/brick/brick_painted", "t_brick_painted", tint=(0.93, 0.84, 0.62), has_ao=False))
    M["tw_brick_yellow"]["Stages"][0]["normalMap"] = f"{T}/brick/brick_painted/t_brick_plain_nm.normal.png"
    M["tw_brick_yellow"]["Stages"][0]["roughnessMap"] = f"{T}/brick/brick_painted/t_brick_plain_r.data.png"
    add(pbr("tw_brick_white", f"{T}/brick/t_brick_white_paint_01", "t_brick_white_paint_01"))
    add(pbr("tw_stucco_cream", f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=(0.96, 0.9, 0.76), has_ao=False))
    add(pbr("tw_stucco_white", f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=(0.97, 0.97, 0.94), has_ao=False))
    add(pbr("tw_stucco_grey", f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=(0.8, 0.82, 0.83), has_ao=False))
    add(pbr("tw_sandstone", f"{T}/brick/stone_brick_irregular", "t_stone_brick_irregular", tint=(1.0, 0.92, 0.78)))
    add(pbr("tw_concrete", f"{T}/concrete/concrete_plain", "t_concrete_plain"))
    add(pbr("tw_cladding", f"{T}/metal/m_metal_wall_corrugate", "t_metal_wall_corrugated", tint=(0.75, 0.78, 0.8)))
    add(pbr("tw_tilehang", f"{T}/tile/rooftiles", "t_rooftiles", tint=(0.95, 0.7, 0.6)))
    add(pbr("tw_roof_slate", f"{T}/roofing/t_slate_rooftiles_01", "t_slate_rooftiles_01", has_ao=False))
    add(pbr("tw_roof_tiles", f"{T}/tile/rooftiles", "t_rooftiles"))
    add(pbr("tw_roof_tiles_brown", f"{T}/tile/rooftiles", "t_rooftiles", tint=(0.7, 0.55, 0.5)))
    add(pbr("tw_roof_flat", f"{T}/roofing/asphalt_roof", "t_asphalt_roof"))
    add(pbr("tw_pavement", f"{T}/concrete/sidewalk1", "t_sidewalk1"))
    add(pbr("tw_kerb", f"{T}/concrete/concrete_plain", "t_concrete_plain", tint=(0.85, 0.85, 0.82)))
    add(pbr("tw_deck", f"{T}/concrete/concrete_plain", "t_concrete_plain", tint=(0.33, 0.33, 0.35)))
    add(pbr("tw_ballast", f"{T}/concrete/concrete_plain", "t_concrete_plain", tint=(0.42, 0.38, 0.33)))
    add(pbr("tw_platform", f"{T}/concrete/sidewalk1", "t_sidewalk1", tint=(0.9, 0.9, 0.88)))
    add({"name": "tw_hedge", "mapTo": "tw_hedge", "class": "Material", "persistentId": pid(), "version": 1.5,
         "Stages": [{"baseColorMap": "/assets/materials/foliage/bush/t_generibush_leaves/t_generic_bush_b.color.png",
                     "baseColorFactor": [0.78, 0.86, 0.66, 1]}, {}, {}, {}], "groundType": "GRASS"})
    add(pbr("tw_fence", f"{T}/wood/wood_rough", "t_wood_rough", has_ao=False, nm=False, rough=False))
    add(pbr("tw_rail", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.45, 0.42, 0.4)))
    for nm_, col in (("tw_paint_white", (1.0, 1.0, 0.98)), ("tw_paint_yellow", (1.0, 0.78, 0.12)),
                     ("tw_sign_white", (0.95, 0.95, 0.95)), ("tw_sign_red", (0.75, 0.05, 0.06)),
                     ("tw_sign_black", (0.03, 0.03, 0.03)), ("tw_sign_blue", (0.02, 0.2, 0.62)),
                     ("tw_sign_yellow", (1.0, 0.75, 0.0)), ("tw_sign_green", (0.05, 0.6, 0.2)),
                     ("tw_sign_back", (0.45, 0.46, 0.47)), ("tw_beacon", (1.0, 0.62, 0.05))):
        add(pbr(nm_, f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=col, has_ao=False, nm=False))
    M["tw_beacon"]["Stages"][0].update({"emissive": True, "emissiveFactor": [1.0, 0.55, 0.05], "emissiveIntensityNits": 600})
    add(pbr("tw_sign_post", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.62, 0.63, 0.64)))
    A2_ = "/assets/materials/decalroad/asphalt/m_asphalt_02"
    add({"name": "tw_asphalt_fill", "mapTo": "tw_asphalt_fill", "class": "Material", "persistentId": pid(), "version": 1.5,
         "Stages": [{"baseColorMap": f"{A2_}/t_road_asphalt1_b.color.png", "normalMap": f"{A2_}/t_road_asphalt1_nm.normal.png",
                     "roughnessMap": f"{A2_}/t_asphalt1_r.data.png", "ambientOcclusionMap": f"{A2_}/t_road_asphalt1_ao.data.png"},
                    {}, {}, {}], "annotation": "ASPHALT", "groundType": "ASPHALT"})
    add(pbr("tw_furn_red", f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=(0.62, 0.02, 0.03), has_ao=False, nm=False))
    add(pbr("tw_furn_green", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.08, 0.2, 0.1)))
    G_ = "/assets/materials/decalroad/detail/m_metal_grid_drain"
    add({"name": "tw_gully", "mapTo": "tw_gully", "class": "Material", "persistentId": pid(), "version": 1.5,
         "Stages": [{"baseColorMap": f"{G_}/t_metal_grid_drain_b.color.png", "opacityMap": f"{G_}/t_metal_grid_drain_o.data.png"},
                    {}, {}, {}], "alphaTest": True, "alphaRef": 100})
    add(pbr("tw_manhole", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.2, 0.19, 0.18)))
    add(pbr("tw_hump", "/assets/materials/tileable/road/m_asphalt", "t_asphalt", has_ao=False, nm=False, rough=False,
            tint=(0.55, 0.55, 0.55)))
    add(pbr("tw_signal_pole", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.16, 0.16, 0.17)))
    # lamp material of the vanilla /art/shapes/objects/trafficlight_city1 head (as defined by west_coast_usa)
    TL = "/assets/materials/utility/trafficLight"
    add({"name": "tw_trafficLight", "mapTo": "trafficlight", "class": "Material", "persistentId": pid(), "version": 1.5,
         "alphaRef": 239, "annotation": "TRAFFIC_SIGNALS", "castShadows": False, "groundType": "METAL",
         "materialTag0": "beamng", "translucent": True, "translucentBlendOp": "AddAlpha",
         "Stages": [{"animFlags": 16, "baseColorMap": f"{TL}/instanced_trafficlight_lights.png",
                     "colorPaletteMap": f"{TL}/instanced_trafficlight_palette.color.png", "emissive": True,
                     "emissiveFactor": [1, 1, 1], "emissiveIntensityNits": 5000,
                     "emissiveMap": f"{TL}/instanced_trafficlight_lights.png", "instanceDiffuse": True,
                     "instanceEmissive": True, "pixelSpecular": True, "roughnessFactor": 0.607767701,
                     "sequenceFramePerSec": 10, "sequenceSegmentSize": 0.00139999995, "vertColor": True,
                     "vertColorEmissive": True}, {}, {}, {}]})
    M["tw_rail"]["Stages"][0]["roughnessMap"] = f"{T}/metal/metal_galvanized/t_metal_galvanized_02_r.data.png"
    W = "/assets/materials/trim/plastic/windows_doors"
    add({"name": "tw_windows", "mapTo": "tw_windows", "class": "Material", "persistentId": pid(), "version": 1.5,
         "Stages": [{"baseColorMap": f"{W}/t_windows_doors_b.color.png", "normalMap": f"{W}/t_windows_doors_nm.normal.png",
                     "roughnessMap": f"{W}/t_windows_doors_r.data.png", "ambientOcclusionMap": f"{W}/t_windows_doors_ao.data.png",
                     "metallicMap": f"{W}/t_windows_doors_m.data.png"}, {}, {}, {}]})
    IW = "/assets/materials/trim/plastic/italy_bld_ind_windows"
    add({"name": "tw_ind_windows", "mapTo": "tw_ind_windows", "class": "Material", "persistentId": pid(),
         "Stages": [{"colorMap": f"{IW}/Italy_bld_ind_windows_d.dds", "normalMap": f"{IW}/Italy_bld_ind_windows_n.dds",
                     "specularMap": f"{IW}/Italy_bld_ind_windows_s.dds", "pixelSpecular": True}, {}, {}, {}]})
    for nm_, col in (("tw_fascia_green", (0.08, 0.25, 0.16)), ("tw_fascia_navy", (0.07, 0.1, 0.25)),
                     ("tw_fascia_red", (0.4, 0.06, 0.08)), ("tw_fascia_black", (0.05, 0.05, 0.05)),
                     ("tw_fascia_cream", (0.85, 0.8, 0.65))):
        add(pbr(nm_, f"{T}/concrete/concrete_painted", "t_concrete_painted", tint=col, has_ao=False))
    for m in M.values():
        if m["name"] not in ("tw_windows", "tw_ind_windows", "tw_hedge", "tw_trafficLight"):
            m["doubleSided"] = True
    return M


def road_materials():
    D = "/assets/materials/decalroad"

    def road(name, st, ann="ASPHALT", **kw):
        m = {"name": name, "mapTo": "unmapped_mat", "class": "Material", "persistentId": pid(),
             "Stages": [st, {}, {}, {}], "annotation": ann, "castShadows": False, "materialTag0": "RoadAndPath",
             "materialTag1": "beamng", "translucent": True, "translucentZWrite": True, "version": 1.5}
        m.update(kw)
        return m
    A1 = f"{D}/asphalt/AsphaltRoad_variation_01"
    A2 = f"{D}/asphalt/m_asphalt_02"
    L = f"{D}/lines"
    wear = [road(nm_, {"baseColorMap": f"{D}/{fold}/{tex}_b.color.png", "opacityMap": f"{D}/{fold}/{tex}_o.data.png"})
            for nm_, fold, tex in (("tw_reinstate", "asphalt/repair2", "t_asphalt_repair_joint_02"),
                                   ("tw_patch", "asphalt/road_patches1", "t_asphalt_patchstrip"),
                                   ("tw_cracks", "asphalt/m_asphalt_cracks", "t_asphalt_cracks_02"),
                                   ("tw_edge_break", "asphalt/m_asphalt_damage_edge", "t_asphalt_damage_edge"))]
    return {m["name"]: m for m in wear + [
        road("tw_asphalt_main", {"ambientOcclusionMap": f"{A1}/t_asphalt_variation_01_ao.data.png",
                                 "baseColorMap": f"{A1}/t_asphalt_variation_01_b.color.png",
                                 "normalMap": f"{A1}/t_asphalt_variation_01_nm.normal.png",
                                 "roughnessMap": f"{A1}/t_asphalt_variation_01_r.data.png",
                                 "opacityMap": f"{A1}/t_asphalt_variation_01_o.data.png",
                                 "baseColorFactor": [0.72, 0.72, 0.72, 1]}),
        road("tw_asphalt_res", {"ambientOcclusionMap": f"{A2}/t_road_asphalt1_ao.data.png",
                                "baseColorMap": f"{A2}/t_road_asphalt1_b.color.png",
                                "normalMap": f"{A2}/t_road_asphalt1_nm.normal.png",
                                "roughnessMap": f"{A2}/t_asphalt1_r.data.png",
                                "opacityMap": f"{A2}/t_road_asphalt2_o.data.png",
                                "baseColorFactor": [0.8, 0.8, 0.8, 1]}),
        road("tw_paving", {"ambientOcclusionMap": f"{D}/concrete/street_concrete1/t_street_concrete_ao.data.png",
                           "baseColorMap": f"{D}/concrete/street_concrete1/t_street_concrete_b.color.png",
                           "normalMap": f"{D}/concrete/street_concrete1/t_street_concrete_nm.normal.png",
                           "roughnessMap": f"{D}/concrete/street_concrete1/t_street_concrete_r.data.png"}, "CONCRETE"),
        road("tw_dirt_road", {"ambientOcclusionMap": f"{D}/dirt/Dirt_road_variation_01/t_dirt_variation_01_ao.data.png",
                              "baseColorMap": f"{D}/dirt/Dirt_road_variation_01/t_dirt_variation_01_b.color.png",
                              "opacityMap": f"{D}/dirt/Dirt_road_variation_01/t_dirt_variation_01_o.data.png"}, "DIRT"),
        road("tw_rail_ballast", {"baseColorMap": f"{D}/dirt/road_gravel/t_dirt_road_02_b.color.png",
                                 "baseColorFactor": [0.6, 0.58, 0.55, 1]}, "GRAVEL"),
        road("tw_line_dashed", {"baseColorMap": f"{L}/line_white_dashed/t_line_white_dashed_b.color.png",
                                "opacityMap": f"{L}/line_white_dashed/t_line_white_dashed_o.data.png",
                                "roughnessMap": f"{L}/line_white_dashed/t_line_white_dashed_r.data.png",
                                "opacityFactor": 0.85}, "SOLID_LINE", materialTag2="markings"),
        road("tw_line_white", {"baseColorMap": f"{L}/line_white/t_line_white_b.color.png",
                               "normalMap": f"{L}/line_white/t_line_white_nm.normal.png",
                               "opacityMap": f"{L}/line_white/t_line_white_o.data.png",
                               "opacityFactor": 0.85}, "SOLID_LINE", materialTag2="markings"),
        road("tw_line_yellow_double", {"baseColorMap": f"{L}/line_yellow_double/t_line_yellow_double_b.color.png",
                                       "normalMap": f"{L}/line_yellow_double/t_line_yellow_double_nm.normal.png",
                                       "opacityMap": f"{L}/line_yellow_double/t_line_yellow_double_o.data.png",
                                       "roughnessMap": f"{L}/line_yellow_double/t_line_yellow_double_r.data.png",
                                       "opacityFactor": 0.9}, "SOLID_LINE", materialTag2="markings"),
        road("tw_zebra", {"baseColorMap": f"{L}/m_marking_zebra/t_line_crossing_white_b.color.png",
                          "normalMap": f"{L}/m_marking_zebra/t_line_crossing_white_nm.normal.png",
                          "opacityMap": f"{L}/m_marking_zebra/t_line_crossing_white_o.data.png",
                          "roughnessMap": f"{L}/m_marking_zebra/t_line_crossing_white_r.data.png",
                          "opacityFactor": 0.85}, "SOLID_LINE", materialTag2="markings"),
    ]}


def terrain_materials():
    A = "/assets/materials/terrain"
    TB = "/levels/template/art/terrains"

    def tm(name, gm, ddir, det, mdir, mac, base):
        d = {"internalName": name, "class": "TerrainMaterial", "persistentId": pid(), "groundmodelName": gm}
        for ch, sfx in (("ao", "ao"), ("baseColor", "b"), ("height", "h"), ("normal", "nm"), ("roughness", "r")):
            d[f"{ch}BaseTex"] = f"{TB}/t_terrain_base_{base}_{sfx}.png"
            d[f"{ch}BaseTexSize"] = 512
            d[f"{ch}DetailTex"] = f"{A}/{ddir}/{det}_{sfx}.png"
            d[f"{ch}MacroTex"] = f"{A}/{mdir}/{mac}_{sfx}.png"
            d[f"{ch}MacroTexSize"] = 64
        d.update({"aoDetailStrength": [1, 0], "baseColorDetailStrength": [0.3, 0.2],
                  "baseColorMacroStrength": [0.1, 0.15], "normalDetailStrength": [0.7, 0.2],
                  "normalMacroStrength": [0.3, 0.4], "roughnessDetailStrength": [0.5, 0.3],
                  "roughnessMacroStrength": [0.3, 0.6], "macroDistances": [0, 10, 100, 3000],
                  "detailDistances": [0, 0, 30, 50]})
        return name, d
    mats = dict([
        tm("tw_grass", "GRASS", "grass/ind_grass", "t_ind_grass", "soil/macro_clumply", "t_macro_clumpy", "grass"),
        tm("tw_asphalt", "ASPHALT", "asphalt/asphalt", "t_asphalt", "asphalt/macro_asphalt", "t_macro_asphalt", "asphalt"),
        tm("tw_concrete", "CONCRETE", "concrete/concrete", "t_concrete_damaged", "concrete/macro_concrete", "t_macro_concrete", "concrete"),
        tm("tw_forest", "DIRT", "forest/t_forest_ground", "t_forest_ground", "forest/t_macro_forest", "t_macro_forest", "dirt"),
        tm("tw_gravel", "GRAVEL", "soil/t_gravel", "t_gravel", "soil/macro_clumply", "t_macro_clumpy", "gravel"),
        tm("tw_mud", "MUD", "mud/mud", "t_mud", "soil/macro_clumply", "t_macro_clumpy", "mud"),
        tm("tw_field", "GRASS", "grass/t_grass_01", "t_grass_01", "grass/macro_grass", "t_macro_grass", "grass"),
    ])
    mats["twTerrainMaterialTextureSet"] = {"name": "twTerrainMaterialTextureSet", "class": "TerrainMaterialTextureSet",
                                           "baseTexSize": [512, 512], "detailTexSize": [1024, 1024],
                                           "macroTexSize": [1024, 1024]}
    return mats


def grass_materials():
    G = "/levels/template/art/shapes/groundcover"
    return {"tw_grass_cover": {
        "name": "tw_grass_cover", "mapTo": "unmapped_mat", "class": "Material", "persistentId": pid(),
        "Stages": [{"baseColorMap": f"{G}/t_grass_middle_d.color.png", "normalMap": f"{G}/t_grass_middle_nm.normal.png",
                    "opacityMap": f"{G}/t_grass_middle_o.data.png", "roughnessMap": f"{G}/t_grass_middle_r.data.png",
                    "baseColorFactor": [0.8, 0.95, 0.75, 1]}, {}, {}, {}],
        "alphaRef": 115, "alphaTest": True, "doubleSided": True, "invertBackFaceNormals": True,
        "materialTag0": "beamng", "materialTag1": "vegetation", "subSurface": True, "subSurfaceIntensity": 1,
        "translucentBlendOp": "None", "translucentZWrite": True, "version": 1.5}}


# ----------------------------------------------------------------------------- buildings
# window atlas regions in a 512px rendition of t_windows_doors_b (x0, y0, x1, y1)
ATLAS = {
    "sash": (10, 290, 106, 502), "curtain": (118, 290, 214, 502), "casement": (4, 50, 108, 240),
    "blinds": (118, 50, 220, 274), "small_a": (232, 140, 322, 276), "small_b": (332, 140, 428, 276),
    "narrow": (436, 92, 506, 276), "door": (228, 288, 326, 506), "shop": (334, 290, 440, 506),
}


def atlas_uv(name):
    x0, y0, x1, y1 = ATLAS[name]
    return [(x0 / 512, 1 - y1 / 512), (x1 / 512, 1 - y1 / 512), (x1 / 512, 1 - y0 / 512), (x0 / 512, 1 - y0 / 512)]


RESIDENTIAL = {"house", "detached", "semidetached_house", "terrace", "residential", "bungalow", "cottage",
               "farm", "static_caravan", "villa"}
SMALL = {"garage", "garages", "shed", "carport", "hut", "cabin", "greenhouse", "kiosk", "toilets",
         "allotment_house", "outbuilding", "bunker"}
COMMERCIAL = {"commercial", "retail", "office", "hotel", "supermarket", "bank", "pub"}
CIVIC = {"public", "civic", "government", "hospital", "school", "college", "university", "train_station",
         "fire_station", "library", "museum", "theatre", "community_centre", "kindergarten", "transportation"}
APARTMENTS = {"apartments", "dormitory", "flats"}
INDUSTRIAL = {"industrial", "warehouse", "manufacture", "service", "storage_tank", "barn", "hangar",
              "farm_auxiliary", "depot"}
CHURCH = {"church", "cathedral", "chapel", "religious", "mosque", "synagogue", "temple"}


def parse_len(s):
    if not s:
        return None
    try:
        return float(str(s).replace("m", "").replace(",", ".").strip().split(";")[0].split()[0])
    except (ValueError, IndexError):
        return None


class Style:
    pass


def choose_style(t, area, key, cx, cy, dens, lid=None):
    b = t.get("building", "yes")
    r = random.Random(hsh(key))
    s = Style()
    dist_c, town = centre_info(cx, cy)
    central = dist_c < 1100 and dens > 0.12
    if b in SMALL or (b == "yes" and area < 30):
        s.kind = "small"
    elif b in CHURCH or t.get("amenity") == "place_of_worship":
        s.kind = "church"
    elif b in INDUSTRIAL or (b == "yes" and area > 1500 and not central):
        s.kind = "industrial"
    elif b in APARTMENTS:
        s.kind = "flats"
    elif b in COMMERCIAL or b in CIVIC or (b == "yes" and central and area > 60):
        s.kind = "commercial"
    elif b in RESIDENTIAL or b == "yes":
        s.kind = "house" if area < 400 else ("flats" if area < 1500 else "commercial")
    else:
        s.kind = "house" if area < 300 else "commercial"
    lv = parse_len(t.get("building:levels"))
    h = parse_len(t.get("height"))
    s.parapet = s.shop = s.door = s.chimneys = s.tower = False
    s.upper = None
    if s.kind == "small":
        s.floors, s.fh = 1, 2.6
        s.wall = r.choice(["tw_brick_red", "tw_brick_brown", "tw_concrete", "tw_stucco_white"])
        s.roof, s.rooftype, s.win = "tw_roof_flat", "flat", None
    elif s.kind == "church":
        s.floors, s.fh = 1, 9.0
        s.wall = r.choice(["tw_sandstone", "tw_sandstone", "tw_brick_red"])
        s.roof, s.rooftype, s.win = "tw_roof_slate", "pitched", "narrow"
        s.tower = area > 150
    elif s.kind == "industrial":
        s.floors, s.fh = 1, 7.0
        s.wall = r.choice(["tw_cladding", "tw_cladding", "tw_concrete", "tw_brick_red"])
        s.roof, s.rooftype, s.win = "tw_roof_flat", "flat", "ind"
    elif s.kind == "flats":
        s.floors, s.fh = r.choice([3, 3, 4, 5]), 2.9
        s.wall = r.choice(["tw_brick_red", "tw_brick_brown", "tw_brick_yellow", "tw_stucco_white", "tw_concrete"])
        s.roof = r.choice(["tw_roof_slate", "tw_roof_tiles", "tw_roof_flat"])
        s.rooftype = "flat" if s.roof == "tw_roof_flat" else "pitched"
        s.parapet = s.rooftype == "flat"
        s.win = r.choice(["small_a", "small_b", "sash", "curtain"])
        s.door = True
    elif s.kind == "commercial":
        s.floors, s.fh = (r.choice([2, 3, 3, 4]) if central else r.choice([2, 2, 3])), 3.3
        if central:
            s.wall = r.choice(["tw_stucco_cream", "tw_stucco_white", "tw_stucco_cream", "tw_brick_red",
                               "tw_brick_yellow", "tw_stucco_grey"])
        else:
            s.wall = r.choice(["tw_brick_red", "tw_concrete", "tw_brick_brown", "tw_stucco_white"])
        s.roof = "tw_roof_flat" if area > 450 or r.random() < 0.35 else "tw_roof_slate"
        s.rooftype = "flat" if s.roof == "tw_roof_flat" else "pitched"
        s.parapet = s.rooftype == "flat"
        if s.wall.startswith("tw_stucco"):
            s.win = r.choice(["sash", "sash", "blinds", "small_b"])
        else:
            s.win = r.choice(["blinds", "sash", "small_a"])
        s.shop = central or b in ("retail", "supermarket")
    else:  # house
        villa = area > 170
        s.floors = (r.choice([2, 2, 3]) if villa else (1 if b == "bungalow" else 2))
        s.fh = 3.0 if villa else 2.7
        pick_ = r.random()
        if villa and dist_c < 1800 and town == "tw" and pick_ < 0.45:
            s.wall = r.choice(["tw_stucco_cream", "tw_stucco_white"])
        elif pick_ < 0.55:
            s.wall = "tw_brick_red"
        elif pick_ < 0.68:
            s.wall = "tw_brick_brown"
        elif pick_ < 0.8:
            s.wall = "tw_brick_red"
            s.upper = "tw_tilehang"
        elif pick_ < 0.9:
            s.wall = r.choice(["tw_stucco_white", "tw_brick_white"])
        else:
            s.wall = "tw_brick_yellow"
        s.roof = r.choice(["tw_roof_tiles", "tw_roof_tiles", "tw_roof_slate", "tw_roof_tiles_brown"])
        if s.wall.startswith("tw_stucco"):
            s.roof = "tw_roof_slate"
        s.rooftype = "pitched"
        if s.upper:
            s.win = "casement"
        elif s.wall.startswith("tw_stucco") or villa:
            s.win = "sash"
        else:
            s.win = r.choice(["curtain", "sash", "curtain", "small_a"])
        s.door = True
        s.chimneys = True
    # explicit OSM materials / roof shapes win over the guesses above
    bm = t.get("building:material", "")
    if bm in ("brick",):
        s.wall = "tw_brick_red" if s.wall not in ("tw_brick_red", "tw_brick_brown") else s.wall
    elif bm in ("stone", "sandstone"):
        s.wall = "tw_sandstone"
    elif bm in ("plaster", "render"):
        s.wall = "tw_stucco_cream" if town == "tw" else "tw_stucco_white"
    elif bm in ("concrete",):
        s.wall = "tw_concrete"
    elif bm in ("metal",):
        s.wall = "tw_cladding"
    elif bm in ("tiles", "tile_hung"):
        s.upper = "tw_tilehang"
    rm = t.get("roof:material", "")
    if rm in ("slate",):
        s.roof = "tw_roof_slate"
    elif rm in ("roof_tiles", "tile", "clay"):
        s.roof = "tw_roof_tiles"
    rs_ = t.get("roof:shape", "")
    if rs_ == "flat":
        s.rooftype, s.roof = "flat", "tw_roof_flat"
    elif rs_ in ("gabled", "hipped", "pyramidal", "half-hipped", "gambrel", "mansard"):
        if s.rooftype == "flat":
            s.roof = "tw_roof_slate"
        s.rooftype = "pitched"
    s.hip = {"hipped": True, "pyramidal": True, "half-hipped": True, "gabled": False}.get(rs_)
    if s.hip is None and lid and lid.get("hip") is not None:
        s.hip = lid["hip"]                     # measured from the LIDAR roof profile
    s.ridge_dir = None
    s.roof_h = None
    if lv:
        s.floors = max(1, int(round(lv)))
    s.wall_h = s.floors * s.fh + 0.3
    if h:
        s.wall_h = max(2.5, h * (0.75 if s.rooftype == "pitched" else 1.0))
        s.floors = max(1, int(s.wall_h / s.fh))
    # measured LIDAR heights beat both tags and guesses
    s.lidar = False
    if lid and lid.get("ok") and s.kind != "small":
        s.lidar = True
        if lid["flat"]:
            if not rs_:
                s.rooftype = "flat"
                s.roof = "tw_roof_flat"
                s.parapet = s.kind in ("commercial", "flats", "industrial")
            s.wall_h = max(2.4, lid["top"] - (0.0 if s.rooftype == "flat" else min(4.0, lid["top"] * 0.3)))
        else:
            if s.rooftype == "flat" and not rs_:
                s.rooftype = "pitched"
                s.parapet = False
                if s.roof == "tw_roof_flat":
                    s.roof = "tw_roof_slate" if s.kind != "industrial" else "tw_cladding"
            s.wall_h = max(2.4, lid["eave"])
            s.roof_h = max(0.8, lid["top"] - lid["eave"])
        s.ridge_dir = lid.get("ridge_dir")
        if not lv:
            s.floors = max(1, int((s.wall_h - 0.3) / s.fh + 0.35))
            if s.kind == "industrial":
                s.floors = 1
    elif lid and lid.get("ok") and s.kind == "small":
        s.wall_h = min(max(2.0, lid["top"]), 6.0)
    s.wall_h = min(s.wall_h, 90.0)
    return s


def wall_uv(dist, L, z0, z1, ws=3.0):
    return [(dist / ws, z0 / ws), ((dist + L) / ws, z0 / ws), ((dist + L) / ws, z1 / ws), (dist / ws, z1 / ws)]


def roof_face(mesh, mat, pts, eave_dir, rs=2.6):
    """Roof polygon with texture rows running parallel to its eave."""
    ex, ey = eave_dir
    L = math.hypot(ex, ey) or 1.0
    ex, ey = ex / L, ey / L
    nx, ny = -ey, ex
    uvs = [((x * ex + y * ey) / rs, (x * nx + y * ny) / rs * 1.25 + z / rs * 0.6) for x, y, z in pts]
    mesh.poly(mat, pts, uvs, (0, 0, 1))


def lidar_building(ring, G):
    """Measure a footprint against the LIDAR surface: eave / top heights above ground, flat or pitched,
    and which way the ridge runs (for 4-cornered footprints)."""
    win = raster_poly(ring)
    if not win:
        return None
    j0, i0, m = win
    if m.sum() < 2:
        return None
    me = ndimage.binary_erosion(m)
    m2 = me if me.sum() >= 3 else m
    sl = (slice(j0, j0 + m.shape[0]), slice(i0, i0 + m.shape[1]))
    lz = G["lz"][sl][m2]
    veg = G["veg"][sl][m2]
    ground = float(np.percentile(G["dtm"][sl][m], 10))
    rel = lz - ground
    if (veg >= 2).mean() > 0.5:
        return {"ok": False, "trees": True}
    top = float(np.percentile(rel, 95))
    low = float(np.percentile(rel, 15))
    if top < 2.0:
        return {"ok": False, "low": True, "top": top}
    flat = (top - low) < 1.0 or m2.sum() < 5
    res = {"ok": True, "top": top, "eave": max(2.0, low - 0.3) if not flat else top, "flat": flat}
    if not flat and len(ring) == 4:
        best = None
        for k in range(2):
            a = ring[k]
            b = ring[k + 1]
            c = ring[(k + 2) % 4]
            d = ring[(k + 3) % 4]
            m1 = ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2)
            m3 = ((d[0] + a[0]) / 2, (d[1] + a[1]) / 2)
            s = np.mean([bilinear(G["lz"], m3[0] + (m1[0] - m3[0]) * f, m3[1] + (m1[1] - m3[1]) * f)
                         for f in np.linspace(0.2, 0.8, 7)])
            if best is None or s > best[0]:
                L = math.hypot(m1[0] - m3[0], m1[1] - m3[1]) or 1.0
                best = (s, ((m1[0] - m3[0]) / L, (m1[1] - m3[1]) / L), m1, m3, L)
        res["ridge_dir"] = best[1]
        # hipped or gabled: along the ridge line a gable keeps its height to the end walls, a hip drops towards them
        _, _, m1, m3, L = best
        if L > 5.0:
            prof = [bilinear(G["lz"], m3[0] + (m1[0] - m3[0]) * f, m3[1] + (m1[1] - m3[1]) * f) - ground
                    for f in (0.1, 0.5, 0.9)]
            span = max(top - res["eave"], 0.5)
            drop = (prof[1] - (prof[0] + prof[2]) / 2) / span
            res["hip"] = True if drop > 0.45 else (False if drop < 0.2 else None)
    return res


def detect_buildings(G, exclude, woods):
    """Find roofs the LIDAR sees but OSM doesn't map: tall, smooth, low-vegetation blobs.

    Thresholds measured on this data set: mapped OSM buildings have median roof roughness 2.8 and vegetation
    signal 0.56, woodland 9.7 and 3.6. curv < 4.6 & veg < 1.8 keeps 97.5 % of mapped buildings and passes 6 % of
    individually mapped garden trees (v3's curv <= 3, veg <= 0.3 kept only 17 % of real buildings)."""
    from skimage import measure
    nds, veg, lz = G["nds"], G["veg"], G["lz"]
    P = np.pad(lz, 1, mode="edge")
    curv = np.abs(P[1:-1, 2:] + P[1:-1, :-2] - 2 * lz) + np.abs(P[2:, 1:-1] + P[:-2, 1:-1] - 2 * lz)
    cand = (nds > 2.8) & (veg <= 2) & ~exclude
    cand = ndimage.binary_opening(cand, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool))
    lab, n = ndimage.label(cand)
    objs = ndimage.find_objects(lab)
    out = []
    for k, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = lab[sl] == k
        npx = int(m.sum())
        if npx < 10 or npx > 1500:
            continue
        # roofs: low vegetation signal and moderate roughness (validated against mapped OSM buildings:
        # blobs passing these tests have the same size/height/shape statistics as real mapped roofs)
        cmed, vmean = float(np.median(curv[sl][m])), float(veg[sl][m].mean())
        if cmed >= 4.6 or vmean >= 1.8:
            continue
        if woods[sl][m].mean() > 0.5 and (cmed > 2.5 or vmean > 0.6):
            continue                           # in woodland only unmistakable roofs
        j0, i0 = sl[0].start, sl[1].start
        if CLIP is None and (i0 < 4 or j0 < 4 or sl[1].stop > TER_SIZE - 4 or sl[0].stop > TER_SIZE - 4):
            continue
        # minimum-area rectangle of the blob (pixel corners), else a traced outline
        jj, ii = np.nonzero(m)
        pts = np.concatenate([np.stack([ii + dx, jj + dy], 1) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)])
        from scipy.spatial import ConvexHull
        try:
            hull = pts[ConvexHull(pts).vertices]
        except Exception:
            continue
        best = None
        for q in range(len(hull)):
            a, b = hull[q], hull[(q + 1) % len(hull)]
            ex = b - a
            L = np.hypot(*ex)
            if L < 1e-6:
                continue
            ex = ex / L
            ey = np.array([-ex[1], ex[0]])
            u, v = hull @ ex, hull @ ey
            ar = (u.max() - u.min()) * (v.max() - v.min())
            if best is None or ar < best[0]:
                best = (ar, ex, ey, u.min(), u.max(), v.min(), v.max())
        ar, ex, ey, u0, u1, v0, v1 = best
        if ar / npx > 1.8:
            continue
        if ar / npx < 1.33:
            ring_px = [ex * u0 + ey * v0, ex * u1 + ey * v0, ex * u1 + ey * v1, ex * u0 + ey * v1]
        else:
            cont = measure.find_contours(np.pad(m, 1).astype(float), 0.5)
            if not cont:
                continue
            c = max(cont, key=len)
            c = measure.approximate_polygon(c, tolerance=0.7)
            ring_px = [np.array([q[1] - 1, q[0] - 1]) for q in c[:-1]]
            if len(ring_px) < 4:
                continue
        ring = [(TER_ORIGIN + (i0 + q[0]) * SQ, TER_ORIGIN + (j0 + q[1]) * SQ) for q in ring_px]
        ring = clean_ring(ring, 0.3)
        if len(ring) >= 3 and abs(signed_area(ring)) >= 30 and all(inb(x, y) for x, y in ring):
            out.append(ring)
    return out


def add_building(tiles, ring, t, key, hs, density, roads_idx, stats, lid=None):
    area = signed_area(ring)
    if area < 0:
        ring = ring[::-1]
        area = -area
    cx, cy = centroid(ring)
    st = choose_style(t, area, key, cx, cy, density_at(density, cx, cy), lid)
    r = random.Random(hsh(key) ^ 0x5bd1)
    meshC, ox, oy = tiles.get(cx, cy)
    meshV, _, _ = tiles.get(cx, cy, visual=True)
    zs = [hs(x, y) for x, y in ring]
    zmin, zmax = min(zs), max(zs)
    ground = zmin
    base = zmin - 1.2
    eave = max(ground + st.wall_h, zmax + 2.2)
    if st.lidar:
        eave = max(ground + st.wall_h, zmax + 1.8)
        stats["lidar_heights"] += 1
    P = [(x - ox, y - oy) for x, y in ring]
    n = len(P)
    roof_base = eave - 0.5 if st.parapet else eave
    # --- terraces / semis: split the block into houses (own brick tone, door, window bays, party-wall chimneys)
    units, ridge_axis = 1, None
    bt = t.get("building", "")
    if n == 4 and st.rooftype == "pitched" and st.kind == "house":
        e = [math.hypot(P[(i + 1) % 4][0] - P[i][0], P[(i + 1) % 4][1] - P[i][1]) for i in range(4)]
        longl, short = max(e[0] + e[2], e[1] + e[3]) / 2, min(e[0] + e[2], e[1] + e[3]) / 2
        if bt == "semidetached_house" and longl > 7:
            units = 2
        elif bt == "terrace" or (longl > 2.3 * short and longl > 11 and area < 600):
            units = max(2, int(round(longl / 5.2)))
        if units > 1:
            k0 = 0 if e[0] + e[2] >= e[1] + e[3] else 1
            ax_, ay_ = P[k0 + 1][0] - P[k0][0], P[k0 + 1][1] - P[k0][1]
            La = math.hypot(ax_, ay_) or 1.0
            ridge_axis = (ax_ / La, ay_ / La)
            st.ridge_dir = ridge_axis
            st.hip = False if units > 2 else st.hip
            st.chimneys = False                       # party-wall stacks instead
            stats["terrace_units"] += units
    palette = [st.wall] * 3 + ["tw_brick_brown", "tw_stucco_white", "tw_brick_yellow", "tw_stucco_cream", "tw_brick_red"]
    unit_mat = [palette[(hsh(key) + 7 * u * u + 3 * u) % len(palette)] if units > 1 else st.wall for u in range(units)]
    # --- walls
    dist = 0.0
    edges = []
    for i in range(n):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % n]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1e-3:
            continue
        nrm = ((y2 - y1) / L, -(x2 - x1) / L, 0.0)
        eg = max(zs[i], zs[(i + 1) % n])
        if units > 1 and abs((x2 - x1) / L * ridge_axis[0] + (y2 - y1) / L * ridge_axis[1]) > 0.9:
            # long side of a terrace: one wall panel per house
            fwd = ((x2 - x1) / L * ridge_axis[0] + (y2 - y1) / L * ridge_axis[1]) > 0
            for u in range(units):
                a_, b_ = u / units, (u + 1) / units
                q1 = (x1 + (x2 - x1) * a_, y1 + (y2 - y1) * a_)
                q2 = (x1 + (x2 - x1) * b_, y1 + (y2 - y1) * b_)
                mat = unit_mat[u if fwd else units - 1 - u]
                meshC.poly(mat, [(q1[0], q1[1], base), (q2[0], q2[1], base), (q2[0], q2[1], eave), (q1[0], q1[1], eave)],
                           wall_uv(dist + a_ * L, L / units, base, eave), nrm)
            edges.append((x1, y1, x2, y2, L, nrm, eg))
            dist += L
            continue
        if st.upper and eave - ground > 4.0:
            split = ground + st.fh + 0.2
            meshC.poly(st.wall, [(x1, y1, base), (x2, y2, base), (x2, y2, split), (x1, y1, split)], wall_uv(dist, L, base, split), nrm)
            meshC.poly(st.upper, [(x1, y1, split), (x2, y2, split), (x2, y2, eave), (x1, y1, eave)], wall_uv(dist, L, split, eave, 2.4), nrm)
        else:
            meshC.poly(st.wall, [(x1, y1, base), (x2, y2, base), (x2, y2, eave), (x1, y1, eave)], wall_uv(dist, L, base, eave), nrm)
        edges.append((x1, y1, x2, y2, L, nrm, eg))
        dist += L
    # --- roof
    ridge_pts = []
    rt = st.rooftype
    roof_top = roof_base
    if rt == "pitched":
        slope = 0.75 if st.kind != "church" else 1.1
        done = False
        if n == 4 and area < 900:
            p = P[:]
            e = [math.hypot(p[(i + 1) % 4][0] - p[i][0], p[(i + 1) % 4][1] - p[i][1]) for i in range(4)]
            if st.ridge_dir is not None:
                # the ridge runs parallel to p0->p1: rotate so that edge lines up with what the LIDAR saw
                def align(k):
                    a, b = p[k], p[k + 1]
                    L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
                    return abs((b[0] - a[0]) / L * st.ridge_dir[0] + (b[1] - a[1]) / L * st.ridge_dir[1])
                if align(1) > align(0):
                    p = p[1:] + p[:1]
            elif e[0] + e[2] < e[1] + e[3]:
                p = p[1:] + p[:1]
            short = min(math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]), math.hypot(p[0][0] - p[3][0], p[0][1] - p[3][1]))
            longl = min(math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), math.hypot(p[3][0] - p[2][0], p[3][1] - p[2][1]))
            rh = min(short * 0.5 * slope, 5.5)
            if st.roof_h:
                rh = min(st.roof_h, short * 0.85, 9.0)
            m1 = ((p[1][0] + p[2][0]) / 2, (p[1][1] + p[2][1]) / 2)
            m3 = ((p[3][0] + p[0][0]) / 2, (p[3][1] + p[0][1]) / 2)
            hip = (r.random() < 0.45 or st.kind == "commercial") and longl > short * 1.05
            if st.hip is not None:
                hip = st.hip and longl > short * 0.6
            if hip:
                ins = min(short / 2, longl * 0.45)
                dx, dy = m1[0] - m3[0], m1[1] - m3[1]
                Lr = math.hypot(dx, dy) or 1.0
                dx, dy = dx / Lr, dy / Lr
                m1 = (m1[0] - dx * ins, m1[1] - dy * ins)
                m3 = (m3[0] + dx * ins, m3[1] + dy * ins)
            M1 = (m1[0], m1[1], roof_base + rh)
            M3 = (m3[0], m3[1], roof_base + rh)
            Qp = [(q[0], q[1], roof_base) for q in p]
            roof_face(meshC, st.roof, [Qp[0], Qp[1], M1, M3], (Qp[1][0] - Qp[0][0], Qp[1][1] - Qp[0][1]))
            roof_face(meshC, st.roof, [Qp[2], Qp[3], M3, M1], (Qp[3][0] - Qp[2][0], Qp[3][1] - Qp[2][1]))
            for a, b, m in ((Qp[1], Qp[2], M1), (Qp[3], Qp[0], M3)):
                if hip:
                    roof_face(meshC, st.roof, [a, b, m], (b[0] - a[0], b[1] - a[1]))
                else:
                    L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
                    nrm = ((b[1] - a[1]) / L, -(b[0] - a[0]) / L, 0.0)
                    meshC.poly(st.upper or st.wall, [a, b, m], [(0, a[2] / 3), (L / 3, a[2] / 3), (L / 6, m[2] / 3)], nrm)
            ridge_pts = [M1, M3]
            roof_top = roof_base + rh
            done = True
            if units > 1:
                # stacks on the party walls (plus the two end walls)
                rx_, ry_ = M1[0] - M3[0], M1[1] - M3[1]
                Lr_ = math.hypot(rx_, ry_) or 1.0
                full = ((p[1][0] + p[2][0]) / 2 - (p[3][0] + p[0][0]) / 2, (p[1][1] + p[2][1]) / 2 - (p[3][1] + p[0][1]) / 2)
                Lf = math.hypot(*full) or 1.0
                for u in range(0 if not hip else 1, units + (1 if not hip else 0)):
                    f_ = u / units
                    qx = (p[3][0] + p[0][0]) / 2 + full[0] * f_
                    qy = (p[3][1] + p[0][1]) / 2 + full[1] * f_
                    qx += (-full[0] / Lf * 0.35 if u == units else (full[0] / Lf * 0.35 if u == 0 else 0))
                    qy += (-full[1] / Lf * 0.35 if u == units else (full[1] / Lf * 0.35 if u == 0 else 0))
                    meshC.box(unit_mat[min(u, units - 1)] if not unit_mat[0].startswith("tw_stucco") else "tw_brick_red",
                              qx, qy, roof_base, roof_base + rh + 0.9, 0.35, 0.55, math.atan2(ry_, rx_))
                    stats["chimneys"] += 1
        if not done:
            minw = math.sqrt(area) * 0.5
            for d in (min(4.0, minw * 0.45), min(2.5, minw * 0.3), 1.2):
                inner = inset_polygon(P, d) if n <= 40 else None
                if inner:
                    rh = d * slope
                    if st.roof_h:
                        rh = min(st.roof_h, d * 1.4)
                    for i in range(n):
                        a, b = P[i], P[(i + 1) % n]
                        c, e2 = inner[(i + 1) % n], inner[i]
                        roof_face(meshC, st.roof, [(a[0], a[1], roof_base), (b[0], b[1], roof_base),
                                                   (c[0], c[1], roof_base + rh), (e2[0], e2[1], roof_base + rh)],
                                  (b[0] - a[0], b[1] - a[1]))
                    meshC.indexed(st.roof, [(q[0], q[1], roof_base + rh) for q in inner],
                                  [(q[0] / 2.6, q[1] / 2.6) for q in inner], earclip(inner), (0, 0, 1))
                    ridge_pts = [(q[0], q[1], roof_base + rh) for q in inner]
                    roof_top = roof_base + rh
                    done = True
                    break
            if not done:
                rt = "flat"
    if rt == "flat":
        meshC.indexed("tw_roof_flat", [(q[0], q[1], roof_base) for q in P], [(q[0] / 3, q[1] / 3) for q in P],
                      earclip(P), (0, 0, 1))
    # --- chimneys
    if st.chimneys and ridge_pts and area < 320:
        cands = ridge_pts if len(ridge_pts) == 2 else [ridge_pts[0]]
        for k, (qx, qy, qz) in enumerate(cands):
            if k > 0 and r.random() < 0.4:
                continue
            ang = 0.0
            if len(ridge_pts) == 2:
                ox2, oy2, _ = ridge_pts[1 - k]
                dx, dy = ox2 - qx, oy2 - qy
                Lr = math.hypot(dx, dy) or 1.0
                qx, qy = qx + dx / Lr * 0.7, qy + dy / Lr * 0.7
                ang = math.atan2(dy, dx)
            meshC.box(st.wall if st.wall != "tw_cladding" else "tw_brick_red", qx, qy, roof_base, qz + 1.0, 0.45, 0.3, ang)
            stats["chimneys"] += 1
    # --- church tower + spire
    if st.tower:
        far = max(range(n), key=lambda i: math.hypot(P[i][0] - (cx - ox), P[i][1] - (cy - oy)))
        tx_, ty_ = P[far]
        dx, dy = (cx - ox) - tx_, (cy - oy) - ty_
        Ld = math.hypot(dx, dy) or 1.0
        ts = min(max(math.sqrt(area) * 0.22, 3.5), 6.5)
        tcx, tcy = tx_ + dx / Ld * ts * 0.9, ty_ + dy / Ld * ts * 0.9
        ang = math.atan2(P[(far + 1) % n][1] - ty_, P[(far + 1) % n][0] - tx_)
        ttop = roof_top + r.uniform(6, 12)
        meshC.box(st.wall, tcx, tcy, base, ttop, ts / 2, ts / 2, ang)
        if r.random() < 0.6:
            c, sn = math.cos(ang), math.sin(ang)
            h2 = ts / 2
            cs = [(tcx + c * a - sn * b, tcy + sn * a + c * b) for a, b in ((-h2, -h2), (h2, -h2), (h2, h2), (-h2, h2))]
            apex = (tcx, tcy, ttop + ts * r.uniform(2.0, 3.2))
            for i in range(4):
                a, b = cs[i], cs[(i + 1) % 4]
                roof_face(meshC, "tw_roof_slate", [(a[0], a[1], ttop), (b[0], b[1], ttop), apex], (b[0] - a[0], b[1] - a[1]))
        stats["churches"] += 1
    # --- windows / doors / shopfronts (visual-only mesh)
    if st.win is None:
        return
    front, best = None, 1e9
    for k, (x1, y1, x2, y2, L, nrm, eg) in enumerate(edges):
        if L < 2.5:
            continue
        d, s = roads_idx.nearest((x1 + x2) / 2 + ox + nrm[0] * 6, (y1 + y2) / 2 + oy + nrm[1] * 6)
        if s is not None and d < best:
            best, front = d, k
    if best > 18:
        front = None
    for k, (x1, y1, x2, y2, L, nrm, eg) in enumerate(edges):
        if L < 2.2:
            continue
        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        fx, fy = nrm[0] * 0.05, nrm[1] * 0.05
        top_limit = eave - (0.3 if st.parapet else 0.6)

        def quad(mat, s0, s1, z0, z1, uv):
            a = (x1 + dx * s0 + fx, y1 + dy * s0 + fy)
            b = (x1 + dx * s1 + fx, y1 + dy * s1 + fy)
            meshV.poly(mat, [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)], uv, nrm)
            stats["windows"] += 1
        if st.win == "ind":
            if L > 6:
                z0 = eg + max(2.5, (eave - eg) * 0.55)
                z1 = min(z0 + 1.6, top_limit)
                if z1 > z0 + 0.5:
                    nseg = max(1, int(L / 5.5))
                    for j in range(nseg):
                        quad("tw_ind_windows", j * L / nseg + 0.4, (j + 1) * L / nseg - 0.4, z0, z1,
                             [(0, 0.5), (1, 0.5), (1, 1), (0, 1)])
            continue
        shopfront = st.shop and k == front and L > 4
        spacing = {"commercial": 3.2, "flats": 3.2, "church": 4.5}.get(st.kind, 2.9)
        nwin = max(1, int(L / spacing))
        terrace_front = units > 1 and abs(dx * ridge_axis[0] + dy * ridge_axis[1]) > 0.9
        if terrace_front:
            nwin = units * 2                      # each house: door + window bay below, two windows above
        ww = {"sash": 1.05, "curtain": 1.1, "casement": 1.1, "blinds": 1.3, "small_a": 1.3, "small_b": 1.3,
              "narrow": 0.9}.get(st.win, 1.1)
        wh = {"sash": 1.9, "curtain": 1.6, "casement": 1.35, "blinds": 1.8, "small_a": 1.25, "small_b": 1.25,
              "narrow": 3.2}.get(st.win, 1.5)
        if st.kind == "house":
            wh = min(wh, st.fh - 1.1)
        uvw = atlas_uv(st.win)
        for f in range(st.floors):
            fz = eg + f * st.fh
            if f == 0 and shopfront:
                sw = 1.9
                nsh = max(1, int((L - 0.6) / sw))
                span = nsh * sw
                s0_ = (L - span) / 2
                for j in range(nsh):
                    a0 = s0_ + j * sw + 0.05
                    quad("tw_windows", a0, a0 + sw - 0.1, fz + 0.35, fz + 2.65, atlas_uv("door" if j == nsh // 2 else "shop"))
                fascia = ["tw_fascia_green", "tw_fascia_navy", "tw_fascia_red", "tw_fascia_black", "tw_fascia_cream"][hsh(key) % 5]
                quad(fascia, s0_ - 0.1, s0_ + span + 0.1, fz + 2.75, fz + 3.25, [(0, 0), (1, 0), (1, 1), (0, 1)])
                stats["shopfronts"] += 1
                continue
            z0 = fz + (0.9 if st.kind != "church" else 2.0)
            z1 = z0 + wh
            if z1 > top_limit:
                break
            for j in range(nwin):
                sc = (j + 0.5) * L / nwin
                if terrace_front and f == 0 and k == front and j % 2 == (0 if (j // 2) % 2 == 0 else 1):
                    quad("tw_windows", sc - 0.5, sc + 0.5, fz + 0.02, fz + 2.1, atlas_uv("door"))
                    stats["doors"] += 1
                    continue
                if st.door and not terrace_front and f == 0 and k == front and j == nwin // 2:
                    quad("tw_windows", sc - 0.5, sc + 0.5, fz + 0.02, fz + 2.1, atlas_uv("door"))
                    stats["doors"] += 1
                    continue
                if sc - ww / 2 < 0.3 or sc + ww / 2 > L - 0.3:
                    continue
                quad("tw_windows", sc - ww / 2, sc + ww / 2, z0, z1, uvw)


# ----------------------------------------------------------------------------- strips (pavements, hedges, walls)
def strip_mesh(tiles, pts, z_of, inner, outer, z_top_rel, mat_top, mat_side, skirt=0.4, top_scale=2.0,
               caps=True, uv_side_scale=2.0):
    """Extrude a band between lateral offsets inner..outer (left of travel = positive) along pts."""
    if len(pts) < 2:
        return
    ns = normals(pts)
    mid = pts[len(pts) // 2]
    mesh, ox, oy = tiles.get(mid[0], mid[1])
    I, O, ZB = [], [], []
    for k, ((x, y), (nx, ny)) in enumerate(zip(pts, ns)):
        I.append((x + nx * inner - ox, y + ny * inner - oy))
        O.append((x + nx * outer - ox, y + ny * outer - oy))
        ZB.append(z_of[k] if isinstance(z_of, (list, tuple)) else z_of(x, y))
    sgn = 1 if outer > inner else -1
    s = 0.0
    for k in range(len(pts) - 1):
        L = math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
        zt0, zt1 = ZB[k] + z_top_rel, ZB[k + 1] + z_top_rel
        sk0, sk1 = (skirt[k], skirt[k + 1]) if isinstance(skirt, (list, tuple)) else (skirt, skirt)
        zb0, zb1 = ZB[k] - sk0, ZB[k + 1] - sk1
        a, b, c, d = I[k], I[k + 1], O[k + 1], O[k]
        mesh.poly(mat_top, [(a[0], a[1], zt0), (b[0], b[1], zt1), (c[0], c[1], zt1), (d[0], d[1], zt0)],
                  [(q[0] / top_scale, q[1] / top_scale) for q in (a, b, c, d)], (0, 0, 1))
        u0, u1 = s / uv_side_scale, (s + L) / uv_side_scale
        nx, ny = ns[k]
        side_uv = [(u0, zb0 / uv_side_scale), (u1, zb1 / uv_side_scale), (u1, zt1 / uv_side_scale), (u0, zt0 / uv_side_scale)]
        mesh.poly(mat_side, [(a[0], a[1], zb0), (b[0], b[1], zb1), (b[0], b[1], zt1), (a[0], a[1], zt0)], side_uv,
                  (-nx * sgn, -ny * sgn, 0))
        mesh.poly(mat_side, [(d[0], d[1], zb0), (c[0], c[1], zb1), (c[0], c[1], zt1), (d[0], d[1], zt0)], side_uv,
                  (nx * sgn, ny * sgn, 0))
        s += L
    if caps:
        for k in (0, len(pts) - 1):
            a, d = I[k], O[k]
            j = 1 if k == 0 else k - 1
            tx, ty = pts[k][0] - pts[j][0], pts[k][1] - pts[j][1]
            skk = skirt[k] if isinstance(skirt, (list, tuple)) else skirt
            mesh.poly(mat_side, [(a[0], a[1], ZB[k] - skk), (d[0], d[1], ZB[k] - skk), (d[0], d[1], ZB[k] + z_top_rel),
                                 (a[0], a[1], ZB[k] + z_top_rel)], [(0, 0), (1, 0), (1, 0.5), (0, 0.5)], (tx, ty, 0))


# ----------------------------------------------------------------------------- vegetation
class Forest:
    def __init__(self):
        self.inst = defaultdict(list)

    def add(self, typ, x, y, z, scale, rng=None, rot=None):
        if rot is None:
            yaw = (rng or random).uniform(0, 2 * math.pi)
            c, s = math.cos(yaw), math.sin(yaw)
            rot = [c, -s, 0, s, c, 0, 0, 0, 1]
        self.inst[typ].append({"ctxid": 0, "pos": [rnd(x), rnd(y), rnd(z)],
                               "rotationMatrix": [rnd(v, 5) for v in rot], "scale": rnd(scale, 3), "type": typ})

    def count(self):
        return sum(len(v) for v in self.inst.values())


TREE_SETS = {
    "wood": [("tw_tree_oak_forest_a", 3), ("tw_tree_oak_forest_b", 3), ("tw_tree_beech_forest_a", 3),
             ("tw_tree_beech_forest_b", 3), ("tw_tree_aspen_forest_a", 1), ("tw_tree_aspen_forest_b", 1),
             ("tw_tree_oak_large_a", 1), ("tw_tree_beech_large_b", 1), ("tw_tree_beech_small_c", 1)],
    "under": [("tw_tree_beech_bush_b", 2), ("tw_tree_beech_bush_c", 2), ("tw_tree_oak_bush_a", 2),
              ("tw_tree_oak_bush_b", 1), ("tw_tree_aspen_bush_a", 1)],
    "park": [("tw_tree_oak_large_a", 3), ("tw_tree_oak_large_b", 2), ("tw_tree_oak_large_c", 2),
             ("tw_tree_beech_large_b", 2), ("tw_tree_beech_large_c", 2), ("tw_tree_aspen_large_a", 1),
             ("tw_tree_aspen_large_b", 1)],
    "garden": [("tw_tree_beech_small_b", 2), ("tw_tree_beech_small_c", 2), ("tw_tree_beech_small_d", 2),
               ("tw_tree_aspen_small_a", 2), ("tw_tree_aspen_small_b", 2), ("tw_tree_aspen_small_c", 1),
               ("tw_tree_oak_sml_b", 2), ("tw_tree_beech_bush_d", 2), ("tw_tree_oak_bush_c", 2),
               ("tw_tree_beech_bush_b", 1)],
    "street": [("tw_tree_aspen_large_a", 2), ("tw_tree_beech_small_b", 2), ("tw_tree_oak_sml_b", 2),
               ("tw_tree_beech_small_d", 1), ("tw_tree_aspen_small_c", 1)],
    "hedgerow": [("tw_tree_oak_large_a", 2), ("tw_tree_oak_large_c", 2), ("tw_tree_beech_large_c", 1),
                 ("tw_tree_oak_sml_b", 1)],
}


TREE_DIMS = json.load(open(os.path.join(VENDOR, "tree_heights.json")))
TREE_POOLS = {
    "wood": ["tw_tree_oak_forest_a", "tw_tree_oak_forest_b", "tw_tree_beech_forest_a", "tw_tree_beech_forest_b",
             "tw_tree_aspen_forest_a", "tw_tree_aspen_forest_b", "tw_tree_beech_small_b", "tw_tree_beech_small_c",
             "tw_tree_oak_sml_b", "tw_tree_aspen_small_c", "tw_tree_beech_bush_d", "tw_tree_oak_bush_b"],
    "open": ["tw_tree_oak_large_a", "tw_tree_oak_large_b", "tw_tree_oak_large_c", "tw_tree_beech_large_b",
             "tw_tree_beech_large_c", "tw_tree_aspen_large_a", "tw_tree_aspen_large_b", "tw_tree_beech_small_b",
             "tw_tree_beech_small_c", "tw_tree_beech_small_d", "tw_tree_oak_sml_a", "tw_tree_oak_sml_b",
             "tw_tree_aspen_small_a", "tw_tree_aspen_small_b", "tw_tree_aspen_small_c", "tw_tree_beech_bush_d",
             "tw_tree_oak_bush_b", "tw_tree_oak_bush_c"],
}


def tree_for_height(rng, pool, h, crown=None):
    """Pick a model and scale so the instance is as tall as the LIDAR canopy says."""
    good = []
    for n in TREE_POOLS[pool]:
        mh = TREE_DIMS[n]["h"]
        s = h / mh
        if 0.75 <= s <= 1.3:
            wgt = 1.0
            if crown is not None:
                wgt /= 1.0 + abs(TREE_DIMS[n]["w"] * s - crown) / 4.0
            good.append((n, s, wgt))
    if good:
        r = rng.uniform(0, sum(w for _, _, w in good))
        for n, s, w in good:
            r -= w
            if r <= 0:
                return n, s
        return good[-1][0], good[-1][1]
    n = min(TREE_POOLS[pool], key=lambda n: abs(math.log(h / TREE_DIMS[n]["h"])))
    return n, min(max(h / TREE_DIMS[n]["h"], 0.5), 1.7)


def detect_trees(G, blocked, wood_px):
    """Individual tree tops from the canopy height model (first return minus bare earth):
    local maxima, with a wider search window in woodland and for taller trees."""
    chm = G["chm"].copy()
    rs = np.random.RandomState(7)
    chm += rs.uniform(0, 0.01, chm.shape).astype(np.float32)        # break ties on plateaus
    sm = ndimage.uniform_filter(chm, 3)
    is_tree = (chm > 3.0) & (G["veg"] >= 1) & ~blocked
    tops = np.zeros(chm.shape, bool)
    for size, cond in ((5, (sm < 9) & ~wood_px), (7, ((sm >= 9) & ~wood_px) | (wood_px & (sm < 14))),
                       (9, wood_px & (sm >= 14))):
        mf = ndimage.maximum_filter(chm, size=size)
        tops |= is_tree & cond & (chm >= mf)
    jj, ii = np.nonzero(tops)
    h = chm[jj, ii]
    # crown width: extent of canopy above half the tree height along the 4 axes (capped at 8 px)
    crown = np.full(len(jj), 3.0)
    for k in range(len(jj)):
        if k % 4:
            continue
        j, i, hh = jj[k], ii[k], h[k]
        span = 0
        for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s = 0
            while s < 8:
                j2, i2 = j + dj * (s + 1), i + di * (s + 1)
                if not (0 <= j2 < TER_SIZE and 0 <= i2 < TER_SIZE) or chm[j2, i2] < hh * 0.5:
                    break
                s += 1
            span += s
        crown[k] = (span / 2.0 + 1) * SQ
    return jj, ii, h, crown


def pick(rng, setname):
    lst = TREE_SETS[setname]
    r = rng.uniform(0, sum(w for _, w in lst))
    for n, w in lst:
        r -= w
        if r <= 0:
            return n
    return lst[-1][0]


# ----------------------------------------------------------------------------- output helpers
def write_items(path, objs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for o in objs:
            f.write(json.dumps(o, separators=(",", ":")) + "\n")


def write_json(path, obj, indent=2):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)


def write_png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[j].astype(np.uint8).tobytes() for j in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# ----------------------------------------------------------------------------- main
LANDUSE = {
    ("landuse", "forest"): L_FOREST, ("natural", "wood"): L_FOREST, ("natural", "scrub"): L_FOREST,
    ("natural", "heath"): L_FIELD, ("natural", "grassland"): L_FIELD,
    ("landuse", "industrial"): L_CONCRETE, ("landuse", "retail"): L_CONCRETE,
    ("landuse", "commercial"): L_CONCRETE, ("landuse", "railway"): L_GRAVEL,
    ("landuse", "construction"): L_MUD, ("landuse", "brownfield"): L_MUD, ("landuse", "quarry"): L_GRAVEL,
    ("landuse", "farmyard"): L_MUD, ("landuse", "allotments"): L_MUD,
    ("landuse", "farmland"): L_FIELD, ("landuse", "meadow"): L_FIELD, ("landuse", "orchard"): L_FIELD,
    ("leisure", "golf_course"): L_FIELD, ("leisure", "common"): L_FIELD,
    ("amenity", "parking"): L_ASPHALT,
}
PARKISH = {("leisure", "park"), ("leisure", "common"), ("leisure", "recreation_ground"), ("landuse", "cemetery"),
           ("leisure", "golf_course"), ("landuse", "recreation_ground"), ("landuse", "village_green"),
           ("landuse", "grass")}
HEDGED = {("landuse", "farmland"), ("landuse", "meadow"), ("landuse", "orchard")}

SPAWNS = [
    ("spawn_default", "Sevenoaks High Street", 51.2720, 0.1905),
    ("spawn_sevenoaks_station", "Sevenoaks station (London Road)", 51.2765, 0.1825),
    ("spawn_riverhead", "Riverhead (A25)", 51.2835, 0.1705),
    ("spawn_bat_and_ball", "Bat & Ball (A25 Seal Road)", 51.2880, 0.1965),
    ("spawn_dunton_green", "Dunton Green (A224)", 51.2960, 0.1720),
    ("spawn_seal", "Seal (A25)", 51.2920, 0.2280),
    ("spawn_kemsing", "Kemsing", 51.2975, 0.2440),
    ("spawn_otford", "Otford", 51.3125, 0.1890),
    ("spawn_weald", "Sevenoaks Weald", 51.2390, 0.1890),
    ("spawn_a225", "Tonbridge Road (A225) near Knole", 51.2620, 0.1990),
    ("spawn_hildenborough_village", "Hildenborough (B245)", 51.2160, 0.2400),
    ("spawn_tonbridge", "Tonbridge High Street", 51.1965, 0.2742),
    ("spawn_tonbridge_station", "Tonbridge station (Quarry Hill Road)", 51.1915, 0.2715),
    ("spawn_tonbridge_castle", "Tonbridge Castle / Bordyke", 51.1975, 0.2760),
    ("spawn_hildenborough", "London Road towards Hildenborough", 51.2060, 0.2560),
    ("spawn_vale_rise", "Vale Road / Cannon Lane industrial", 51.1950, 0.2880),
    ("spawn_a21_tonbridge", "A21 Tonbridge bypass", 51.1820, 0.2990),
]


def main():
    t0 = time.time()
    if os.path.exists(BUILD):
        shutil.rmtree(BUILD)
    L = os.path.join(BUILD, "levels", LEVEL)
    MG = os.path.join(L, "main", "MissionGroup")
    SH = os.path.join(L, "art", "shapes", "generated")
    os.makedirs(SH, exist_ok=True)
    vend = json.load(open(os.path.join(VENDOR, "trees.json")))
    rng = random.Random(1234)
    stats = defaultdict(int)

    global SHIFT
    print("lidar: loading grids...")
    G = load_grids()
    pp = os.path.join(GRIDS, "parcels.json")
    parcels = json.load(open(pp)) if os.path.exists(pp) else []
    if CLIP is not None:
        parcels = [r for r in parcels if any(CLIP[0] <= x <= CLIP[2] and CLIP[1] <= y <= CLIP[3] for x, y in r)]

    def parse_buildings():
        out = []
        for el in load("buildings"):
            t = el.get("tags", {})
            if t.get("building") in ("roof", "no", "ruins", "construction", "demolished") or t.get("location") == "underground":
                continue
            for ring in outer_rings(el):
                ring = clean_ring(ring)
                if len(ring) < 3 or not all(inb(x, y) for x, y in ring):
                    continue
                a = abs(signed_area(ring))
                if 6.0 <= a <= 80000:
                    out.append((ring, t, f"{el['type']}{el['id']}"))
        return out

    # ---- register OSM against the LIDAR: slide the building footprints over the LIDAR roofs
    print("registration: OSM footprints vs LIDAR roofs...")
    brings = parse_buildings()
    osm_b = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    for ring, _, _ in brings:
        fill_polygon(osm_b, ring, True)
    roofs = (G["nds"] > 2.5) & (G["veg"] <= 1)
    sc = np.zeros((7, 7))
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            sc[dy + 3, dx + 3] = np.count_nonzero(osm_b & np.roll(roofs, (-dy, -dx), axis=(0, 1)))
    by, bx = np.unravel_index(np.argmax(sc), sc.shape)

    def parab(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d
    fx = parab(sc[by, bx - 1], sc[by, bx], sc[by, bx + 1]) if 0 < bx < 6 else 0.0
    fy = parab(sc[by - 1, bx], sc[by, bx], sc[by + 1, bx]) if 0 < by < 6 else 0.0
    SHIFT = ((bx - 3 + fx) * SQ, (by - 3 + fy) * SQ)
    hit0 = sc[3, 3] / max(osm_b.sum(), 1)
    print(f"  OSM->LIDAR shift {SHIFT[0]:+.2f} m E, {SHIFT[1]:+.2f} m N "
          f"(roof overlap {hit0*100:.1f}% -> {sc[by, bx]/max(osm_b.sum(),1)*100:.1f}%)")
    stats["registration_dx_cm"] = round(SHIFT[0] * 100)
    stats["registration_dy_cm"] = round(SHIFT[1] * 100)
    del osm_b
    _LOADED.clear()
    CENTRES[:] = [(*proj(a, b), r, k) for a, b, r, k in CENTRES_LL]

    # ---- buildings first: their density decides what counts as "urban"
    print("buildings: parse...")
    brings = parse_buildings()
    density = density_grid(brings)
    print(f"  {len(brings)} building footprints")

    print("roads: parse...")
    pieces, nodepos = build_pieces(density)
    streetscape.densify_pieces(pieces, 3.0)        # one smooth centreline shared by decals, markings, kerbs
    # carriageway widths (and centreline corrections) measured from LIDAR (road_widths.py): kerb-to-kerb channel
    # positions; bare-earth model first, last-return surface where the DTM had smoothed the kerb away
    rw = {}
    for fn_, wgt in (("rw_lz25.json", 1.0), ("road_widths.json", 2.0)):
        pth = os.path.join(GRIDS, fn_)
        if os.path.exists(pth):
            for k_, (wd_, sh_) in json.load(open(pth)).items():
                if k_ in rw:
                    a_ = rw[k_]
                    rw[k_] = ((a_[0] * a_[2] + wd_ * wgt) / (a_[2] + wgt), (a_[1] * a_[2] + sh_ * wgt) / (a_[2] + wgt), a_[2] + wgt)
                else:
                    rw[k_] = (wd_, sh_, wgt)
    # public corridor between the Land Registry parcels either side (corridor_widths.py): on town streets the LIDAR
    # kerb is often lost under parked cars, which made terraced streets ~2-3 m too narrow (aerial audit 2026-12)
    clj = os.path.join(HERE, "data", "centreline_offsets.json")
    cl_off = {e["way"]: e["shift"] for e in json.load(open(clj))} if os.path.exists(clj) else {}
    cwj = os.path.join(GRIDS, "corridor_widths.json")
    corr = json.load(open(cwj)) if os.path.exists(cwj) else {}
    for p in pieces:
        if p.tags.get("width") or not p.drivable:
            continue
        m_ = rw.get(str(p.way))
        wd_, sh_ = (m_[0], m_[1] * p.way_sign) if m_ else (None, 0.0)
        if wd_ is not None and 0.72 * p.width <= wd_ <= 1.45 * p.width:
            p.width = wd_
            stats["widths_from_lidar"] += 1
        if p.way in cl_off:                                   # hand-checked OSM centreline errors
            sh_ = cl_off[p.way] * p.way_sign
            stats["centrelines_hand_corrected"] += 1
        c_ = corr.get(str(p.way))
        if c_ and p.urban and p.rank <= 5 and not p.oneway and c_[2] >= 0.7 and 8.0 <= c_[0] <= 14.5:
            cw_ = min(max(c_[0] - 2 * 2.0, 5.0), 10.5)          # minus a 2 m footway each side
            if p.width < cw_ - 0.8:
                p.width = cw_
                sh_ = max(-1.5, min(1.5, c_[1] * p.way_sign))
                stats["widths_from_parcels"] += 1
        if abs(sh_) > 0.2:
            L_ = polyline_len(p.pts)
            ns_ = normals(p.pts)
            acc_, new_ = 0.0, []
            for k_, (q_, n_) in enumerate(zip(p.pts, ns_)):
                if k_:
                    acc_ += math.dist(p.pts[k_ - 1], q_)
                f_ = max(0.0, min(1.0, acc_ / 12.0, (L_ - acc_) / 12.0))
                new_.append((q_[0] + n_[0] * sh_ * f_, q_[1] + n_[1] * sh_ * f_))
            p.pts = new_
            stats["centrelines_corrected"] += 1
    mly = uk_road.load_mapillary(os.path.join(GRIDS, "mapillary.json"), proj, inb)
    print(f"  {len(mly)} Mapillary features (signs / markings seen in street-level imagery)")
    mref = uk_road.refine_mapillary(os.path.join(GRIDS, "mapillary_detail.json"), mly, pieces, proj, inb, stats)
    if mref is not None:
        print(f"  Mapillary denoised: {len(mref)} kept; dropped " + ", ".join(
            f"{k[13:]} {v}" for k, v in sorted(stats.items()) if k.startswith("mly_dropped_")))
    uk_road.resolve_speeds(pieces, mref if mref is not None else mly, speed_limit, stats)
    # bollards / gates mapped ON a road (modal filters, farm gates): physical barrier, so keep the AI off that piece
    bar_nodes = {e["id"] for e in load("points") if e.get("tags", {}).get("barrier") in walkways.BARRIERS}
    for p in pieces:
        if p.drivable and bar_nodes.intersection(n for n in p.nids if n is not None):
            p.driv = 0.0
            stats["roads_closed_by_barrier"] += 1
    print(f"  speed limits: {stats['speed_limits_from_mapillary']} pieces corrected from photographed signs")
    carriage = SegIndex()
    for p in pieces:
        if p.hw != "pedestrian":
            for (ax, ay), (bx, by) in zip(p.pts, p.pts[1:]):
                carriage.add(ax, ay, bx, by, p.width / 2, p.idx)

    # ---- landuse + water polygons
    lu_items, parks, hedged_edges, water_polys, parking_rings = [], [], {}, [], []
    for el in load("landuse"):
        t = el.get("tags", {})
        val = next((m for (k, v), m in LANDUSE.items() if t.get(k) == v), None)
        for ring in outer_rings(el):
            if not any(inb(x, y) for x, y in ring):
                continue
            if t.get("amenity") == "parking" and t.get("parking") not in ("multi-storey", "underground", "rooftop")                     and t.get("access") not in ("no",):
                parking_rings.append(ring)
            if val is not None:
                lu_items.append((abs(signed_area(ring)), ring, val))
            if any(t.get(k) == v for k, v in PARKISH):
                parks.append(ring)
            if any(t.get(k) == v for k, v in HEDGED):
                for i in range(len(ring)):
                    a, b = ring[i], ring[(i + 1) % len(ring)]
                    ka, kb = (round(a[0], 1), round(a[1], 1)), (round(b[0], 1), round(b[1], 1))
                    hedged_edges[(min(ka, kb), max(ka, kb))] = (a, b)
    river_polys, river_lines = [], []
    for el in load("water"):
        t = el.get("tags", {})
        if el["type"] == "way" and t.get("waterway") in ("river", "canal"):
            if t.get("tunnel") not in ("yes", "culvert"):
                pts = [q for q in way_pts(el) if inb(*q)]
                if len(pts) >= 2:
                    river_lines.append(pts)
        elif t.get("waterway") == "riverbank" or (t.get("natural") == "water" and t.get("water") in ("river", "canal", "lock", "oxbow")):
            holes = outer_rings(el, "inner")
            for ring in outer_rings(el):
                ring = clean_ring(ring)
                if len(ring) >= 3 and any(inb(x, y) for x, y in ring):
                    river_polys.append((ring, holes))
        elif (t.get("natural") == "water" or t.get("landuse") in ("reservoir", "basin")) and \
                t.get("water") not in ("stream", "ditch", "drain", "wastewater"):
            for ring in outer_rings(el):
                ring = clean_ring(ring)
                if len(ring) >= 3 and all(inb(x, y, LIMIT - 50) for x, y in ring) and 80 < abs(signed_area(ring)) < 600000:
                    water_polys.append(ring)
    print(f"  {len(lu_items)} landuse polys, {len(parks)} parks, {len(water_polys)} lakes/ponds, "
          f"{len(river_lines)} river lines / {len(river_polys)} river areas, {len(hedged_edges)} field edges")

    # ---- water masks first: any bridge over a river or lake gets a real deck, however low it is
    chan = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    for ring, holes in river_polys:
        fill_polygon(chan, ring, True)
        for hole in holes:
            if abs(signed_area(hole)) > 30:
                fill_polygon(chan, hole, False)
    for pts in river_lines:
        fill_thick_line(chan, pts, 5.0, True)
    lake_m = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    for ring in water_polys:
        fill_polygon(lake_m, ring, True)

    # ---- bridges: OSM says bridge, LIDAR says how high the deck really is
    def make_deck(pts):
        if polyline_len(pts) < 8:
            return None
        rs = resample(pts, 2.0)
        if len(rs) < 4:
            return None
        dk = np.array([bilinear(G["lz"], x, y) for x, y in rs])
        gr = np.array([bilinear(G["dtm"], x, y) for x, y in rs])
        wet = any(mask_at(chan, x, y) or mask_at(lake_m, x, y) for x, y in rs)
        if (dk - gr).max() < 2.5 and not wet:
            return None              # culvert or the DTM kept the deck: an ordinary road does the job
        dk = ndimage.median_filter(dk, size=7, mode="nearest")
        dk = np.convolve(np.pad(dk, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return rs, dk
    for p in pieces:
        p.offs = []
        if p.bridge:
            d = make_deck(p.pts)
            if d:
                p.deck = d
                stats["road_bridges"] += 1

    # OSM bridge ways are often shorter than the real span: where the approach road still has open space underneath
    # (last-return surface high above the bare earth, no vegetation), extend the deck along it until the ground
    # comes back up, splitting the approach there. Otherwise the approach builds an embankment over whatever passes
    # under the bridge (Lower Haysden Lane under the A21).
    import copy
    syn = [-1]

    def split_piece(p, at_end, dist):
        """Split p dist metres from one end; returns (near_part, far_part) with a synthetic node at the cut."""
        pts = p.pts if not at_end else p.pts[::-1]
        nids = p.nids if not at_end else p.nids[::-1]
        acc, cut = 0.0, None
        for k in range(len(pts) - 1):
            L_ = math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
            if acc + L_ >= dist:
                t_ = (dist - acc) / max(L_, 1e-9)
                cut = (k, (pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t_, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t_))
                break
            acc += L_
        if cut is None:
            return None
        k, cp = cut
        nid = syn[0]
        syn[0] -= 1
        nodepos[nid] = cp
        a_pts, a_n = pts[:k + 1] + [cp], nids[:k + 1] + [nid]
        b_pts, b_n = [cp] + pts[k + 1:], [nid] + nids[k + 1:]
        if at_end:
            a_pts, a_n, b_pts, b_n = a_pts[::-1], a_n[::-1], b_pts[::-1], b_n[::-1]
        near = p
        far = copy.copy(p)
        far.idx = len(pieces)
        far.deck = None
        near.pts, near.nids = a_pts, a_n
        far.pts, far.nids = b_pts, b_n
        pieces.append(far)
        return near, far
    ends0 = defaultdict(list)
    for p in pieces:
        if p.nids[0] is not None:
            ends0[p.nids[0]].append((p, False))
        if p.nids[-1] is not None:
            ends0[p.nids[-1]].append((p, True))
    n_ext = 0
    for p in list(pieces):
        if p.deck is None:
            continue
        for nid in (p.nids[0], p.nids[-1]):
            if nid is None:
                continue
            for q, q_end in list(ends0[nid]):
                if q.deck is not None or not q.drivable:
                    continue
                seq = q.pts[::-1] if q_end else q.pts
                rs_ = resample(seq, 2.0)
                d_, sg = 0.0, None
                prev_lz = None
                for k_, (x, y) in enumerate(rs_):
                    if k_:
                        d_ += math.hypot(x - rs_[k_ - 1][0], y - rs_[k_ - 1][1])
                    lz_, dt_ = bilinear(G["lz"], x, y), bilinear(G["dtm"], x, y)
                    ok = (lz_ - dt_ > 2.0 and G["veg"][px_index(x, y)] <= 1 and
                          (prev_lz is None or abs(lz_ - prev_lz) < 0.8))
                    prev_lz = lz_
                    if not ok:
                        sg = d_
                        break
                if sg is None or sg < 4.0 or sg > 60.0 or sg > polyline_len(q.pts) - 3.0:
                    continue
                parts = split_piece(q, q_end, sg + 1.0)
                if not parts:
                    continue
                near, far = parts
                ends0[nid] = [(e, f) for e, f in ends0[nid] if e is not near] + [(near, q_end)]
                d2 = make_deck(near.pts)
                if d2 is None:          # make_deck needs the 2.5 m gap somewhere: force it from the LZ
                    rs2 = resample(near.pts, 2.0)
                    d2 = (rs2, np.array([bilinear(G["lz"], x, y) for x, y in rs2]))
                near.deck = d2
                near.bridge = True
                n_ext += 1
    stats["bridge_decks_extended"] = n_ext

    # One height per deck-end node (several deck pieces can meet there). The deck keeps its LIDAR height and the
    # approach roads are ramped to meet it -- the DTM has the bridge removed, so near the abutments it dips towards
    # the river and an approach that simply followed it met the deck with a step.
    ends_at = defaultdict(list)
    for p in pieces:
        if p.nids[0] is not None:
            ends_at[p.nids[0]].append((p, False))
        if p.nids[-1] is not None:
            ends_at[p.nids[-1]].append((p, True))
    dz_nodes = defaultdict(list)
    for p in pieces:
        if p.deck is not None:
            dk = p.deck[1]
            for nid, z in ((p.nids[0], dk[0]), (p.nids[-1], dk[-1])):
                if nid is not None:
                    dz_nodes[nid].append(float(z))
    node_z = {n: float(np.mean(v)) for n, v in dz_nodes.items()}
    # deck ends where an ordinary road continues; the others are mid-air joints between deck pieces
    ground_node = {n for n in node_z if any(q.deck is None and q.drivable for q, _ in ends_at[n])}

    def pin_ends(deck, z0, z1):
        rs, dk = deck
        dk = np.array(dk, dtype=float)
        n = len(dk)
        # a deck never sags below the straight line between its ends (narrow bridges: the mapped line can miss the
        # deck and sample the cutting/river below it - Postern Lane, Egg Pie Lane)
        e0 = dk[0] if z0 is None else z0
        e1 = dk[-1] if z1 is None else z1
        dk = np.maximum(dk, e0 + (e1 - e0) * np.linspace(0.0, 1.0, n) - 0.05)
        nb = max(1.0, min(6.0, (n - 1) / 2.0))
        k = np.arange(n)
        if z0 is not None:
            dk += (z0 - dk[0]) * np.clip(1 - k / nb, 0, 1)
        if z1 is not None:
            dk += (z1 - dk[-1]) * np.clip(1 - (n - 1 - k) / nb, 0, 1)
        return rs, dk
    for p in pieces:
        if p.deck is not None:
            p.deck = pin_ends(p.deck, node_z.get(p.nids[0]), node_z.get(p.nids[-1]))

    def propagate(p, from_end, prof, s0, depth, seen):
        """Apply an offset profile (distances, offsets: measured from the deck end) to piece p, continuing into the
        next pieces while the profile is still non-zero."""
        if p.idx in seen:
            return
        seen.add(p.idx)
        L_ = polyline_len(p.pts)
        far = p.nids[0] if from_end else p.nids[-1]
        ds, off = prof
        if far in node_z and ds[-1] > s0 + L_:                  # another deck at the far end: reach zero there
            k = ds <= s0 + L_
            ds, off = np.append(ds[k], s0 + L_), np.append(off[k], 0.0)
        p.offs.append((from_end, s0, ds, off))
        if s0 + L_ < ds[-1] and depth < 6 and far is not None and far not in node_z:
            for q, q_end in ends_at[far]:
                if q.deck is None and q is not p:
                    propagate(q, q_end, prof, s0 + L_, depth + 1, seen)

    def chain_from(p, at_end, limit=70.0):
        """Road geometry leading away from a deck end, followed through plain (2-way) nodes."""
        seq = list(p.pts[::-1] if at_end else p.pts)
        cur, far = p, (p.nids[0] if at_end else p.nids[-1])
        while polyline_len(seq) < limit and far is not None and far not in node_z:
            nxt = [(q, e) for q, e in ends_at[far] if q is not cur and q.deck is None]
            if len(nxt) != 1 or len(ends_at[far]) != 2:
                break
            cur, e = nxt[0]
            seq += list(cur.pts[::-1] if e else cur.pts)[1:]
            far = cur.nids[0] if e else cur.nids[-1]
        return seq

    def smoothstep_fade(dz, D):
        ds = np.linspace(0.0, D, 24)
        t = ds / D
        return ds, dz * (1 - t * t * (3 - 2 * t))
    n_ramps = n_lzfix = 0
    for nid, z in node_z.items():
        for p, at_end in ends_at[nid]:
            if p.deck is not None:
                continue
            x, y = p.pts[-1] if at_end else p.pts[0]
            dz = z - bilinear(G["H"], x, y)
            if abs(dz) < 0.03:
                continue
            # The EA DTM often removes the road for 10-25 m beyond the mapped bridge end too. There the last-return
            # surface still sees the real road: follow it until the DTM agrees again, then fade out the remainder.
            rs = resample(chain_from(p, at_end), 2.0)
            d = np.concatenate([[0.0], np.cumsum([math.hypot(b_[0] - a_[0], b_[1] - a_[1]) for a_, b_ in zip(rs, rs[1:])])])
            lz = np.array([bilinear(G["lz"], *q) for q in rs])
            hh = np.array([bilinear(G["H"], *q) for q in rs])
            diff = lz - hh
            prof = None
            if dz > 0.4 and diff[0] > 0.4:
                k = 1
                while k < len(rs) and d[k] < 45 and diff[k] > 0.3 and abs(lz[k] - lz[k - 1]) < 0.6:
                    k += 1
                if k < len(rs) and d[k] < 45 and abs(diff[k]) <= 0.3:          # DTM rejoins the real road
                    off = np.clip(ndimage.median_filter(diff[:k + 1], size=3, mode="nearest"), 0, None)
                    off[0] = dz
                    off[-1] = min(off[-1], 0.3)
                    tail_d, tail_o = smoothstep_fade(float(off[-1]), 8.0)
                    prof = (np.concatenate([d[:k + 1], d[k] + tail_d[1:]]), np.concatenate([off, tail_o[1:]]))
                    n_lzfix += 1
            if prof is None:
                prof = smoothstep_fade(dz, min(max(abs(dz) * 12.0, 15.0), 45.0))
            propagate(p, at_end, prof, 0.0, 0, set())
            n_ramps += 1
    stats["bridge_ramps"] = n_ramps
    stats["bridge_ramps_lidar_followed"] = n_lzfix

    # ---- terrain
    print("terrain: LIDAR heightmap + corridor flattening...")
    H = G["H"].copy()
    corridors = []
    print("terrain: solving the road network profile...")
    profiles = solve_road_profiles(pieces, G["H"], node_z, stats)
    for p in pieces:
        if p.deck is not None:
            continue
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        corridors.append((p.pts, p.width / 2 + pave + 0.8, 5.0 if p.rank >= 3 else 3.0, p.offs, profiles.get(p.idx),
                          (p.nids[0] not in node_z, p.nids[-1] not in node_z)))
    rails, platforms = [], []
    for el in load("railways"):
        t = el.get("tags", {})
        if el["type"] != "way" or t.get("tunnel") in ("yes", "culvert"):
            continue
        pts = [q for q in way_pts(el) if inb(*q)]
        if len(pts) < 2:
            continue
        if t.get("railway") == "platform" or t.get("public_transport") == "platform":
            platforms.append(pts)
            continue
        deck = make_deck(pts) if t.get("bridge") not in (None, "no") else None
        rails.append((pts, deck))
        if deck is None:
            corridors.append((pts, 3.0, 5.0))
        else:
            stats["rail_bridges"] += 1
    H = flatten_corridors(H, corridors)
    print(f"  flattened {len(corridors)} corridors, {n_ramps} bridge approach ramps")
    DBG = [float(v) for v in os.environ.get("TW_DEBUG_XY", "").split(",") if v]

    def dbg(tag):
        if DBG:
            for p in pieces:
                if p.deck is not None and math.hypot(p.pts[0][0] - DBG[0], p.pts[0][1] - DBG[1]) < 60:
                    for nid, (x, y) in ((p.nids[0], p.pts[0]), (p.nids[-1], p.pts[-1])):
                        print(f"   [{tag}] deck {p.way} end {x:.1f},{y:.1f} node_z {node_z.get(nid, float('nan')):.2f} "
                              f"G.H {bilinear(G['H'], x, y):.2f} H {bilinear(H, x, y):.2f} lz {bilinear(G['lz'], x, y):.2f}")
                        for q, e in ends_at[nid]:
                            if q.deck is None:
                                print(f"        approach {q.way} {q.hw} offs {[(a, round(b, 1), np.round(o[:6], 2).tolist()) for a, b, _, o in q.offs]}")
    dbg("flatten")

    # terrain must never poke up through a deck (abutments, smoothed banks)
    def cut_under(deck, half):
        rs, dk = deck
        xs_ = np.array([q[0] for q in rs])
        ys_ = np.array([q[1] for q in rs])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs_), np.diff(ys_)))])
        Lt = s[-1]
        for k in range(len(rs) - 1):
            ax, ay, bx, by = xs_[k], ys_[k], xs_[k + 1], ys_[k + 1]
            x0 = max(int(math.floor((min(ax, bx) - half - TER_ORIGIN) / SQ)), 0)
            x1 = min(int(math.ceil((max(ax, bx) + half - TER_ORIGIN) / SQ)), TER_SIZE - 1)
            y0 = max(int(math.floor((min(ay, by) - half - TER_ORIGIN) / SQ)), 0)
            y1 = min(int(math.ceil((max(ay, by) + half - TER_ORIGIN) / SQ)), TER_SIZE - 1)
            if x1 < x0 or y1 < y0:
                continue
            XX, YY = np.meshgrid(TER_ORIGIN + np.arange(x0, x1 + 1) * SQ, TER_ORIGIN + np.arange(y0, y1 + 1) * SQ)
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy or 1e-9
            t = np.clip(((XX - ax) * dx + (YY - ay) * dy) / L2, 0, 1)
            d = np.hypot(XX - (ax + t * dx), YY - (ay + t * dy))
            sk = s[k] + t * (s[k + 1] - s[k])
            depth = 0.45 * np.clip((np.minimum(sk, Lt - sk) - 3.0) / 4.0, 0, 1)
            zt = dk[k] + t * (dk[k + 1] - dk[k]) - depth
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            Hs = H[sl]
            m = (d <= half) & (Hs > zt)
            Hs[m] = zt[m]
    for p in pieces:
        if p.deck is not None:
            pave = p.pw if (p.pave_l or p.pave_r) else 0.0
            cut_under(p.deck, p.width / 2 + pave + 0.4)
    # abutment pads: the ground right at each deck end sits exactly at deck height
    for nid, z in node_z.items():
        if nid not in ground_node:
            continue
        p0, e0 = ends_at[nid][0]
        x, y = p0.pts[-1] if e0 else p0.pts[0]
        r = max(q.width / 2 + (q.pw if (q.pave_l or q.pave_r) else 0.0) for q, _ in ends_at[nid]) + 0.5
        win = raster_poly([(x + (r + 3) * math.cos(a * math.pi / 8), y + (r + 3) * math.sin(a * math.pi / 8)) for a in range(16)])
        if not win:
            continue
        j0, i0, m = win
        XX, YY = np.meshgrid(TER_ORIGIN + (i0 + np.arange(m.shape[1])) * SQ, TER_ORIGIN + (j0 + np.arange(m.shape[0])) * SQ)
        w = np.clip((r + 3 - np.hypot(XX - x, YY - y)) / 3.0, 0, 1) * m
        sl = (slice(j0, j0 + m.shape[0]), slice(i0, i0 + m.shape[1]))
        H[sl] = H[sl] * (1 - w) + z * w
    for pts, deck in rails:
        if deck is not None:
            cut_under(deck, 2.4)
    dbg("cut")

    # roundabout central islands: kerbed and raised 15 cm (the ring itself was smoothed stiffly by the profile solver)
    islands = []
    rb_par = {}

    def rb_find(a):
        while rb_par.setdefault(a, a) != a:
            a = rb_par[a]
        return a
    rbs = [p for p in pieces if p.roundabout and p.deck is None]
    for p in rbs:
        for n in p.nids:
            if n is not None:
                rb_par[rb_find(n)] = rb_find(("p", p.idx))
    rb_groups = defaultdict(list)
    for p in rbs:
        rb_groups[rb_find(("p", p.idx))].append(p)
    for grp in rb_groups.values():
        pts_ = [q for p in grp for q in resample(p.pts, 2.0)]
        if len(pts_) < 8:
            continue
        cx_ = sum(q[0] for q in pts_) / len(pts_)
        cy_ = sum(q[1] for q in pts_) / len(pts_)
        ds = np.array([math.hypot(q[0] - cx_, q[1] - cy_) for q in pts_])
        ang = sorted(math.atan2(q[1] - cy_, q[0] - cx_) for q in pts_)
        gaps = np.diff(ang + [ang[0] + 2 * math.pi]).max()
        if gaps > 1.2 or ds.std() > 0.3 * ds.mean():
            continue                                    # not a closed, roughly circular ring
        wdt = float(np.mean([p.width for p in grp]))
        r_i = float(ds.mean()) - wdt / 2 - 0.3
        if r_i < 2.0:
            continue
        islands.append((cx_, cy_, r_i))
        win = raster_poly([(cx_ + (r_i - 0.2) * math.cos(a * math.pi / 16), cy_ + (r_i - 0.2) * math.sin(a * math.pi / 16))
                           for a in range(32)])
        if win:
            j0, i0, m = win
            H[j0:j0 + m.shape[0], i0:i0 + m.shape[1]][m] += 0.15
    stats["roundabout_islands"] = len(islands)

    # roads and railways on the ground are never dug out by the lake / river carving below
    keep = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    for p in pieces:
        if p.deck is None:
            pave = p.pw if (p.pave_l or p.pave_r) else 0.0
            fill_thick_line(keep, p.pts, p.width + 2 * pave + 2.0, True)
    for pts, deck in rails:
        if deck is None:
            fill_thick_line(keep, pts, 6.0, True)

    # ---- lakes and ponds: level from the LIDAR water surface, bed carved below it
    water_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    waterblocks = []
    wb_tpl = json.loads(open(os.path.join(VENDOR, "waterblock.json")).read())

    def waterblock(name, cx, cy, level, sx, sy, yaw=0.0, depth=6.0, color=(40, 70, 60)):
        c, s = math.cos(yaw), math.sin(yaw)
        wb = dict(wb_tpl)
        wb.update({"name": name, "persistentId": pid(), "__parent": "water",
                   "position": [rnd(cx), rnd(cy), rnd(level)],         # surface = position z, box hangs below
                   "rotationMatrix": [rnd(c, 5), rnd(s, 5), 0, rnd(-s, 5), rnd(c, 5), 0, 0, 0, 1],      # rows = axes
                   "scale": [rnd(sx), rnd(sy), depth], "baseColor": list(color) + [255],
                   "fullReflect": False, "waterFogDensity": 1.5})
        waterblocks.append(wb)

    def dry_footprint(corners, lvl):
        """Ground inside a water block's footprint that is not water but lies below its surface would look flooded:
        lift it just clear of the surface."""
        win = raster_poly(corners)
        if not win:
            return
        j0, i0, rect = win
        sl2 = (slice(j0, j0 + rect.shape[0]), slice(i0, i0 + rect.shape[1]))
        H2 = H[sl2]
        low = rect & ~chan[sl2] & ~lake_m[sl2] & ~keep[sl2] & (H2 < lvl + 0.1)
        H2[low] = lvl + 0.1
        stats["dry_px"] += int(low.sum())

    for ring in water_polys:
        win = raster_poly(ring, pad=2)
        if not win:
            continue
        j0, i0, box = win
        if box.sum() < 6:
            continue
        sl = (slice(j0, j0 + box.shape[0]), slice(i0, i0 + box.shape[1]))
        kp = keep[sl]
        inner = ndimage.binary_erosion(box, iterations=2)
        shore = ndimage.binary_dilation(box, iterations=2) & ~box
        Hs = H[sl]
        surf = float(np.percentile(G["dtm"][sl][box], 25))
        bank = float(np.percentile(Hs[shore], 10)) if shore.any() else surf + 1
        lvl = min(surf, bank - 0.25)
        m = box & ~kp
        Hs[m] = np.minimum(Hs[m], lvl - 0.9)
        m = inner & ~kp
        Hs[m] = np.minimum(Hs[m], lvl - 2.2)
        m = shore & ~kp & ~chan[sl]
        Hs[m] = np.maximum(Hs[m], lvl + 0.1)
        water_mask[sl] |= box.astype(np.uint8)
        xs = [q[0] for q in ring]
        ys = [q[1] for q in ring]
        bx0, bx1, by0, by1 = min(xs) - 4, max(xs) + 4, min(ys) - 4, max(ys) + 4
        waterblock(f"lake_{len(waterblocks)}", (bx0 + bx1) / 2, (by0 + by1) / 2, lvl, bx1 - bx0, by1 - by0)
        dry_footprint([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], lvl)
    stats["lakes"] = len(waterblocks)
    dbg("lakes")

    # ---- rivers (the Medway through Tonbridge, the Grom...): stepped water blocks along the centreline.
    # Every channel pixel is given to its nearest 40 m centreline segment and that segment's block is sized to
    # cover all of its pixels, so bends and side channels can no longer leave dry wedges between blocks.
    segs = []
    for li, pts in enumerate(river_lines):
        rs = resample(pts, 4.0)
        for k in range(0, len(rs) - 1, 10):
            seg = rs[k:k + 11]
            if len(seg) >= 2 and polyline_len(seg) >= 1.0:
                segs.append((seg, li))
    own = np.zeros((TER_SIZE, TER_SIZE), dtype=np.int32)
    for k, (seg, _) in enumerate(segs):
        fill_thick_line(own, seg, 2.5, k + 1)
    own[~chan] = 0
    comp, ncomp = ndimage.label(chan)
    orphans = []
    nxt = len(segs)
    for ci, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        sl = (slice(max(sl[0].start - 1, 0), min(sl[0].stop + 1, TER_SIZE)),
              slice(max(sl[1].start - 1, 0), min(sl[1].stop + 1, TER_SIZE)))
        cm = comp[sl] == ci
        o = own[sl]
        sd = np.where(cm, o, 0)
        if not sd.any():
            if cm.sum() >= 6:                     # river area with no centreline: its own still-water block
                nxt += 1
                o[cm] = nxt
                orphans.append(nxt)
            else:
                chan[sl][cm] = False
            continue
        _, (ij, ii) = ndimage.distance_transform_edt(sd == 0, return_indices=True)
        o[cm] = sd[ij, ii][cm]
    del comp
    objs = ndimage.find_objects(own)

    def grown(sl, pad=4):
        return (slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, TER_SIZE)),
                slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, TER_SIZE)))

    def river_block(name, sl, P, lvl, ux, uy, col):
        Hs = H[sl]
        kp = keep[sl]
        carve = P & ~kp
        Hs[carve] = np.minimum(Hs[carve], lvl - 0.8)
        deep = ndimage.binary_erosion(P, iterations=1) & ~kp
        Hs[deep] = np.minimum(Hs[deep], lvl - 1.8)
        bankr = ndimage.binary_dilation(P, iterations=2) & ~chan[sl] & ~kp & (Hs < lvl + 0.15)
        Hs[bankr] = lvl + 0.15
        water_mask[sl] |= P.astype(np.uint8)
        jj, ii = np.nonzero(P)
        X = TER_ORIGIN + (ii + sl[1].start) * SQ
        Y = TER_ORIGIN + (jj + sl[0].start) * SQ
        nx, ny = -uy, ux
        su, sn = X * ux + Y * uy, X * nx + Y * ny
        s0, s1 = float(su.min()) - 2.0, float(su.max()) + 2.0
        o0, o1 = float(sn.min()) - 2.0, float(sn.max()) + 2.0
        cs, co = (s0 + s1) / 2, (o0 + o1) / 2
        waterblock(name, ux * cs + nx * co, uy * cs + ny * co, lvl, s1 - s0, o1 - o0, math.atan2(uy, ux), 4.0, col)
        dry_footprint([(ux * s + nx * o, uy * s + ny * o) for s, o in ((s0, o0), (s1, o0), (s1, o1), (s0, o1))], lvl)

    nriver = 0
    prev_lvl = {}
    for k, (seg, li) in enumerate(segs, start=1):
        if k - 1 >= len(objs) or objs[k - 1] is None:
            continue
        sl = grown(objs[k - 1])
        P = own[sl] == k
        if P.sum() < 2:
            continue
        ring = ndimage.binary_dilation(P, iterations=3) & ~chan[sl]
        dt = G["dtm"][sl]
        surf = float(np.percentile(dt[P], 15))
        bank = float(np.percentile(dt[ring], 10)) if ring.sum() > 4 else surf + 1.0
        lvl = min(surf, bank - 0.3, prev_lvl.get(li, 1e9))            # never flows uphill
        prev_lvl[li] = lvl
        (ax, ay), (bx, by) = seg[0], seg[-1]
        Ls = math.hypot(bx - ax, by - ay)
        ux, uy = ((bx - ax) / Ls, (by - ay) / Ls) if Ls > 1 else (1.0, 0.0)
        river_block(f"river_{nriver}", sl, P, lvl, ux, uy, (45, 62, 40))
        nriver += 1
    for k in orphans:
        if k - 1 >= len(objs) or objs[k - 1] is None:
            continue
        sl = grown(objs[k - 1])
        P = own[sl] == k
        ring = ndimage.binary_dilation(P, iterations=3) & ~chan[sl]
        dt = G["dtm"][sl]
        surf = float(np.percentile(dt[P], 25))
        bank = float(np.percentile(dt[ring], 10)) if ring.sum() > 4 else surf + 1.0
        river_block(f"river_{nriver}", sl, P, min(surf, bank - 0.25), 1.0, 0.0, (45, 62, 40))
        nriver += 1
    del own
    dbg("rivers")
    if DBG:
        np.save(os.path.join(HERE, "dbg_water.npy"), water_mask)
        np.save(os.path.join(HERE, "dbg_chan.npy"), chan)
    stats["river_blocks"] = nriver
    print(f"  {stats['lakes']} lakes/ponds, {nriver} river water blocks ({len(orphans)} un-centrelined channels)")

    hmin, hmax = float(H.min()), float(H.max())
    zbase = math.floor(hmin) - 5.0
    maxh = math.ceil(hmax - zbase) + 10.0
    Q = np.clip(np.round((H - zbase) / maxh * 65535.0), 0, 65535).astype("<u2")
    Hq = Q.astype(np.float32) / 65535.0 * maxh + zbase

    def hs(x, y):
        return bilinear(Hq, x, y)
    print(f"  elevation {hmin:.1f}..{hmax:.1f} m")

    # deck ends meet the (now final) terrain exactly (the approaches were already ramped to the deck)
    def finish_deck(deck, n0=None, n1=None):
        """Pin deck ends to the final ground where an ordinary road continues; mid-air joints between deck pieces
        (A26 over the A21 at Morleys) keep the deck height. Without node ids (railways) pin only near-ground ends."""
        rs, dk = deck
        z0, z1 = hs(*rs[0]), hs(*rs[-1])
        ok0 = (n0 in ground_node) if n0 is not None and n0 in node_z else abs(z0 - dk[0]) < 1.0
        ok1 = (n1 in ground_node) if n1 is not None and n1 in node_z else abs(z1 - dk[-1]) < 1.0
        return pin_ends(deck, z0 if ok0 else None, z1 if ok1 else None)

    def deck_fn(deck):
        rs, dk = deck

        def f(x, y):
            best, bz = 1e18, dk[0]
            for k in range(len(rs) - 1):
                (ax, ay), (bx, by) = rs[k], rs[k + 1]
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy or 1e-9
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
                d = (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2
                if d < best:
                    best, bz = d, dk[k] + (dk[k + 1] - dk[k]) * t
            return float(bz)
        return f
    for p in pieces:
        if p.deck is not None:
            p.deck = finish_deck(p.deck, p.nids[0], p.nids[-1])
            p.zf = deck_fn(p.deck)
        else:
            p.zf = hs
    rails = [(pts, finish_deck(d) if d else None) for pts, d in rails]

    def deck_skirt(rs, zl, half, default):
        """Deck slab depth per point: never hang lower than 2.9 m above whatever is underneath (low railway bridges
        over Priory Road / Strawberry Vale had 1.7 m of headroom with a fixed 1.4 m slab)."""
        out = []
        for (x, y), (nx, ny), z in zip(rs, normals(rs), zl):
            g = min(hs(x + nx * o, y + ny * o) for o in (-half, 0.0, half))
            out.append(float(min(max(z - g - 2.9, 0.25), default)))
        return out

    # ---- layer map + masks
    print("terrain: painting...")
    layer = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    # unmapped woodland: dense tall canopy over a ~30 m neighbourhood gets the forest floor too
    canopy = ndimage.uniform_filter(((G["chm"] > 5) & (G["veg"] >= 2)).astype(np.float32), 15) > 0.7
    layer[canopy] = L_FOREST
    for _, ring, val in sorted(lu_items, key=lambda it: -it[0]):
        fill_polygon(layer, ring, val)
    layer[water_mask.astype(bool)] = L_MUD
    rail_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    for pts, deck in rails:
        fill_thick_line(rail_mask, pts, 6.0, True)
        if deck is None:
            fill_thick_line(layer, pts, 5.0, L_GRAVEL)
    road_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    for p in pieces:
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        fill_thick_line(road_mask, p.pts, p.width + 2 * pave + 1.5, 1)
        if p.deck is not None:
            continue
        v = L_GRAVEL if p.mat == "tw_dirt_road" else (L_CONCRETE if p.mat == "tw_paving" else L_ASPHALT)
        if pave:
            fill_thick_line(layer, p.pts, p.width + 2 * pave + 0.5, L_CONCRETE)
        fill_thick_line(layer, p.pts, p.width + 0.6, v)
    bld_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    for ring, _, _ in brings:
        fill_polygon(bld_mask, ring, 1)

    # ---- buildings the LIDAR sees that OSM hasn't mapped yet
    print("buildings: LIDAR detection of unmapped buildings...")
    excl = dilate(bld_mask, 2).astype(bool) | road_mask.astype(bool) | rail_mask | water_mask.astype(bool)
    found = detect_buildings(G, excl, layer == L_FOREST)
    for k, ring in enumerate(found):
        brings.append((ring, {"building": "yes", "source": "lidar"}, f"lidar{k}"))
        fill_polygon(bld_mask, ring, 1)
    stats["lidar_found_buildings"] = len(found)
    print(f"  {len(found)} extra footprints")
    del excl

    # ---- dead ends: a street or driveway that just stops in open ground gets the house it leads to (or a gate)
    print("buildings: dead-end houses...")
    gates = []
    dead_rng = random.Random(555)
    block = road_mask.astype(bool) | rail_mask | water_mask.astype(bool)
    for nid, lst in ends_at.items():
        if len(lst) != 1:
            continue
        p, at_end = lst[0]
        if not p.drivable or p.deck is not None or polyline_len(p.pts) < 6:
            continue
        x, y = p.pts[-1] if at_end else p.pts[0]
        if not inb(x, y, LIMIT - 60):
            continue                                    # cut by the map edge, not a real dead end
        a = p.pts[-2] if at_end else p.pts[1]
        dx, dy = x - a[0], y - a[1]
        Ld = math.hypot(dx, dy) or 1.0
        dx, dy = dx / Ld, dy / Ld                       # pointing out of the end
        lx, ly = -dy, dx
        svc = p.tags.get("service")
        urban = density_at(density, x, y) > 0.04
        house_ok = (svc == "driveway" or (p.hw in ("residential", "living_street", "unclassified", "service") and urban
                                           and svc not in ("parking_aisle", "drive-through", "alley")))
        j, i = px_index(x, y)
        r = 6                                           # 12 m: something already stands at the end of the road
        if bld_mask[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1].any():
            continue
        if house_ok:
            wdt, dep = (dead_rng.uniform(7.5, 10.0), dead_rng.uniform(7.0, 9.0))
            placed = False
            for gap in (1.5, 3.0, 5.0):
                for side in (0.0, 1.5, -1.5):
                    cx_, cy_ = x + dx * (gap + dep / 2) + lx * side, y + dy * (gap + dep / 2) + ly * side
                    ring = [(cx_ + lx * u + dx * v, cy_ + ly * u + dy * v)
                            for u, v in ((-wdt / 2, -dep / 2), (wdt / 2, -dep / 2), (wdt / 2, dep / 2), (-wdt / 2, dep / 2))]
                    win = raster_poly(ring, pad=1)
                    if not win:
                        continue
                    j0, i0, m = win
                    sl = (slice(j0, j0 + m.shape[0]), slice(i0, i0 + m.shape[1]))
                    if (m & (block[sl] | bld_mask[sl].astype(bool))).any() or not all(inb(*q) for q in ring):
                        continue
                    brings.append((ring, {"building": "house", "source": "dead_end"}, f"dead{nid}"))
                    fill_polygon(bld_mask, ring, 1)
                    stats["dead_end_houses"] += 1
                    placed = True
                    break
                if placed:
                    break
        elif p.hw in ("track", "service", "unclassified"):
            gx, gy = x + dx * 1.0, y + dy * 1.0
            hw_ = p.width / 2 + 0.4
            gates.append([(gx - lx * hw_, gy - ly * hw_), (gx + lx * hw_, gy + ly * hw_)])
            stats["dead_end_gates"] += 1
    print(f"  {stats['dead_end_houses']} houses, {stats['dead_end_gates']} gates")
    bld_d1 = dilate(bld_mask, 1)
    bld_d2 = dilate(bld_d1, 1)

    tiles = Tiles()
    deck_tiles = DeckTiles(tiles)
    groups = defaultdict(list)
    forest = Forest()

    # ---- road decals + markings
    print("roads: decals + markings...")
    node_ends = defaultdict(list)
    for p in pieces:
        if p.nids[0] is not None:
            node_ends[p.nids[0]].append((p, False))
        if p.nids[-1] is not None:
            node_ends[p.nids[-1]].append((p, True))
    points = load("points")
    pt_tags = {e["id"]: e.get("tags", {}) for e in points if e["type"] == "node"}
    signals = {nid for nid, t in pt_tags.items() if t.get("highway") == "traffic_signals"}

    zctx = [hs]

    def mk(x, y, w):
        return [rnd(x), rnd(y), rnd(zctx[0](x, y)), w]
    for p in pieces:
        zctx[0] = p.zf
        extra = {}
        if p.drivable:
            # map.lua with rightHandDrive builds the lane string as '+'*lanesLeft .. '-'*lanesRight, '+' = with the
            # node order: on a left-hand-traffic map the forward lanes are the LEFT ones. (v3 had this backwards,
            # which sent the AI the wrong way down every one-way street.)
            extra = {"drivability": p.driv, "oneWay": bool(p.oneway), "autoLanes": False, "autoJunction": False,
                     "lanesLeft": p.lf, "lanesRight": p.lb, "speedLimit": f"{p.speed:.3f}"}
            if p.gated:
                extra["gatedRoad"] = True
        if p.deck is not None:
            rs_, dk_ = p.deck
            idx_ = list(range(0, len(rs_) - 1, 2)) + [len(rs_) - 1]
            nodes = [[rnd(rs_[k][0]), rnd(rs_[k][1]), rnd(dk_[k] + 0.02), p.width] for k in idx_]
            # the deck itself: slab + parapets, collidable
            pave = p.pw if (p.pave_l or p.pave_r) else 0.0
            hw_ = p.width / 2 + pave
            zl = [float(z) for z in dk_]
            strip_mesh(deck_tiles, rs_, zl, -hw_ - 0.35, hw_ + 0.35, 0.0, "tw_deck", "tw_concrete",
                       skirt=deck_skirt(rs_, zl, hw_, 1.1), top_scale=3.0)
            for sgn in (1, -1):
                strip_mesh(tiles, rs_, zl, sgn * (hw_ + 0.05), sgn * (hw_ + 0.35), 1.05, "tw_concrete", "tw_concrete",
                           skirt=0.0, top_scale=1.0)
        else:
            nodes = [mk(x, y, p.width) for x, y in p.pts]
        groups["roads_" + p.hw].append(decal("roads_" + p.hw, p.mat, nodes, p.prio,
                                             16 if p.mat != "tw_paving" else 5, extra=extra))
        stats["road_decals"] += 1
        if p.mat == "tw_dirt_road" or p.hw in ("service", "track", "pedestrian"):
            continue
        rs = resample(p.pts, 3.0)
        if p.rank >= 6 and (not p.urban or p.speed >= 17.5):      # 40 mph+ roads have edge lines in town too
            for sgn in (1, -1):
                ln = offset_line(rs, sgn * (p.width / 2 - 0.3))
                keep = [not carriage.inside(x, y, 0.1, exclude=p.idx) for x, y in ln]
                for run in runs_where(ln, keep):
                    groups["markings"].append(decal("markings", "tw_line_white", [mk(x, y, 0.12) for x, y in run], 20, 8))
        elif p.urban and p.rank >= 2 and not p.roundabout and (p.centre < 1300 or (p.rank >= 5 and p.centre < 2200)):
            # Double yellow lines. OSM parking tags win; otherwise only main roads (secondary and up) in the town
            # centre get them along their whole length, and side streets only across the 10 m junction mouths -
            # the old "every central street" guess painted yellows where people park (aerial audit 2026-12).
            Lp = polyline_len(rs)
            junc = [len([1 for q, _ in ends_at.get(n, ()) if q.drivable]) >= 3 for n in (p.nids[0], p.nids[-1])]
            for sgn in (1, -1):
                side = ("left" if sgn == 1 else "right") if p.way_sign == 1 else ("right" if sgn == 1 else "left")
                tag = p.tags.get(f"parking:{side}") or p.tags.get("parking:both")
                rest = p.tags.get(f"parking:{side}:restriction") or p.tags.get("parking:both:restriction")
                if rest in ("no_parking", "no_stopping", "no_standing") or tag == "no":
                    span = [(0.0, Lp)]
                elif tag in ("lane", "street_side", "on_kerb", "half_on_kerb", "shoulder"):
                    span = []
                elif p.rank >= 6 and p.centre < 1300:
                    span = [(0.0, Lp)]
                else:
                    span = ([(0.0, min(10.0, Lp))] if junc[0] else []) + ([(max(Lp - 10.0, 0.0), Lp)] if junc[1] else [])
                if not span:
                    continue
                ln = offset_line(rs, sgn * (p.width / 2 - 0.3))
                acc = [0.0]
                for a_, b_ in zip(ln, ln[1:]):
                    acc.append(acc[-1] + math.dist(a_, b_))
                keep = [not carriage.inside(x, y, 0.4, exclude=p.idx) and any(s0 <= d <= s1 for s0, s1 in span)
                        for (x, y), d in zip(ln, acc)]
                for run in runs_where(ln, keep):
                    if polyline_len(run) >= 4:
                        groups["markings"].append(decal("markings", "tw_line_yellow_double",
                                                        [mk(x, y, 0.32) for x, y in run], 21, 4))
                        stats["yellow_lines"] += 1
    # ---- traffic signals (before give-way lines: signalised junctions get stop lines instead)
    print("roads: traffic signals...")
    sig_json, sig_statics, sig_marks, sig_junctions = build_signals(pieces, ends_at, pt_tags, tiles, stats)
    groups["markings"].extend(sig_marks)
    print(f"  {stats['signal_approaches']} signalled approaches at {stats['signal_junctions']} junctions + "
          f"{stats['signal_crossings_standalone']} crossings, {stats['signal_heads']} heads")
    # ---- UK markings + signs + traffic calming (uk_road.py): Mapillary positions, OSM tags, TSRGD rules
    print("roads: UK markings, signs, traffic calming...")
    node_piece = {}
    for p in pieces:
        for i, n in enumerate(p.nids):
            if n is not None and n not in node_piece and p.drivable:
                node_piece[n] = (p, i)
    sign_log = []
    uk_road.build(uk_road.Ctx(
        pieces=pieces, ends_at=ends_at, tiles=tiles, groups=groups, decal=decal, pt_tags=pt_tags, nodepos=nodepos,
        node_piece=node_piece, mly=mly, mref=mref, carriage=carriage, stats=stats, sig_junctions=sig_junctions,
        bld=bld_mask, mask_at=mask_at, sign_log=sign_log,
        boxes=json.load(open(os.path.join(HERE, "data", "box_junctions.json"))) if os.path.exists(os.path.join(HERE, "data", "box_junctions.json")) else [],
        hatched=hatched_centres(), parking=parking_rings,
        resample=resample, normals=normals, offset_line=offset_line, polyline_len=polyline_len, inb=inb,
        point_at_dist_from_end=point_at_dist_from_end, hs=hs,
        urban=lambda x, y: density_at(density, x, y) > 0.04,
        mk=lambda x, y, w, zf: [rnd(x), rnd(y), rnd(zf(x, y)), w],
        signmat={k: "tw_sign_" + k for k in ("white", "red", "black", "blue", "yellow", "green")}))
    json.dump(sign_log, open(os.path.join(HERE, "signs_debug.json"), "w"))
    print("  " + ", ".join(f"{k} {int(v)}" for k, v in sorted(stats.items()) if any(
        w in k for w in ("give_way", "stop_lines", "triangle", "zebra", "arrows", "road_text", "roundel", "signs",
                         "calming", "hazard", "centre_line", "lane_line", "beacon", "mini"))))

    for cx_, cy_, r_i in islands:                       # island kerbs
        circ = [(cx_ + r_i * math.cos(a * math.pi / 24), cy_ + r_i * math.sin(a * math.pi / 24)) for a in range(49)]
        strip_mesh(tiles, circ, hs, 0.0, 0.25, 0.15, "tw_kerb", "tw_kerb", skirt=0.3, top_scale=1.0, caps=False)

    # ---- street furniture at photographed positions + road wear (furniture.py)
    print("streets: furniture (Mapillary) + road wear...")
    ostats = defaultdict(int)
    objs = furniture.load_objects(os.path.join(GRIDS, "mapillary_objects.json"), proj, inb, pieces, ostats,
                                  uk_road.refine_mapillary)
    stats["furniture_detections_kept"] = ostats.get("mly_refined", 0)
    objs = [o for o in objs if o["kind"] not in ("postbox", "phonebox")] +         furniture.osm_objects(load("points"), pieces, inb, uk_road.PieceIndex)
    gully_grid = defaultdict(list)
    for o in objs:
        if o["kind"] == "gully":
            gully_grid[(int(o["raw"][0] // 20), int(o["raw"][1] // 20))].append(o["raw"])
    fctx = furniture.Ctx(pieces=pieces, tiles=tiles, forest=forest, hs=hs, carriage=carriage, stats=stats, decal=decal,
                         groups=groups, mk=lambda x, y, w, zf: [rnd(x), rnd(y), rnd(zf(x, y)), w], resample=resample,
                         normals=normals, polyline_len=polyline_len,
                         clear_spot=lambda x, y, nx, ny: uk_road.clear_spot(walkways.Ctx(carriage=carriage, bld=bld_mask,
                                                                                          mask_at=mask_at), x, y, nx, ny),
                         lamp_rot=lambda rx, ry: [-ry, rx, 0, -rx, -ry, 0, 0, 0, 1],
                         near_mly_gully=lambda x, y: any(math.hypot(x - a, y - b) < 12 for i_ in (-1, 0, 1) for j_ in (-1, 0, 1)
                                                         for a, b in gully_grid.get((int(x // 20) + i_, int(y // 20) + j_), ())))
    lamp_pieces = furniture.build(fctx, objs)
    furniture.road_wear(fctx)
    print("  " + ", ".join(f"{k} {int(v)}" for k, v in sorted(stats.items()) if k.startswith(("furniture", "wear_", "gullies", "manholes"))))

    # ---- street surface: kerb radii, pavements to the building line, kerbs (streetscape.py)
    print("streets: unified carriageway / kerb / pavement surface...")
    streetscape.build(streetscape_ctx := walkways.Ctx(
        pieces=pieces, tiles=tiles, deck_tiles=deck_tiles, hs=hs, TILE=TILE, LIMIT=LIMIT,
        buildings=[r for r, _, _ in brings], parcels=parcels, density_at=lambda x, y: density_at(density, x, y),
        stats=stats))
    print(f"  pavement {stats['pavement_m2']/1e6:.2f} km2, kerbs {stats['kerb_m']/1000:.0f} km, "
          f"junction kerb-radius fill {stats['kerb_radius_fill_m2']/1e3:.0f}k m2")

    # ---- pavements + kerbs + lamps
    print("streets: pavements, kerbs, lamps...")
    lamp_rng = random.Random(77)
    for p in pieces:
        for side, on in ((1, p.pave_l), (-1, p.pave_r)):
            if not on:
                continue
            rs = resample(p.pts, 2.5)
            ns = normals(rs)
            keep = []
            for (x, y), (nx, ny) in zip(rs, ns):
                ok = True
                for off in (p.width / 2 + 0.15, p.width / 2 + p.pw * 0.5, p.width / 2 + p.pw - 0.1):
                    qx, qy = x + nx * off * side, y + ny * off * side
                    if carriage.inside(qx, qy, 0.05) or mask_at(water_mask, qx, qy):
                        ok = False
                        break
                keep.append(ok)
            for run in runs_where(rs, keep):
                if polyline_len(run) < 3:
                    continue
                if p.deck is not None:              # footways on bridge decks stay strips (on the deck surface)
                    strip_mesh(tiles, run, p.zf, p.width / 2 * side, (p.width / 2 + p.pw) * side, 0.12, "tw_pavement",
                               "tw_kerb", skirt=0.25, top_scale=1.5, uv_side_scale=1.0)
                stats["pavement_m"] += polyline_len(run)
                acc = lamp_rng.uniform(0, 20)
                if lamp_pieces.get(p.idx, 0) >= 1:      # real lamp positions known for this street
                    continue
                rr = resample(run, 2.0)
                rn = normals(rr)
                for k in range(1, len(rr)):
                    acc += math.hypot(rr[k][0] - rr[k - 1][0], rr[k][1] - rr[k - 1][1])
                    if acc < 34:
                        continue
                    nx, ny = rn[k]
                    off = (p.width / 2 + p.pw - 0.4) * side
                    lx, ly = rr[k][0] + nx * off, rr[k][1] + ny * off
                    if mask_at(bld_d1, lx, ly) or carriage.inside(lx, ly, 0.3):
                        continue
                    acc = 0
                    rx, ry = -nx * side, -ny * side            # unit vector from lamp towards the road
                    forest.add("tw_lamp", lx, ly, p.zf(lx, ly) + 0.1, 1.0, rot=[-ry, rx, 0, -rx, -ry, 0, 0, 0, 1])
                    stats["lamps"] += 1

    # ---- hedges, walls, fences
    print("streets: hedges, walls, fences...")
    hedge_rng = random.Random(99)

    TH_ = json.load(open(os.path.join(VENDOR, "tree_heights.json")))
    tuft_types = [k for k in ("tw_tree_beech_bush_b", "tw_tree_beech_bush_c", "tw_tree_oak_bush_a", "tw_tree_oak_bush_b")
                  if k in TH_]

    def hedge_tufts(pts, height, thick, spacing=3.5):
        """Small bushes pushing out of the sides and top of hedges that can be seen from a road (instanced foliage,
        so they cost far less than extra geometry and fade with distance)."""
        if not tuft_types or len(pts) < 2:
            return
        mid = pts[len(pts) // 2]
        d_, s_ = carriage.nearest(*mid)
        if s_ is None or d_ > 20:
            return
        rr = resample(pts, spacing)
        nn = normals(rr)
        for (x, y), (nx, ny) in zip(rr, nn):
            if hedge_rng.random() < 0.25:
                continue
            side = hedge_rng.choice((-1, 1, 0))
            o = side * thick * 0.45
            t_ = hedge_rng.choice(tuft_types)
            hgt = TH_[t_][0] if isinstance(TH_[t_], (list, tuple)) else TH_[t_].get("h", 3.0) if isinstance(TH_[t_], dict) else TH_[t_]
            sc = max(0.15, min(0.6, (height * (0.75 if side else 0.55)) / max(hgt, 0.5)))
            bx, by = x + nx * o + hedge_rng.uniform(-0.4, 0.4), y + ny * o
            bz = hs(bx, by) + (height * 0.55 if side == 0 else -0.1)
            forest.add(t_, bx, by, bz, sc * hedge_rng.uniform(0.85, 1.15), rng=hedge_rng)
            stats["hedge_tufts"] += 1

    def hedge(pts, height=1.9, thick=0.9, trees=False):
        rs = resample(pts, 4.0)
        keep = [not carriage.inside(x, y, thick / 2 + 0.3) and not mask_at(bld_mask, x, y) and not mask_at(water_mask, x, y)
                for x, y in rs]
        for run in runs_where(rs, keep):
            if polyline_len(run) < 4:
                continue
            strip_mesh(tiles, simplify(run, 0.25), hs, -thick / 2, thick / 2, height, "tw_hedge", "tw_hedge", skirt=0.3,
                       top_scale=2.5, uv_side_scale=2.5)
            hedge_tufts(run, height, thick)
            stats["hedge_m"] += polyline_len(run)
            if trees:
                acc = hedge_rng.uniform(0, 30)
                for k in range(1, len(run)):
                    acc += math.hypot(run[k][0] - run[k - 1][0], run[k][1] - run[k - 1][1])
                    if acc > 28 and hedge_rng.random() < 0.55:
                        acc = 0
                        x, y = run[k]
                        forest.add(pick(hedge_rng, "hedgerow"), x, y, hs(x, y) - 0.2, hedge_rng.uniform(0.8, 1.15), rng=hedge_rng)

    def wall(pts, height, mat, thick=0.3):
        rs = resample(pts, 3.0)
        keep = [not carriage.inside(x, y, thick / 2 + 0.3) and not mask_at(water_mask, x, y) for x, y in rs]
        for run in runs_where(rs, keep):
            if polyline_len(run) >= 2:
                strip_mesh(tiles, run, hs, -thick / 2, thick / 2, height, mat, mat, skirt=0.4, top_scale=1.0)
                stats["wall_m"] += polyline_len(run)

    def fence(pts, height=1.3):
        rs = resample(pts, 3.0)
        keep = [not carriage.inside(x, y, 0.4) and not mask_at(water_mask, x, y) for x, y in rs]
        for run in runs_where(rs, keep):
            if polyline_len(run) >= 2:
                strip_mesh(tiles, run, hs, -0.03, 0.03, height, "tw_fence", "tw_fence", skirt=0.2, top_scale=1.0,
                           uv_side_scale=1.6, caps=False)
                stats["fence_m"] += polyline_len(run)

    for el in load("barriers"):
        t = el.get("tags", {})
        pts = [q for q in way_pts(el) if inb(*q)]
        if len(pts) < 2:
            continue
        b = t.get("barrier")
        h = parse_len(t.get("height"))
        if b == "hedge":
            hedge(pts, h or 1.9)
        elif b in ("wall", "city_wall"):
            wall(pts, h or 1.6, "tw_sandstone" if hsh(el["id"]) % 3 == 0 else "tw_brick_red")
        elif b == "retaining_wall":
            wall(pts, h or 1.0, "tw_sandstone", 0.4)
        elif b == "fence":
            fence(pts, h or 1.3)
        elif b == "guard_rail":
            fence(pts, h or 0.75)
    for g_ in gates:
        strip_mesh(tiles, g_, hs, -0.05, 0.05, 1.15, "tw_fence", "tw_fence", skirt=0.2, top_scale=1.0,
                   uv_side_scale=1.6, caps=False)
    # LIDAR-checked hedges: only where the canopy model shows low vegetation along the line
    chm_mx = ndimage.maximum_filter(G["chm"], size=3)
    veg_mx = ndimage.maximum_filter(G["veg"], size=3)

    def veg_runs(line, lo, hi):
        keep = []
        for x, y in line:
            j, i = px_index(x, y)
            keep.append(lo <= chm_mx[j, i] and veg_mx[j, i] >= 1 and chm_mx[j, i] <= hi and not bld_d1[j, i])
        return runs_where(line, keep)

    def run_height(run, lo, hi):
        hh = [chm_mx[px_index(x, y)] for x, y in run]
        return float(min(max(np.median(hh), lo), hi))
    for p in pieces:
        if p.rural_hedge:
            for side in (1, -1):
                ln = offset_line(resample(p.pts, 4.0), (p.width / 2 + 1.6) * side)
                ln = [q for q in ln]
                for run in veg_runs(ln, 0.9, 7.0):
                    if layer[px_index(*run[len(run) // 2])] != L_FOREST and polyline_len(run) >= 8:
                        hedge(run, run_height(run, 1.6, 3.0), 1.1)
        elif p.urban and (p.pave_l or p.pave_r) and p.rank <= 5 and not parcels:
            # front-garden hedges behind the pavement
            for side, on in ((1, p.pave_l), (-1, p.pave_r)):
                if not on:
                    continue
                ln = offset_line(resample(p.pts, 3.0), (p.width / 2 + p.pw + 0.6) * side)
                for run in veg_runs(ln, 0.9, 4.5):
                    if polyline_len(run) >= 6:
                        hedge(run, run_height(run, 1.1, 2.4), 0.8)
                        stats["garden_hedge_m"] += polyline_len(run)
    for a, b in hedged_edges.values():
        if inb(*a) and inb(*b):
            for run in veg_runs(resample([a, b], 4.0), 0.9, 6.0):
                if polyline_len(run) >= 10 and layer[px_index(*run[len(run) // 2])] != L_FOREST:
                    hedge([run[0], run[-1]], run_height(run, 1.6, 3.0), 1.0)      # straight: one segment

    # ---- footpaths (OSM) + barriers on them, then property boundaries (Land Registry INSPIRE parcels)
    print("walkways: footpaths, steps, footbridges, barriers...")
    path_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=bool)
    wctx = walkways.Ctx(load=load, inb=inb, decal=decal, groups=groups, tiles=tiles, deck_tiles=deck_tiles, hs=hs,
                        make_deck=make_deck, pin_ends=pin_ends, strip_mesh=strip_mesh, resample=resample,
                        polyline_len=polyline_len, layer=layer, L_CONCRETE=L_CONCRETE, fill_thick_line=fill_thick_line,
                        stats=stats, path_mask=path_mask, urban=lambda x, y: density_at(density, x, y) > 0.04,
                        points=load("points"), pieces=pieces)
    pgeo = walkways.build_paths(wctx)
    walkways.build_barriers(wctx, pgeo)
    if parcels:
        print(f"walkways: property boundaries from {len(parcels)} Land Registry parcels...")
        nds_mx = ndimage.maximum_filter(G["nds"], size=3)
        bctx = walkways.Ctx(carriage=carriage, pieces=pieces, bld=bld_mask, water=water_mask, rail=rail_mask,
                            path_mask=path_mask, px_index=px_index, chm_mx=chm_mx, veg_mx=veg_mx, nds_mx=nds_mx, hs=hs,
                            tiles=tiles, density_at=lambda x, y: density_at(density, x, y), signed_area=signed_area,
                            centroid=centroid, simplify=simplify, stats=stats, tufts=hedge_tufts)
        walkways.build_boundaries(bctx, parcels)
        del nds_mx
    print("  " + ", ".join(f"{k} {int(v)}" for k, v in sorted(stats.items()) if k.startswith(
        ("path", "steps", "footbridges", "barrier_", "boundary_", "parcel", "roads_closed"))))

    # ---- railways: ballast decal + rails (bridges: deck slab + parapets)
    lc_pts = [nodepos[n] for n, t in pt_tags.items() if t.get("railway") in ("level_crossing", "crossing") and n in nodepos]
    for pts, deck in rails:
        if deck is None:
            rs = resample(pts, 4.0)
            zctx[0] = hs
            # never lay track across a road unless OSM has a level crossing there (railways in untagged tunnels or
            # cuttings otherwise leave a solid strip of rail across the street above)
            keep_r = [not carriage.inside(x, y, 1.5) or any(math.hypot(x - lx_, y - ly_) < 12 for lx_, ly_ in lc_pts)
                      for x, y in rs]
            runs_r = [run for run in runs_where(rs, keep_r) if len(run) >= 2]
            stats["rail_road_overlaps_removed"] += len(runs_r) - 1 if runs_r else 0
            for chunk in (c for run in runs_r for c in (run[c0:c0 + 151] for c0 in range(0, len(run) - 1, 150))):
                if len(chunk) < 2:
                    continue
                groups["railways"].append(decal("railways", "tw_rail_ballast", [mk(x, y, 3.4) for x, y in chunk], 9, 6))
                for off in (-0.72, 0.72):
                    strip_mesh(tiles, chunk, hs, off - 0.04, off + 0.04, 0.17, "tw_rail", "tw_rail", skirt=0.05,
                               caps=False, top_scale=1.0)
        else:
            rs, dk = deck
            zl = [float(z) for z in dk]
            strip_mesh(tiles, rs, zl, -2.3, 2.3, 0.0, "tw_ballast", "tw_concrete", skirt=deck_skirt(rs, zl, 2.3, 1.4),
                       top_scale=2.0)
            for sgn in (1, -1):
                strip_mesh(tiles, rs, zl, sgn * 2.0, sgn * 2.3, 1.1, "tw_concrete", "tw_concrete", skirt=0.0, top_scale=1.0)
            for off in (-0.72, 0.72):
                strip_mesh(tiles, rs, zl, off - 0.04, off + 0.04, 0.17, "tw_rail", "tw_rail", skirt=0.05,
                           caps=False, top_scale=1.0)
        stats["rail_m"] += polyline_len(pts)
    # station platforms: 0.9 m concrete slabs
    for pts in platforms:
        if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5:
            ring = clean_ring(pts[:-1])
            if len(ring) < 3:
                continue
            if signed_area(ring) < 0:
                ring = ring[::-1]
            cx, cy = centroid(ring)
            mesh, ox, oy = tiles.get(cx, cy)
            z = min(hs(x, y) for x, y in ring) + 0.92
            P_ = [(x - ox, y - oy) for x, y in ring]
            for i in range(len(P_)):
                (x1, y1), (x2, y2) = P_[i], P_[(i + 1) % len(P_)]
                Le = math.hypot(x2 - x1, y2 - y1)
                if Le > 1e-3:
                    mesh.poly("tw_kerb", [(x1, y1, z - 2.5), (x2, y2, z - 2.5), (x2, y2, z), (x1, y1, z)],
                              wall_uv(0, Le, z - 2.5, z, 1.5), ((y2 - y1) / Le, -(x2 - x1) / Le, 0))
            mesh.indexed("tw_platform", [(q[0], q[1], z) for q in P_], [(q[0] / 2, q[1] / 2) for q in P_],
                         earclip(P_), (0, 0, 1))
        else:
            zp = min(hs(x, y) for x, y in pts) + 0.92
            strip_mesh(tiles, resample(pts, 3.0), lambda x, y: zp, -1.5, 1.5, 0.0, "tw_platform", "tw_kerb",
                       skirt=2.5, top_scale=2.0)
        stats["platforms"] += 1

    # ---- buildings
    print("buildings: LIDAR heights + meshes...")
    for ring, t, key in brings:
        if 4 < len(ring) <= 12:
            m_ = len(ring) // 2
            rq = simplify(ring[:m_ + 1], 0.5) + simplify(ring[m_:] + [ring[0]], 0.5)[1:-1]
            if len(rq) == 4 and abs(signed_area(rq)) > 0.9 * abs(signed_area(ring)) and                     abs(signed_area(rq)) < 1.1 * abs(signed_area(ring)):
                ring = rq
                stats["footprints_squared"] += 1
        lid = lidar_building(ring, G)
        add_building(tiles, ring, t, key, hs, density, carriage, stats, lid)

    # ---- vegetation: every tree the LIDAR canopy model can see, at its real height
    print("vegetation: LIDAR tree detection...")
    veg_rng = random.Random(4242)
    blocked = (road_mask | bld_d1 | water_mask).astype(bool) | rail_mask | path_mask
    if CLIP is not None:
        cm = np.zeros_like(blocked)
        j0_, i0_ = px_index(CLIP[0], CLIP[1])
        j1_, i1_ = px_index(CLIP[2], CLIP[3])
        cm[j0_:j1_ + 1, i0_:i1_ + 1] = True
        blocked |= ~cm
    forest_px = layer == L_FOREST
    jj, ii, th, crown = detect_trees(G, blocked, forest_px)
    for j, i, h, cw in zip(jj.tolist(), ii.tolist(), th.tolist(), crown.tolist()):
        x = TER_ORIGIN + i * SQ + veg_rng.uniform(-0.6, 0.6)
        y = TER_ORIGIN + j * SQ + veg_rng.uniform(-0.6, 0.6)
        wood = forest_px[j, i]
        n, s_ = tree_for_height(veg_rng, "wood" if wood else "open", h, cw)
        forest.add(n, x, y, hs(x, y) - 0.15, s_, rng=veg_rng)
        stats["lidar_trees"] += 1
        if wood and veg_rng.random() < 0.45:
            ux, uy = x + veg_rng.uniform(-4, 4), y + veg_rng.uniform(-4, 4)
            if not mask_at(blocked, ux, uy):
                forest.add(pick(veg_rng, "under"), ux, uy, hs(ux, uy) - 0.1, veg_rng.uniform(0.7, 1.3), rng=veg_rng)
                stats["understorey"] += 1
    stats["forest_items"] = forest.count()

    # ---- terrain file
    print("writing terrain...")
    with open(os.path.join(L, "theTerrain.ter"), "wb") as f:
        f.write(struct.pack("<BI", 9, TER_SIZE))
        f.write(Q.tobytes())
        f.write(layer.tobytes())
        f.write(struct.pack("<I", len(TERRAIN_MATS)))
        for m in TERRAIN_MATS:
            f.write(struct.pack("<B", len(m)) + m.encode())
    write_json(os.path.join(L, "theTerrain.terrain.json"), {
        "binaryFormat": "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), layerMap(layerMapSize * layerMapItemSize), layerTextureMap(layerMapSize * layerMapItemSize), materialNames",
        "datafile": f"{LP}/theTerrain.ter", "heightMapItemSize": 2, "heightMapSize": TER_SIZE * TER_SIZE,
        "layerMapItemSize": 1, "layerMapSize": TER_SIZE * TER_SIZE, "materials": TERRAIN_MATS,
        "size": TER_SIZE, "version": 9})

    # ---- meshes
    print("writing meshes...")
    statics = []
    maxv = totv = 0
    for (tx, ty), (mc, mv, md) in sorted(tiles.t.items()):
        ox, oy = tx * TILE + TILE / 2, ty * TILE + TILE / 2
        for mesh, suffix, col in ((mc, "c", "Visible Mesh"), (mv, "v", "None"), (md, "d", "Visible Mesh")):
            if not mesh.parts:
                continue
            fn = f"t{tx+20:02d}_{ty+20:02d}{suffix}.dae"
            write_dae(os.path.join(SH, fn), mesh)
            nv = mesh.nverts()
            maxv, totv = max(maxv, nv), totv + nv
            statics.append({"class": "TSStatic", "persistentId": pid(), "__parent": "generated",
                            "position": [ox, oy, 0], "shapeName": f"{LP}/art/shapes/generated/{fn}",
                            "collisionType": col, "decalType": "Visible Mesh" if suffix == "d" else "None",
                            "useInstanceRenderData": True})
    print(f"  {len(statics)} shapes, {totv/1e6:.2f}M verts (max {maxv} per shape)")

    # ---- materials
    write_json(os.path.join(L, "art", "terrains", "main.materials.json"), terrain_materials())
    write_json(os.path.join(L, "art", "road", "main.materials.json"), road_materials())
    write_json(os.path.join(SH, "main.materials.json"), static_materials())
    write_json(os.path.join(L, "art", "shapes", "groundcover", "main.materials.json"), grass_materials())
    write_json(os.path.join(L, "art", "shapes", "trees", "main.materials.json"), vend["materials"])

    # ---- forest
    items = dict(vend["items"])
    items["tw_lamp"] = {"name": "tw_lamp", "internalName": "tw_lamp", "class": "TSForestItemData",
                        "shapeFile": "/assets/meshes/props/urban/lighting/s_lamp_post_street_single_01.dae",
                        "radius": 0.2, "windScale": 0}
    items["tw_pole"] = {"name": "tw_pole", "internalName": "tw_pole", "class": "TSForestItemData",
                        "shapeFile": "/assets/meshes/props/assembly_kit/ak_wood_pole_old_001/ak_root_wood_pole_old_001.dae",
                        "radius": 0.2, "windScale": 0}
    write_json(os.path.join(L, "art", "forest", "managedItemData.json"), items)
    for typ, lst in forest.inst.items():
        write_items(os.path.join(L, "forest", f"{typ}.forest4.json"), lst)

    # ---- scene tree
    write_items(os.path.join(L, "main", "items.level.json"),
                [{"name": "MissionGroup", "class": "SimGroup", "persistentId": pid(), "enabled": "1"}])
    write_items(os.path.join(MG, "items.level.json"),
                [{"name": n, "class": "SimGroup", "persistentId": pid(), "__parent": "MissionGroup"}
                 for n in ("level_objects", "PlayerDropPoints", "roads", "generated", "traffic_signals", "CameraBookmarks")])
    write_items(os.path.join(MG, "level_objects", "items.level.json"),
                [{"name": n, "class": "SimGroup", "persistentId": pid(), "__parent": "level_objects"}
                 for n in ("terrain", "sky_and_sun", "vegetation", "water")])
    write_items(os.path.join(MG, "level_objects", "terrain", "items.level.json"), [{
        "name": "theTerrain", "class": "TerrainBlock", "persistentId": pid(), "__parent": "terrain",
        "position": [TER_ORIGIN, TER_ORIGIN, zbase], "materialTextureSet": "twTerrainMaterialTextureSet",
        "maxHeight": maxh, "squareSize": SQ, "terrainFile": f"{LP}/theTerrain.ter", "baseTexSize": 1024,
        "castShadows": True}])
    sky = [json.loads(l) for l in open(os.path.join(HERE, "template_sky.json"), encoding="utf-8") if l.strip()]
    for o in sky:
        o["persistentId"] = pid()
        o["__parent"] = "sky_and_sun"
        if o["class"] == "TimeOfDay":
            o.update({"latitude": region.SUN_LAT, "longitude": region.SUN_LON, "axisTilt": 23.44, "time": 0.12, "play": False})
            o.pop("rotationMatrix", None)
        if o["class"] == "LevelInfo":
            o.update({"visibleDistance": 4000, "fogDensity": 0.0001, "fogColor": [0.72, 0.76, 0.82, 1]})
        if o["class"] == "ScatterSky":
            o.update({"skyBrightness": 32})
        if o["class"] == "CloudLayer":
            o.update({"coverage": 0.75})
    write_items(os.path.join(MG, "level_objects", "sky_and_sun", "items.level.json"), sky)
    gc = json.load(open(os.path.join(VENDOR, "groundcover.json")))
    write_items(os.path.join(MG, "level_objects", "vegetation", "items.level.json"), [
        {"name": "theForest", "class": "Forest", "persistentId": pid(), "__parent": "vegetation", "lodReflectScalar": 0.15},
        {"class": "ForestWindEmitter", "persistentId": pid(), "__parent": "vegetation", "position": [0, 0, 150]},
    ] + [dict(g, persistentId=pid(), __parent="vegetation") for g in gc])
    write_items(os.path.join(MG, "level_objects", "water", "items.level.json"), waterblocks)
    road_groups = []
    for g, objs in sorted(groups.items()):
        road_groups.append({"name": g, "class": "SimGroup", "persistentId": pid(), "__parent": "roads"})
        write_items(os.path.join(MG, "roads", g, "items.level.json"), objs)
    write_items(os.path.join(MG, "roads", "items.level.json"), road_groups)
    write_items(os.path.join(MG, "generated", "items.level.json"), statics)
    write_items(os.path.join(MG, "CameraBookmarks", "items.level.json"), [])
    write_items(os.path.join(MG, "traffic_signals", "items.level.json"), sig_statics)
    write_json(os.path.join(L, "signals.json"), sig_json)

    # ---- spawn points, in the left-hand lane of the nearest proper road
    drv_idx = SegIndex(cell=64.0)
    for p in pieces:
        if p.drivable and p.rank >= 2 and p.mat != "tw_dirt_road":
            for (ax, ay), (bx, by) in zip(p.pts, p.pts[1:]):
                drv_idx.add(ax, ay, bx, by, 0.0, p.idx)
    spawns, spawn_info = [], []
    for name, title, lat, lon in SPAWNS:
        x, y = proj(lat, lon)
        best = None
        for rad in range(0, 6):
            for dxi in range(-rad, rad + 1):
                for dyi in range(-rad, rad + 1):
                    d, s = drv_idx.nearest(x + dxi * 64, y + dyi * 64)
                    if s is not None:
                        dd = math.hypot((s[0] + s[2]) / 2 - x, (s[1] + s[3]) / 2 - y)
                        if best is None or dd < best[0]:
                            best = (dd, s)
            if best:
                break
        if not best:
            continue
        ax, ay, bx, by, _, ref = best[1]
        p = pieces[ref]
        dx, dy = bx - ax, by - ay
        Ld = math.hypot(dx, dy) or 1.0
        dx, dy = dx / Ld, dy / Ld
        sx, sy = (ax + bx) / 2, (ay + by) / 2
        if not p.oneway:
            sx, sy = sx - dy * p.width / 4, sy + dx * p.width / 4
        spawns.append({"name": name, "class": "SpawnSphere", "persistentId": pid(), "__parent": "PlayerDropPoints",
                       "position": [rnd(sx), rnd(sy), rnd(p.zf(sx, sy) + 0.6)],
                       "rotationMatrix": [-dy, dx, 0, -dx, -dy, 0, 0, 0, 1],        # rows = axes, car faces -y
                       "dataBlock": "SpawnSphereMarker", "enabled": "1", "radius": 1, "sphereWeight": "1",
                       "indoorWeight": "1", "outdoorWeight": "1", "homingCount": "0", "lockCount": "0",
                       "isAIControlled": "0"})
        spawn_info.append({"objectname": name, "translationId": title, "previews": [f"{LEVEL}_preview.png"]})
    write_items(os.path.join(MG, "PlayerDropPoints", "items.level.json"), spawns)

    # ---- preview image
    PW = 1024
    stp = TER_SIZE // PW
    pal = np.array([(104, 136, 78), (52, 52, 56), (160, 158, 150), (50, 84, 46), (128, 118, 102),
                    (90, 100, 80), (132, 156, 92)], dtype=np.uint8)
    img = pal[layer[::stp, ::stp]].astype(np.int32)
    blk = bld_mask.reshape(PW, stp, PW, stp).mean(axis=(1, 3)) > 0.25
    img[blk] = (150, 92, 80)
    rd = (road_mask.reshape(PW, stp, PW, stp).max(axis=(1, 3)) > 0) & ~blk
    img[rd & (layer[::stp, ::stp] == L_ASPHALT)] = (40, 40, 44)
    img[water_mask[::stp, ::stp].astype(bool)] = (60, 100, 150)
    write_png(os.path.join(L, f"{LEVEL}_preview.png"), img[::-1])

    write_json(os.path.join(L, "info.json"), {
        "title": region.TITLE,
        "description": "Tonbridge, Hildenborough and Sevenoaks, Kent: 16 x 16 km on the British National Grid. "
                       "Terrain, building heights, bridges and every tree from Environment Agency 1 m LIDAR; roads, "
                       "buildings and water from OpenStreetMap. UK markings, raised pavements, the Medway and the Darent. Drive on the left.",
        "previews": [f"{LEVEL}_preview.png"],
        "size": [int(TER_SIZE * SQ), int(TER_SIZE * SQ)],
        "biome": "Greensand Ridge, Medway and Darent valleys, Kent", "roads": "Full OSM road network",
        "suitablefor": "Freeroam, Traffic, Exploration",
        "features": "Tonbridge High Street, Sevenoaks High Street, Knole, River Medway, A21, A25, A26, A225, M25 J5",
        "authors": "Generated from OpenStreetMap contributors (ODbL), Environment Agency LIDAR (OGL v3), "
                   "HM Land Registry INSPIRE polygons (OGL v3, Crown copyright) and Mapillary street-level detections "
                   "(CC BY-SA) data",
        "defaultDate": {"year": 2026, "month": 6, "day": 21},
        "isAuxiliary": False, "supportsTraffic": True, "supportsTimeOfDay": True,
        "roadRules": {"rightHandDrive": True},
        "spawnPoints": spawn_info})
    write_json(os.path.join(L, "main.decals.json"), {"header": {"name": "DecalData File", "comments": "", "version": 1}, "instances": {}})

    print("stats:", json.dumps({k: (round(v) if isinstance(v, float) else v) for k, v in stats.items()}))
    print("zipping...")
    os.makedirs(os.path.dirname(OUT_ZIP) or ".", exist_ok=True)
    tmp = OUT_ZIP + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, _, files in os.walk(BUILD):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, BUILD).replace("\\", "/"))
    os.replace(tmp, OUT_ZIP)
    print(f"done in {time.time()-t0:.0f}s -> {OUT_ZIP} ({os.path.getsize(OUT_ZIP)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
