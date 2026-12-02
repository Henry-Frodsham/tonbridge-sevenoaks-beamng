"""Build a BeamNG.drive level of Royal Tunbridge Wells from ./cache (see fetch.py).

usage: python build.py [output.zip]

Only vanilla content is referenced: /assets/... textures and meshes, plus a few
shapes/textures that live inside vanilla levels (template, east_coast_usa).
Map data (c) OpenStreetMap contributors, ODbL. Elevation: EU-DEM via OpenTopoData.
"""
import json, math, os, sys, struct, zlib, zipfile, uuid, hashlib, time, random, shutil
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
VENDOR = os.path.join(HERE, "vendor")
BUILD = os.path.join(HERE, "build")
LEVEL = "tunbridge_wells"
LP = f"/levels/{LEVEL}"
OUT_ZIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, LEVEL + ".zip")

# ----------------------------------------------------------------------------- world
LAT0, LON0 = 51.1324, 0.2637
R_EARTH = 6378137.0
M_PER_DEG_LAT = math.pi * R_EARTH / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))
TER_SIZE = 4096
SQ = 2.0
TER_ORIGIN = -TER_SIZE * SQ / 2.0
LIMIT = 3950.0
TILE = 256.0
TOWN_CENTRE = (-120.0, -60.0)       # roughly Mount Pleasant / Vale Road

L_GRASS, L_ASPHALT, L_CONCRETE, L_FOREST, L_GRAVEL, L_MUD, L_FIELD = range(7)
TERRAIN_MATS = ["tw_grass", "tw_asphalt", "tw_concrete", "tw_forest", "tw_gravel", "tw_mud", "tw_field"]


def proj(lat, lon):
    return ((lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT)


def pid():
    return str(uuid.uuid4())


def rnd(v, n=3):
    return round(float(v), n)


def hsh(s):
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)


def load(name):
    p = os.path.join(CACHE, name + ".json")
    if not os.path.exists(p):
        print(f"  (missing {name}.json, skipping)")
        return []
    return json.load(open(p, encoding="utf-8"))["elements"]


def inb(x, y, lim=LIMIT):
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
    y0 = max(int(math.ceil(min(ys) - 0.5)), 0)
    y1 = min(int(math.floor(max(ys) - 0.5)), TER_SIZE - 1)
    m = len(P)
    edges = [(P[k], P[(k + 1) % m]) for k in range(m) if P[k][1] != P[(k + 1) % m][1]]
    for row in range(y0, y1 + 1):
        yc = row + 0.5
        xs = []
        for (ax, ay), (bx, by) in edges:
            if (ay <= yc < by) or (by <= yc < ay):
                xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            c0 = max(int(math.ceil(xs[k] - 0.5)), 0)
            c1 = min(int(math.floor(xs[k + 1] - 0.5)), TER_SIZE - 1)
            if c1 >= c0:
                arr[row, c0:c1 + 1] = value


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


def outer_rings(el):
    if el["type"] == "way":
        g = [p for p in (el.get("geometry") or []) if p]
        if len(g) >= 4 and (g[0]["lat"], g[0]["lon"]) == (g[-1]["lat"], g[-1]["lon"]):
            return [[proj(p["lat"], p["lon"]) for p in g[:-1]]]
        return []
    segs = []
    for m in el.get("members", []):
        if m.get("role") == "outer" and m.get("geometry"):
            segs.append([(p["lat"], p["lon"]) for p in m["geometry"] if p])
    return [[proj(a, b) for a, b in r[:-1]] for r in join_rings(segs)]


def way_pts(el):
    return [proj(g["lat"], g["lon"]) for g in (el.get("geometry") or []) if g]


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

    def get(self, x, y, visual=False):
        k = (int(math.floor(x / TILE)), int(math.floor(y / TILE)))
        if k not in self.t:
            self.t[k] = (Mesh(), Mesh())
        return self.t[k][1 if visual else 0], k[0] * TILE + TILE / 2, k[1] * TILE + TILE / 2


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


def load_heightmap():
    fn = "elevation_50.json" if os.path.exists(os.path.join(CACHE, "elevation_50.json")) else "elevation.json"
    e = json.load(open(os.path.join(CACHE, fn)))
    n, step, ext = e["n"], e["step"], e["extent"]
    G = np.array(e["elevation"], dtype=np.float64).reshape(n, n)
    passes = 2 if step < 75 else 1
    for _ in range(passes):
        Gp = np.pad(G, 1, mode="edge")
        G = (4 * G + Gp[:-2, 1:-1] + Gp[2:, 1:-1] + Gp[1:-1, :-2] + Gp[1:-1, 2:]) / 8.0
    src = -ext + np.arange(n) * step
    dst = TER_ORIGIN + np.arange(TER_SIZE) * SQ
    W = catmull_matrix(src, dst)
    print(f"  elevation grid {fn} ({n}x{n} @ {step} m)")
    return (W @ G @ W.T).astype(np.float32)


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
    for pts, half, blend in corridors:
        rs = resample(pts, 4.0)
        if len(rs) < 2:
            continue
        h0 = np.array([bilinear(H, x, y) for x, y in rs])
        k = 6
        if len(h0) > 3:
            pad = np.pad(h0, k, mode="edge")
            hs_ = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
            w = np.clip(np.minimum(np.arange(len(h0)), np.arange(len(h0))[::-1]) / 6.0, 0, 1)
            hs_ = h0 * (1 - w) + hs_ * w           # ends pinned so neighbouring pieces agree
        else:
            hs_ = h0
        R = half + blend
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
            t = np.clip(((XX - ax) * dx + (YY - ay) * dy) / L2, 0, 1)
            d = np.hypot(XX - (ax + t * dx), YY - (ay + t * dy))
            wgt = np.clip((R - d) / blend, 0, 1)
            wgt = wgt * wgt * (3 - 2 * wgt)
            h = hs_[i] + t * (hs_[i + 1] - hs_[i])
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            num[sl] += wgt * h
            den[sl] += wgt
            np.maximum(amax[sl], wgt, out=amax[sl])
    target = np.where(den > 1e-6, num / np.maximum(den, 1e-6), H)
    return (H * (1 - amax) + target * amax).astype(np.float32)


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
    "track": (3.0, "tw_dirt_road", 10, True, 0),
}
UNPAVED = {"gravel", "dirt", "unpaved", "ground", "grass", "fine_gravel", "compacted", "earth", "mud", "sand"}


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
    n = int(8192 / 32)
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
    ways = [el for el in load("highways") if el["type"] == "way" and el.get("tags", {}).get("highway") in ROAD
            and el["tags"].get("area") != "yes"]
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
        if t.get("surface") in UNPAVED:
            mat = "tw_dirt_road"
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
            p = proj(g["lat"], g["lon"])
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
                        p.centre = math.hypot(mid[0] - TOWN_CENTRE[0], mid[1] - TOWN_CENTRE[1])
                        L, R = sidewalk_sides(t)
                        eligible = (p.urban and 2 <= rank <= 7 and hw not in ("trunk", "motorway")
                                    and not hw.endswith("_link") and mat != "tw_dirt_road")
                        p.pave_l = L if L is not None else eligible
                        p.pave_r = R if R is not None else eligible
                        if hw in ("service", "track", "pedestrian", "motorway", "trunk"):
                            p.pave_l = bool(L)
                            p.pave_r = bool(R)
                        p.pw = 2.2 if rank >= 5 else 1.8
                        p.rural_hedge = ((not p.urban) and 3 <= rank <= 7 and hw not in ("trunk", "motorway")
                                         and not hw.endswith("_link"))
                        pieces.append(p)
                    start = i
    print(f"  {len(ways)} ways -> {len(pieces)} road pieces")
    return pieces, nodepos


# ----------------------------------------------------------------------------- decal helpers
def decal(parent, mat, nodes, prio, tex_len, extra=None):
    o = {"class": "DecalRoad", "persistentId": pid(), "__parent": parent, "position": nodes[0][:3],
         "material": mat, "improvedSpline": True, "breakAngle": 3, "renderPriority": prio,
         "textureLength": tex_len, "distanceFade": [1000, 400], "startEndFade": [0, 0],
         "decalBias": 0.0015, "nodes": nodes}
    if extra:
        o.update(extra)
    return o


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
    add(pbr("tw_hedge", "/assets/materials/tree/beech/t_beech_blocker", "t_beech_blocker", tint=(0.62, 0.75, 0.5)))
    add(pbr("tw_fence", f"{T}/wood/wood_rough", "t_wood_rough", has_ao=False, nm=False, rough=False))
    add(pbr("tw_rail", f"{T}/metal/metal_galvanized", "t_metal_galvanized_01", has_ao=False, nm=False, rough=False,
            tint=(0.45, 0.42, 0.4)))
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
        if m["name"] not in ("tw_windows", "tw_ind_windows", "tw_hedge"):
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
    return {m["name"]: m for m in [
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


def choose_style(t, area, key, cx, cy, dens):
    b = t.get("building", "yes")
    r = random.Random(hsh(key))
    s = Style()
    dist_c = math.hypot(cx - TOWN_CENTRE[0], cy - TOWN_CENTRE[1])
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
        if villa and dist_c < 1800 and pick_ < 0.45:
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
    if lv:
        s.floors = max(1, int(round(lv)))
    s.wall_h = s.floors * s.fh + 0.3
    if h:
        s.wall_h = max(2.5, h * (0.75 if s.rooftype == "pitched" else 1.0))
        s.floors = max(1, int(s.wall_h / s.fh))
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


def add_building(tiles, ring, t, key, hs, density, roads_idx, stats):
    area = signed_area(ring)
    if area < 0:
        ring = ring[::-1]
        area = -area
    cx, cy = centroid(ring)
    st = choose_style(t, area, key, cx, cy, density_at(density, cx, cy))
    r = random.Random(hsh(key) ^ 0x5bd1)
    meshC, ox, oy = tiles.get(cx, cy)
    meshV, _, _ = tiles.get(cx, cy, visual=True)
    zs = [hs(x, y) for x, y in ring]
    zmin, zmax = min(zs), max(zs)
    ground = zmin
    base = zmin - 1.2
    eave = max(ground + st.wall_h, zmax + 2.2)
    P = [(x - ox, y - oy) for x, y in ring]
    n = len(P)
    roof_base = eave - 0.5 if st.parapet else eave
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
        if n == 4 and area < 600:
            p = P[:]
            e = [math.hypot(p[(i + 1) % 4][0] - p[i][0], p[(i + 1) % 4][1] - p[i][1]) for i in range(4)]
            if e[0] + e[2] < e[1] + e[3]:
                p = p[1:] + p[:1]
            short = min(math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]), math.hypot(p[0][0] - p[3][0], p[0][1] - p[3][1]))
            longl = min(math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), math.hypot(p[3][0] - p[2][0], p[3][1] - p[2][1]))
            rh = min(short * 0.5 * slope, 5.5)
            m1 = ((p[1][0] + p[2][0]) / 2, (p[1][1] + p[2][1]) / 2)
            m3 = ((p[3][0] + p[0][0]) / 2, (p[3][1] + p[0][1]) / 2)
            hip = (r.random() < 0.45 or st.kind == "commercial") and longl > short * 1.05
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
        if not done:
            minw = math.sqrt(area) * 0.5
            for d in (min(4.0, minw * 0.45), min(2.5, minw * 0.3), 1.2):
                inner = inset_polygon(P, d) if n <= 40 else None
                if inner:
                    rh = d * slope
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
                if st.door and f == 0 and k == front and j == nwin // 2:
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
    for (x, y), (nx, ny) in zip(pts, ns):
        I.append((x + nx * inner - ox, y + ny * inner - oy))
        O.append((x + nx * outer - ox, y + ny * outer - oy))
        ZB.append(z_of(x, y))
    sgn = 1 if outer > inner else -1
    s = 0.0
    for k in range(len(pts) - 1):
        L = math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
        zt0, zt1 = ZB[k] + z_top_rel, ZB[k + 1] + z_top_rel
        zb0, zb1 = ZB[k] - skirt, ZB[k + 1] - skirt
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
            mesh.poly(mat_side, [(a[0], a[1], ZB[k] - skirt), (d[0], d[1], ZB[k] - skirt), (d[0], d[1], ZB[k] + z_top_rel),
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
    ("spawn_default", "Town centre (Mount Pleasant)", 51.1318, 0.2633),
    ("spawn_pantiles", "The Pantiles", 51.1268, 0.2597),
    ("spawn_common", "Tunbridge Wells Common (A26)", 51.1352, 0.2580),
    ("spawn_rvp", "Royal Victoria Place", 51.1372, 0.2655),
    ("spawn_dunorlan", "Pembury Road / Dunorlan Park", 51.1352, 0.2825),
    ("spawn_northfarm", "North Farm estate", 51.1525, 0.2790),
    ("spawn_southborough", "Southborough", 51.1590, 0.2565),
    ("spawn_rusthall", "Rusthall", 51.1310, 0.2285),
    ("spawn_a21", "A21 Pembury bypass", 51.1470, 0.3060),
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

    # ---- buildings first: their density decides what counts as "urban"
    print("buildings: parse...")
    brings = []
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
                brings.append((ring, t, f"{el['type']}{el['id']}"))
    density = density_grid(brings)
    print(f"  {len(brings)} building footprints")

    print("roads: parse...")
    pieces, nodepos = build_pieces(density)
    carriage = SegIndex()
    for p in pieces:
        if p.hw != "pedestrian":
            for (ax, ay), (bx, by) in zip(p.pts, p.pts[1:]):
                carriage.add(ax, ay, bx, by, p.width / 2, p.idx)

    # ---- landuse + water polygons
    lu_items, parks, hedged_edges, water_polys = [], [], {}, []
    for el in load("landuse"):
        t = el.get("tags", {})
        val = next((m for (k, v), m in LANDUSE.items() if t.get(k) == v), None)
        for ring in outer_rings(el):
            if not any(inb(x, y) for x, y in ring):
                continue
            if val is not None:
                lu_items.append((abs(signed_area(ring)), ring, val))
            if any(t.get(k) == v for k, v in PARKISH):
                parks.append(ring)
            if any(t.get(k) == v for k, v in HEDGED):
                for i in range(len(ring)):
                    a, b = ring[i], ring[(i + 1) % len(ring)]
                    ka, kb = (round(a[0], 1), round(a[1], 1)), (round(b[0], 1), round(b[1], 1))
                    hedged_edges[(min(ka, kb), max(ka, kb))] = (a, b)
    for el in load("water"):
        t = el.get("tags", {})
        if (t.get("natural") == "water" or t.get("landuse") in ("reservoir", "basin")) and \
                t.get("water") not in ("river", "stream", "canal", "ditch", "drain"):
            for ring in outer_rings(el):
                ring = clean_ring(ring)
                if len(ring) >= 3 and all(inb(x, y, LIMIT - 50) for x, y in ring) and 120 < abs(signed_area(ring)) < 400000:
                    water_polys.append(ring)
    print(f"  {len(lu_items)} landuse polys, {len(parks)} parks, {len(water_polys)} lakes/ponds, {len(hedged_edges)} field edges")

    # ---- terrain
    print("terrain: heightmap + corridor flattening...")
    H = load_heightmap()
    corridors = []
    for p in pieces:
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        corridors.append((p.pts, p.width / 2 + pave + 0.8, 7.0 if p.rank >= 3 else 4.0))
    rails = []
    for el in load("railways"):
        t = el.get("tags", {})
        if el["type"] != "way" or t.get("tunnel") == "yes":
            continue
        pts = [q for q in way_pts(el) if inb(*q)]
        if len(pts) >= 2:
            bridge = t.get("bridge") == "yes"
            rails.append((pts, bridge))
            if not bridge:
                corridors.append((pts, 3.5, 6.0))
    H = flatten_corridors(H, corridors)
    print(f"  flattened {len(corridors)} corridors")
    water_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    waterblocks = []
    wb_tpl = json.loads(open(os.path.join(VENDOR, "waterblock.json")).read())
    for ring in water_polys:
        lvl = min(bilinear(H, x, y) for x, y in resample(ring + [ring[0]], 3.0)) - 0.4
        xs = [q[0] for q in ring]
        ys = [q[1] for q in ring]
        i0 = max(int((min(xs) - TER_ORIGIN) / SQ) - 2, 0)
        i1 = min(int((max(xs) - TER_ORIGIN) / SQ) + 3, TER_SIZE - 1)
        j0 = max(int((min(ys) - TER_ORIGIN) / SQ) - 2, 0)
        j1 = min(int((max(ys) - TER_ORIGIN) / SQ) + 3, TER_SIZE - 1)
        sub = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
        fill_polygon(sub, ring, 1)
        box = sub[j0:j1 + 1, i0:i1 + 1].astype(bool)
        if box.sum() < 6:
            continue
        inner = box.copy()
        for _ in range(2):
            e = inner.copy()
            e[1:, :] &= inner[:-1, :]
            e[:-1, :] &= inner[1:, :]
            e[:, 1:] &= inner[:, :-1]
            e[:, :-1] &= inner[:, 1:]
            inner = e
        Hs = H[j0:j1 + 1, i0:i1 + 1]
        Hs[box] = np.minimum(Hs[box], lvl - 1.6)
        Hs[inner] = np.minimum(Hs[inner], lvl - 3.5)
        water_mask[j0:j1 + 1, i0:i1 + 1] |= box.astype(np.uint8)
        wb = dict(wb_tpl)
        wb.update({"name": f"lake_{len(waterblocks)}", "persistentId": pid(), "__parent": "water",
                   "position": [rnd((min(xs) + max(xs)) / 2), rnd((min(ys) + max(ys)) / 2), rnd(lvl - 1.5)],
                   "rotationMatrix": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                   "scale": [rnd(max(xs) - min(xs) + 8), rnd(max(ys) - min(ys) + 8), 3],
                   "baseColor": [40, 70, 60, 255]})
        waterblocks.append(wb)
    print(f"  {len(waterblocks)} water bodies carved")
    hmin, hmax = float(H.min()), float(H.max())
    zbase = math.floor(hmin) - 5.0
    maxh = math.ceil(hmax - zbase) + 10.0
    Q = np.clip(np.round((H - zbase) / maxh * 65535.0), 0, 65535).astype("<u2")
    Hq = Q.astype(np.float32) / 65535.0 * maxh + zbase

    def hs(x, y):
        return bilinear(Hq, x, y)
    print(f"  elevation {hmin:.1f}..{hmax:.1f} m")

    # ---- layer map + masks
    print("terrain: painting...")
    layer = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    for _, ring, val in sorted(lu_items, key=lambda it: -it[0]):
        fill_polygon(layer, ring, val)
    layer[water_mask.astype(bool)] = L_MUD
    for pts, bridge in rails:
        if not bridge:
            fill_thick_line(layer, pts, 5.0, L_GRAVEL)
    road_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    for p in pieces:
        v = L_GRAVEL if p.mat == "tw_dirt_road" else (L_CONCRETE if p.mat == "tw_paving" else L_ASPHALT)
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        if pave:
            fill_thick_line(layer, p.pts, p.width + 2 * pave + 0.5, L_CONCRETE)
        fill_thick_line(layer, p.pts, p.width + 0.6, v)
        fill_thick_line(road_mask, p.pts, p.width + 2 * pave + 1.5, 1)
    bld_mask = np.zeros((TER_SIZE, TER_SIZE), dtype=np.uint8)
    for ring, _, _ in brings:
        fill_polygon(bld_mask, ring, 1)
    bld_d1 = dilate(bld_mask, 1)
    bld_d2 = dilate(bld_d1, 1)

    tiles = Tiles()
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

    def mk(x, y, w):
        return [rnd(x), rnd(y), rnd(hs(x, y)), w]
    for p in pieces:
        extra = {}
        if p.drivable:
            extra = {"drivability": 1.0 if p.mat != "tw_dirt_road" else 0.4, "oneWay": bool(p.oneway),
                     "lanesLeft": 0 if p.oneway else 1, "lanesRight": max(1, p.lanes if p.oneway else 1)}
        groups["roads_" + p.hw].append(decal("roads_" + p.hw, p.mat, [mk(x, y, p.width) for x, y in p.pts], p.prio,
                                             16 if p.mat != "tw_paving" else 5, extra=extra))
        stats["road_decals"] += 1
        if p.mat == "tw_dirt_road" or p.hw in ("service", "track", "pedestrian"):
            continue
        rs = resample(p.pts, 3.0)
        if not p.oneway and p.rank >= 5 and p.lanes != 1 and p.width >= 6:
            keep = [not carriage.inside(x, y, 0.2, exclude=p.idx) for x, y in rs]
            for run in runs_where(rs, keep):
                groups["markings"].append(decal("markings", "tw_line_dashed", [mk(x, y, 0.15) for x, y in run], 20, 12))
                stats["centre_lines"] += 1
        if p.oneway and p.lanes >= 2 and not p.roundabout:
            for li in range(1, p.lanes):
                ln = offset_line(rs, -p.width / 2 + li * p.width / p.lanes)
                keep = [not carriage.inside(x, y, 0.2, exclude=p.idx) for x, y in ln]
                for run in runs_where(ln, keep):
                    groups["markings"].append(decal("markings", "tw_line_dashed", [mk(x, y, 0.15) for x, y in run], 20, 9))
        if p.rank >= 6 and not p.urban:
            for sgn in (1, -1):
                ln = offset_line(rs, sgn * (p.width / 2 - 0.3))
                keep = [not carriage.inside(x, y, 0.1, exclude=p.idx) for x, y in ln]
                for run in runs_where(ln, keep):
                    groups["markings"].append(decal("markings", "tw_line_white", [mk(x, y, 0.12) for x, y in run], 20, 8))
        elif p.urban and p.rank >= 2 and (p.centre < 1300 or (p.rank >= 5 and p.centre < 2200)):
            for sgn in (1, -1):
                ln = offset_line(rs, sgn * (p.width / 2 - 0.3))
                keep = [not carriage.inside(x, y, 0.4, exclude=p.idx) for x, y in ln]
                for run in runs_where(ln, keep):
                    if polyline_len(run) >= 4:
                        groups["markings"].append(decal("markings", "tw_line_yellow_double",
                                                        [mk(x, y, 0.32) for x, y in run], 21, 4))
                        stats["yellow_lines"] += 1
    # give-way / stop lines where a minor road meets a major one
    for nid, ends in node_ends.items():
        drv = [(p, e) for p, e in ends if p.drivable and p.hw != "track"]
        if len(drv) < 2:
            continue
        score = lambda p: p.rank + (10 if p.roundabout else 0)
        top = max(score(p) for p, _ in drv)
        majors = [p for p, _ in drv if score(p) == top]
        if len(drv) < 3 and not any(p.roundabout for p in majors):
            continue
        maj_half = max(p.width for p in majors) / 2
        for p, at_end in drv:
            if score(p) >= top or p.roundabout or p.tags.get("service") in ("driveway", "parking_aisle"):
                continue
            if p.oneway and not at_end:
                continue
            if polyline_len(p.pts) < maj_half + 4:
                continue
            pt, d = point_at_dist_from_end(p.pts, maj_half + 0.8, from_end=at_end)
            if pt is None:
                continue
            lx, ly = -d[1], d[0]
            if p.oneway:
                a = (pt[0] - lx * (p.width / 2 - 0.2), pt[1] - ly * (p.width / 2 - 0.2))
            else:
                a = (pt[0] + lx * 0.15, pt[1] + ly * 0.15)
            b = (pt[0] + lx * (p.width / 2 - 0.2), pt[1] + ly * (p.width / 2 - 0.2))
            lines = [("tw_line_white", 0.0, 0.3)] if nid in signals else [("tw_line_dashed", 0.0, 0.22), ("tw_line_dashed", 0.6, 0.22)]
            for mat, back, wdt in lines:
                aa = (a[0] - d[0] * back, a[1] - d[1] * back)
                bb = (b[0] - d[0] * back, b[1] - d[1] * back)
                groups["markings"].append(decal("markings", mat, [mk(*aa, wdt), mk(*bb, wdt)], 22, 1.2))
            stats["junction_lines"] += 1
    # crossings
    node_piece = {}
    for p in pieces:
        for i, n in enumerate(p.nids):
            if n is not None and n not in node_piece:
                node_piece[n] = (p, i)
    for nid, t in pt_tags.items():
        if t.get("highway") != "crossing" or nid not in node_piece:
            continue
        p, i = node_piece[nid]
        if not p.drivable or p.hw in ("service", "track"):
            continue
        a = p.pts[max(i - 1, 0)]
        b = p.pts[min(i + 1, len(p.pts) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        Ld = math.hypot(dx, dy) or 1.0
        dx, dy = dx / Ld, dy / Ld
        cx_, cy_ = p.pts[i]
        lx, ly = -dy, dx
        hw2 = p.width / 2 - 0.2
        kind = t.get("crossing_ref") or t.get("crossing", "")
        if kind in ("zebra", "marked", "uncontrolled"):
            groups["markings"].append(decal("markings", "tw_zebra", [mk(cx_ - lx * hw2, cy_ - ly * hw2, 2.6),
                                                                     mk(cx_ + lx * hw2, cy_ + ly * hw2, 2.6)], 23, 5))
            stats["zebras"] += 1
        elif kind in ("traffic_signals", "pelican", "puffin", "toucan"):
            for off in (-1.4, 1.4):
                groups["markings"].append(decal("markings", "tw_line_dashed",
                                                [mk(cx_ - lx * hw2 + dx * off, cy_ - ly * hw2 + dy * off, 0.25),
                                                 mk(cx_ + lx * hw2 + dx * off, cy_ + ly * hw2 + dy * off, 0.25)], 22, 0.8))
            stats["signal_crossings"] += 1
    for nid, t in pt_tags.items():
        if t.get("highway") == "mini_roundabout" and nid in nodepos and inb(*nodepos[nid]):
            x, y = nodepos[nid]
            ring_ = [mk(x + 1.5 * math.cos(a * math.pi / 6), y + 1.5 * math.sin(a * math.pi / 6), 0.3) for a in range(12)]
            groups["markings"].append(decal("markings", "tw_line_white", ring_, 22, 2, extra={"looped": True}))
            stats["mini_roundabouts"] += 1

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
                strip_mesh(tiles, run, hs, p.width / 2 * side, (p.width / 2 + p.pw) * side, 0.12, "tw_pavement", "tw_kerb",
                           skirt=0.25, top_scale=1.5, uv_side_scale=1.0)
                stats["pavement_m"] += polyline_len(run)
                acc = lamp_rng.uniform(0, 20)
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
                    forest.add("tw_lamp", lx, ly, hs(lx, ly) + 0.1, 1.0, rot=[-ry, -rx, 0, rx, -ry, 0, 0, 0, 1])
                    stats["lamps"] += 1

    # ---- hedges, walls, fences
    print("streets: hedges, walls, fences...")
    hedge_rng = random.Random(99)

    def hedge(pts, height=1.9, thick=0.9, trees=False):
        rs = resample(pts, 4.0)
        keep = [not carriage.inside(x, y, thick / 2 + 0.3) and not mask_at(bld_mask, x, y) and not mask_at(water_mask, x, y)
                for x, y in rs]
        for run in runs_where(rs, keep):
            if polyline_len(run) < 4:
                continue
            strip_mesh(tiles, run, hs, -thick / 2, thick / 2, height, "tw_hedge", "tw_hedge", skirt=0.3,
                       top_scale=2.5, uv_side_scale=2.5)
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
        elif t.get("natural") == "tree_row":
            for x, y in resample(pts, 8.0):
                if not carriage.inside(x, y, 1.5) and not mask_at(bld_d1, x, y):
                    forest.add(pick(rng, "street"), x, y, hs(x, y) - 0.1, rng.uniform(0.85, 1.15), rng=rng)
    for p in pieces:
        if p.rural_hedge:
            for side in (1, -1):
                ln = offset_line(resample(p.pts, 4.0), (p.width / 2 + 1.6) * side)
                keep = [layer[px_index(x, y)] != L_FOREST and not mask_at(bld_d1, x, y) for x, y in ln]
                for run in runs_where(ln, keep):
                    hedge(run, 2.2, 1.1, trees=True)
    for a, b in hedged_edges.values():
        if inb(*a) and inb(*b):
            hedge([a, b], 2.0, 1.0, trees=True)

    # ---- railways: ballast decal + rails
    for pts, bridge in rails:
        if bridge:
            continue
        rs = resample(pts, 4.0)
        for c0 in range(0, len(rs) - 1, 150):
            chunk = rs[c0:c0 + 151]
            groups["railways"].append(decal("railways", "tw_rail_ballast", [mk(x, y, 3.4) for x, y in chunk], 9, 6))
            for off in (-0.72, 0.72):
                strip_mesh(tiles, chunk, hs, off - 0.04, off + 0.04, 0.17, "tw_rail", "tw_rail", skirt=0.05,
                           caps=False, top_scale=1.0)
        stats["rail_m"] += polyline_len(pts)

    # ---- buildings
    print("buildings: meshes...")
    for ring, t, key in brings:
        add_building(tiles, ring, t, key, hs, density, carriage, stats)

    # ---- vegetation
    print("vegetation...")
    veg_rng = random.Random(4242)
    blocked = (road_mask | bld_d1 | water_mask).astype(bool)
    forest_px = layer == L_FOREST
    step = int(9.0 / SQ)
    for j in range(0, TER_SIZE, step):
        for i in range(0, TER_SIZE, step):
            if not forest_px[j, i]:
                continue
            x = TER_ORIGIN + i * SQ + veg_rng.uniform(-3.5, 3.5)
            y = TER_ORIGIN + j * SQ + veg_rng.uniform(-3.5, 3.5)
            if not inb(x, y) or mask_at(blocked, x, y):
                continue
            forest.add(pick(veg_rng, "wood"), x, y, hs(x, y) - 0.2, veg_rng.uniform(0.75, 1.25), rng=veg_rng)
            stats["woodland_trees"] += 1
            if veg_rng.random() < 0.35:
                ux, uy = x + veg_rng.uniform(-4, 4), y + veg_rng.uniform(-4, 4)
                if not mask_at(blocked, ux, uy):
                    forest.add(pick(veg_rng, "under"), ux, uy, hs(ux, uy) - 0.1, veg_rng.uniform(0.7, 1.3), rng=veg_rng)
    for ring in parks:
        nt = int(abs(signed_area(ring)) / 900)
        if nt <= 0:
            continue
        xs = [q[0] for q in ring]
        ys = [q[1] for q in ring]
        for _ in range(nt * 3):
            if nt <= 0:
                break
            x, y = veg_rng.uniform(min(xs), max(xs)), veg_rng.uniform(min(ys), max(ys))
            if point_in_poly(x, y, ring) and not mask_at(blocked, x, y) and not forest_px[px_index(x, y)]:
                forest.add(pick(veg_rng, "park"), x, y, hs(x, y) - 0.2, veg_rng.uniform(0.85, 1.2), rng=veg_rng)
                stats["park_trees"] += 1
                nt -= 1
    gstep = int(16 / SQ)
    for j in range(0, TER_SIZE, gstep):
        for i in range(0, TER_SIZE, gstep):
            x = TER_ORIGIN + i * SQ + veg_rng.uniform(-7, 7)
            y = TER_ORIGIN + j * SQ + veg_rng.uniform(-7, 7)
            if not inb(x, y):
                continue
            d = density_at(density, x, y)
            if d < 0.05 or d > 0.45 or veg_rng.random() > 0.55:
                continue
            if mask_at(blocked, x, y) or mask_at(bld_d2, x, y) or layer[px_index(x, y)] in (L_CONCRETE, L_ASPHALT, L_FOREST):
                continue
            forest.add(pick(veg_rng, "garden"), x, y, hs(x, y) - 0.1, veg_rng.uniform(0.7, 1.15), rng=veg_rng)
            stats["garden_trees"] += 1
    for e in points:
        t = e.get("tags", {})
        if t.get("natural") == "tree" and e["type"] == "node":
            x, y = proj(e["lat"], e["lon"])
            if inb(x, y) and not carriage.inside(x, y, 0.8) and not mask_at(bld_mask, x, y):
                forest.add(pick(veg_rng, "street"), x, y, hs(x, y) - 0.1, veg_rng.uniform(0.85, 1.15), rng=veg_rng)
                stats["osm_trees"] += 1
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
    for (tx, ty), (mc, mv) in sorted(tiles.t.items()):
        ox, oy = tx * TILE + TILE / 2, ty * TILE + TILE / 2
        for mesh, suffix, col in ((mc, "c", "Visible Mesh"), (mv, "v", "None")):
            if not mesh.parts:
                continue
            fn = f"t{tx+20:02d}_{ty+20:02d}{suffix}.dae"
            write_dae(os.path.join(SH, fn), mesh)
            nv = mesh.nverts()
            maxv, totv = max(maxv, nv), totv + nv
            statics.append({"class": "TSStatic", "persistentId": pid(), "__parent": "generated",
                            "position": [ox, oy, 0], "shapeName": f"{LP}/art/shapes/generated/{fn}",
                            "collisionType": col, "decalType": "None", "useInstanceRenderData": True})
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
    write_json(os.path.join(L, "art", "forest", "managedItemData.json"), items)
    for typ, lst in forest.inst.items():
        write_items(os.path.join(L, "forest", f"{typ}.forest4.json"), lst)

    # ---- scene tree
    write_items(os.path.join(L, "main", "items.level.json"),
                [{"name": "MissionGroup", "class": "SimGroup", "persistentId": pid(), "enabled": "1"}])
    write_items(os.path.join(MG, "items.level.json"),
                [{"name": n, "class": "SimGroup", "persistentId": pid(), "__parent": "MissionGroup"}
                 for n in ("level_objects", "PlayerDropPoints", "roads", "generated", "CameraBookmarks")])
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
            o.update({"latitude": 51.13, "longitude": 0.26, "axisTilt": 23.44, "time": 0.12, "play": False})
            o.pop("rotationMatrix", None)
        if o["class"] == "LevelInfo":
            o.update({"visibleDistance": 3500, "fogDensity": 0.00012, "fogColor": [0.72, 0.76, 0.82, 1]})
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
                       "position": [rnd(sx), rnd(sy), rnd(hs(sx, sy) + 0.6)],
                       "rotationMatrix": [-dy, -dx, 0, dx, -dy, 0, 0, 0, 1],
                       "dataBlock": "SpawnSphereMarker", "enabled": "1", "radius": 1, "sphereWeight": "1",
                       "indoorWeight": "1", "outdoorWeight": "1", "homingCount": "0", "lockCount": "0",
                       "isAIControlled": "0"})
        spawn_info.append({"objectname": name, "translationId": title, "previews": ["tunbridge_wells_preview.png"]})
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
    write_png(os.path.join(L, "tunbridge_wells_preview.png"), img[::-1])

    write_json(os.path.join(L, "info.json"), {
        "title": "Royal Tunbridge Wells",
        "description": "Royal Tunbridge Wells, Kent, generated from OpenStreetMap and EU-DEM elevation: the full road "
                       "network with UK markings, raised pavements, ~16k buildings, woods, gardens and hedgerows. Drive on the left.",
        "previews": ["tunbridge_wells_preview.png"],
        "size": [int(TER_SIZE * SQ), int(TER_SIZE * SQ)],
        "biome": "Temperate English spa town, High Weald", "roads": "Full OSM road network",
        "suitablefor": "Freeroam, Traffic, Exploration", "features": "Pantiles, Mount Pleasant, A26, A264, A21",
        "authors": "Generated from OpenStreetMap contributors (ODbL) data",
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
