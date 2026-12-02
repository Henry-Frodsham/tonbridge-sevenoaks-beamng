"""Footpaths and property boundaries: the parts of a real town you can't drive through.

  * OSM footways / paths / cycleways / bridleways / steps: surfaced paths in town, earth paths in the country, LIDAR
    footbridges with railings, stepped flights of steps, and the barriers OSM maps on them (bollards, gates, kissing
    gates, stiles, cycle chicanes).
  * HM Land Registry INSPIRE freehold title extents (cache3/parcels.json, see inspire.py): property boundaries. Back and
    side boundaries get the usual 1.8 m close-board fence (or the hedge / wall LIDAR sees there); front boundaries only
    where LIDAR shows a wall or hedge, because many UK front gardens are open. Boundaries stop at buildings, roads,
    paths, railways and water.
"""
import json, math, os
from collections import defaultdict

PATH_KINDS = {"footway": 1.8, "path": 1.5, "cycleway": 2.5, "bridleway": 2.2, "steps": 1.8, "corridor": 1.8}
PAVED = {"asphalt", "paved", "paving_stones", "concrete", "concrete:plates", "sett", "metal", "wood", "chipseal"}
BARRIERS = ("bollard", "gate", "kissing_gate", "stile", "cycle_barrier", "block", "swing_gate", "motorcycle_barrier",
            "turnstile")


class Ctx:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def path_ways(load, inb):
    out = []
    for w in load("highways"):
        t = w.get("tags", {})
        h = t.get("highway")
        if w["type"] != "way" or h not in PATH_KINDS or t.get("area") == "yes":
            continue
        if t.get("footway") in ("sidewalk", "crossing") or t.get("tunnel") in ("yes", "culvert") or \
                t.get("location") == "underground" or t.get("indoor") == "yes":
            continue
        pts = [(q["x"], q["y"]) for q in w.get("geometry") or [] if q]
        pts = [q for q in pts if inb(*q)]
        if len(pts) >= 2:
            out.append((w["id"], t, pts))
    return out


def build_paths(c):
    """c: load, inb, decal, groups, tiles, deck_tiles, hs, make_deck, pin_ends, strip_mesh, resample, polyline_len,
    layer, L_CONCRETE, fill_thick_line, density_at, stats, path_mask (bool array to fill), urban(x,y), mesh_fence"""
    st = c.stats
    paths = path_ways(c.load, c.inb)
    geoms = []
    for wid, t, pts in paths:
        h = t["highway"]
        w = PATH_KINDS[h]
        try:
            w = float(t.get("width", w).split()[0]) if t.get("width") else w
        except ValueError:
            pass
        w = min(max(w, 1.0), 5.0)
        mid = pts[len(pts) // 2]
        urban = c.urban(*mid)
        surf = t.get("surface")
        paved = (surf in PAVED) if surf else (urban or h == "cycleway")
        c.fill_thick_line(c.path_mask, pts, w + 0.6, True)
        geoms.append((pts, w))
        if t.get("bridge") not in (None, "no"):
            d = c.make_deck(pts)
            if d is not None:
                rs, dk = c.pin_ends(d, c.hs(*d[0][0]), c.hs(*d[0][-1]))
                zl = [float(z) for z in dk]
                c.strip_mesh(c.deck_tiles, rs, zl, -w / 2, w / 2, 0.0, "tw_deck", "tw_concrete", skirt=0.6, top_scale=2.0)
                for sgn in (1, -1):                     # railings
                    c.strip_mesh(c.tiles, rs, zl, sgn * (w / 2 - 0.03), sgn * (w / 2 + 0.03), 1.15, "tw_rail", "tw_rail",
                                 skirt=0.0, top_scale=1.0, caps=False)
                st["footbridges"] += 1
                continue
        if h == "steps":
            steps(c, pts, w)
            st["steps"] += 1
            continue
        mat = "tw_paving" if paved else "tw_dirt_road"
        if paved and urban:
            c.fill_thick_line(c.layer, pts, w + 0.2, c.L_CONCRETE)
        for k0 in range(0, len(pts) - 1, 120):
            chunk = pts[k0:k0 + 121]
            if len(chunk) >= 2:
                c.groups["paths"].append(c.decal("paths", mat, [[round(x, 3), round(y, 3), round(c.hs(x, y), 3), w]
                                                                for x, y in chunk], 9, 4 if paved else 6))
        st["path_m"] += c.polyline_len(pts)
    st["paths"] = len(paths)
    return geoms


def steps(c, pts, w, rise=0.16):
    rs = c.resample(pts, 0.3)
    if len(rs) < 2:
        return
    z0 = c.hs(*rs[0])
    zq = [z0 + round((c.hs(x, y) - z0) / rise) * rise for x, y in rs]
    run = [0]
    for k in range(1, len(rs) + 1):
        if k == len(rs) or abs(zq[k] - zq[run[0]]) > 1e-6:
            seg = [rs[i] for i in run]
            if len(seg) == 1:
                j = min(run[0] + 1, len(rs) - 1)
                seg = [rs[run[0]], rs[j]] if j != run[0] else []
            if len(seg) >= 2:
                c.strip_mesh(c.tiles, seg, [zq[run[0]]] * len(seg), -w / 2, w / 2, 0.0, "tw_pavement", "tw_kerb",
                             skirt=0.6, top_scale=1.0, caps=True)
            run = [k]
        else:
            run.append(k)


def build_barriers(c, path_geoms):
    """Bollards / gates / stiles etc. from OSM nodes. Returns positions of the ones on drivable roads."""
    st = c.stats
    # nearest path or road direction for orientation
    segs = defaultdict(list)
    for pts, w in path_geoms:
        for a, b in zip(pts, pts[1:]):
            segs[(int(a[0] // 20), int(a[1] // 20))].append((a, b, w))
    for p in c.pieces:
        for a, b in zip(p.pts, p.pts[1:]):
            segs[(int(a[0] // 20), int(a[1] // 20))].append((a, b, p.width))

    def nearest_dir(x, y):
        best = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for a, b, w in segs.get((int(x // 20) + i, int(y // 20) + j), ()):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    L2 = dx * dx + dy * dy
                    if L2 < 1e-9:
                        continue
                    t = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / L2))
                    d = math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
                    if best is None or d < best[0]:
                        L = math.sqrt(L2)
                        best = (d, dx / L, dy / L, w)
        return best
    for e in c.points:
        t = e.get("tags", {})
        b = t.get("barrier")
        if b not in BARRIERS or "x" not in e or not c.inb(e["x"], e["y"]):
            continue
        x, y = e["x"], e["y"]
        nd = nearest_dir(x, y)
        if nd is None or nd[0] > 4:
            continue
        _, ux, uy, w = nd
        lx, ly = -uy, ux
        gz = c.hs(x, y)
        mesh, ox, oy = c.tiles.get(x, y)
        if b in ("bollard", "block"):
            n = max(1, int(w // 1.4))
            for k in range(n):
                o = -w / 2 + (k + 0.5) * w / n
                bx, by = x + lx * o, y + ly * o
                if b == "bollard":
                    mesh.box("tw_sign_black", bx - ox, by - oy, gz - 0.2, gz + 0.95, 0.07, 0.07, math.atan2(uy, ux), s=0.5)
                else:
                    mesh.box("tw_concrete", bx - ox, by - oy, gz - 0.2, gz + 0.6, 0.35, 0.35, math.atan2(uy, ux), s=1.0)
        elif b == "cycle_barrier":                    # staggered rails
            for sgn, off in ((1, -0.8), (-1, 0.8)):
                a = (x + ux * off + lx * sgn * (w / 2 + 0.2), y + uy * off + ly * sgn * (w / 2 + 0.2))
                bb = (x + ux * off - lx * sgn * (w * 0.15), y + uy * off - ly * sgn * (w * 0.15))
                c.strip_mesh(c.tiles, [a, bb], c.hs, -0.03, 0.03, 1.0, "tw_rail", "tw_rail", skirt=0.2, top_scale=1.0)
        else:                                          # gates, kissing gates, stiles: a panel across the way
            h = 0.95 if b == "stile" else 1.2
            a = (x + lx * (w / 2 + 0.3), y + ly * (w / 2 + 0.3))
            bb = (x - lx * (w / 2 + 0.3), y - ly * (w / 2 + 0.3))
            c.strip_mesh(c.tiles, [a, bb], c.hs, -0.04, 0.04, h, "tw_fence", "tw_fence", skirt=0.2, top_scale=1.0,
                         uv_side_scale=1.6)
        st["barrier_" + b] += 1


def build_boundaries(c, parcels):
    """c: carriage (SegIndex), pieces, bld, water, rail, path_mask, mask_at, px_index, chm_mx, veg_mx, nds_mx, hs,
    tiles, density_at, signed_area, centroid, simplify, resample, stats, point_in_poly, bld_centroids(grid)."""
    st = c.stats
    edges = {}
    for ring in parcels:
        if len(ring) < 3:
            continue
        a = abs(c.signed_area(ring))
        if a < 15 or a > 30000:
            continue
        cx, cy = c.centroid(ring)
        if c.density_at(cx, cy) < 0.02 and a > 4000:
            continue                                   # fields and woods: their hedges come from OSM/LIDAR already
        rr = [tuple(q) for q in ring]
        if rr[0] == rr[-1]:
            rr = rr[:-1]
        if len(rr) < 3:
            continue
        m = len(rr) // 2                               # simplify the closed ring as two open halves
        r = c.simplify(rr[:m + 1], 0.3) + c.simplify(rr[m:] + [rr[0]], 0.3)[1:]
        for p, q in zip(r, r[1:]):
            if math.hypot(q[0] - p[0], q[1] - p[1]) < 0.8:
                continue
            k1 = (round(p[0] * 2), round(p[1] * 2))
            k2 = (round(q[0] * 2), round(q[1] * 2))
            key = (min(k1, k2), max(k1, k2))
            edges[key] = (p, q)
    st["parcel_edges"] = len(edges)

    def road_dist(x, y):
        d, s = c.carriage.nearest(x, y)
        if s is None:
            return 99.0
        p = c.pieces[s[5]]
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        return d - pave
    fence_segs, wall_segs, hedge_segs = [], [], []
    for (p, q) in edges.values():
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(2, int(L // 1.0) + 1)
        samples = [(p[0] + (q[0] - p[0]) * k / (n - 1), p[1] + (q[1] - p[1]) * k / (n - 1)) for k in range(n)]
        keep, cls_h, cls_s, front = [], [], [], []
        for x, y in samples:
            j, i = c.px_index(x, y)
            rd = road_dist(x, y)
            ok = rd > 0.5 and not c.bld[j, i] and not c.water[j, i] and not c.rail[j, i] and not c.path_mask[j, i]
            keep.append(ok)
            cls_h.append(c.veg_mx[j, i] >= 1 and 0.9 <= c.chm_mx[j, i] <= 5.0)
            cls_s.append(c.veg_mx[j, i] == 0 and 0.7 <= c.nds_mx[j, i] <= 2.6)
            front.append(rd < 6.0)
        k = 0
        while k < n:
            if not keep[k]:
                k += 1
                continue
            k1 = k
            while k1 < n and keep[k1]:
                k1 += 1
            run = samples[k:k1]
            if len(run) >= 2 and (k1 - k) >= 2:
                fr = sum(front[k:k1]) / (k1 - k)
                hf = sum(cls_h[k:k1]) / (k1 - k)
                sf = sum(cls_s[k:k1]) / (k1 - k)
                seg = (run[0], run[-1])
                if hf > 0.6:
                    hh = sorted(c.chm_mx[c.px_index(*pt)] for pt in run)[len(run) // 2]
                    hedge_segs.append((seg, min(max(hh, 1.2), 2.6)))
                elif fr > 0.5:
                    if sf > 0.5:
                        wall_segs.append((seg, 1.0))
                else:
                    if sf > 0.5 and c.density_at(*run[0]) > 0.08:
                        wall_segs.append((seg, 1.8))
                    else:
                        fence_segs.append(seg)
            k = k1
    # meshes: one panel / box per straight segment (cheap), terrain-following ends
    for (a, b) in fence_segs:
        panel(c, a, b, 1.8, "tw_fence")
        st["boundary_fence_m"] += math.dist(a, b)
    for (a, b), h in wall_segs:
        box_wall(c, a, b, h, 0.25, "tw_brick_red" if h < 1.5 else "tw_brick_brown")
        st["boundary_wall_m"] += math.dist(a, b)
    for (a, b), h in hedge_segs:
        box_wall(c, a, b, h, 0.8, "tw_hedge")
        if getattr(c, "tufts", None):
            c.tufts([a, b], h, 0.8, spacing=4.5)
        st["boundary_hedge_m"] += math.dist(a, b)


def panel(c, a, b, h, mat, maxlen=8.0):
    L = math.dist(a, b)
    n = max(1, int(math.ceil(L / maxlen)))
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    mesh, ox, oy = c.tiles.get(*mid)
    for k in range(n):
        p = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
        q = (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
        zp, zq = c.hs(*p), c.hs(*q)
        Ls = math.dist(p, q)
        mesh.poly(mat, [(p[0] - ox, p[1] - oy, zp - 0.3), (q[0] - ox, q[1] - oy, zq - 0.3), (q[0] - ox, q[1] - oy, zq + h),
                        (p[0] - ox, p[1] - oy, zp + h)], [(0, 0), (Ls / 1.6, 0), (Ls / 1.6, h / 1.6), (0, h / 1.6)])


def box_wall(c, a, b, h, th, mat, maxlen=8.0):
    L = math.dist(a, b)
    if L < 0.5:
        return
    n = max(1, int(math.ceil(L / maxlen)))
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    lx, ly = -uy * th / 2, ux * th / 2
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    mesh, ox, oy = c.tiles.get(*mid)
    s = 2.5 if mat == "tw_hedge" else 2.0
    for k in range(n):
        p = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
        q = (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
        zp, zq = c.hs(*p), c.hs(*q)
        Ls = math.dist(p, q)
        for sg in (1, -1):
            P = [(p[0] + lx * sg - ox, p[1] + ly * sg - oy, zp - 0.3), (q[0] + lx * sg - ox, q[1] + ly * sg - oy, zq - 0.3),
                 (q[0] + lx * sg - ox, q[1] + ly * sg - oy, zq + h), (p[0] + lx * sg - ox, p[1] + ly * sg - oy, zp + h)]
            mesh.poly(mat, P, [(0, (zp - 0.3) / s), (Ls / s, (zq - 0.3) / s), (Ls / s, (zq + h) / s), (0, (zp + h) / s)],
                      (lx * sg, ly * sg, 0))
        mesh.poly(mat, [(p[0] - lx - ox, p[1] - ly - oy, zp + h), (q[0] - lx - ox, q[1] - ly - oy, zq + h),
                        (q[0] + lx - ox, q[1] + ly - oy, zq + h), (p[0] + lx - ox, p[1] + ly - oy, zp + h)],
                  [(0, 0), (Ls / s, 0), (Ls / s, th / s), (0, th / s)], (0, 0, 1))
