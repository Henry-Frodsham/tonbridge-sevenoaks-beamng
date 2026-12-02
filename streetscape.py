"""One consistent street surface: carriageway, junction kerb radii, pavements and kerbs from the same polygons.

Per 512 m tile:
  carriageway  = union of every on-ground road's strip (width/2 either side of its smoothed centreline)
  kerbline     = carriageway closed with a 2.5 m radius -> rounded junction corners; the added corner areas get an
                 asphalt fill (the road decals only cover each piece's own strip)
  pavement     = side bands of the roads that have footways, joined round corners, minus the carriageway, bridge decks,
                 pedestrian streets, buildings, water and railway. In town centres the band reaches the building line:
                 the strip between the kerb and private land (HM Land Registry freehold parcels) is public footway,
                 so shops no longer stand behind a strip of grass.
Pavement tops are 120 mm above the road with a vertical kerb face along the carriageway edge.
"""
import math
from collections import defaultdict
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box, MultiPolygon
from shapely.ops import unary_union

KERB = 0.12


def catmull(pts, step=3.0):
    """Centripetal Catmull-Rom through the points, sampled about every `step` metres. Returns (points, index of each
    input point in the output) so node ids can stay attached to their vertices."""
    n = len(pts)
    if n < 3:
        return list(pts), list(range(n))
    P = [pts[0]] + list(pts) + [pts[-1]]
    out, idx = [pts[0]], [0]
    for i in range(1, n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        L = math.dist(p1, p2)
        m = max(1, int(math.ceil(L / step)))

        def tj(ti, a, b):
            return ti + max(math.dist(a, b), 1e-6) ** 0.5
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        for k in range(1, m + 1):
            t = t1 + (t2 - t1) * k / m
            A1 = [(t1 - t) / (t1 - t0) * p0[d] + (t - t0) / (t1 - t0) * p1[d] for d in (0, 1)]
            A2 = [(t2 - t) / (t2 - t1) * p1[d] + (t - t1) / (t2 - t1) * p2[d] for d in (0, 1)]
            A3 = [(t3 - t) / (t3 - t2) * p2[d] + (t - t2) / (t3 - t2) * p3[d] for d in (0, 1)]
            B1 = [(t2 - t) / (t2 - t0) * A1[d] + (t - t0) / (t2 - t0) * A2[d] for d in (0, 1)]
            B2 = [(t3 - t) / (t3 - t1) * A2[d] + (t - t1) / (t3 - t1) * A3[d] for d in (0, 1)]
            C = [(t2 - t) / (t2 - t1) * B1[d] + (t - t1) / (t2 - t1) * B2[d] for d in (0, 1)]
            out.append((C[0], C[1]) if k < m else p2)
        idx.append(len(out) - 1)
    return out, idx


def densify_pieces(pieces, step=3.0):
    """Replace every piece's polyline by its smoothed version (node ids kept on their vertices)."""
    for p in pieces:
        pts, ix = catmull(p.pts, step)
        nids = [None] * len(pts)
        for k, i in enumerate(ix):
            nids[i] = p.nids[k]
        p.pts, p.nids = pts, nids


def _tri_mesh(mesh, ox, oy, poly, z_of, lift, mat, maxlen, uvs=0.5):
    """Constrained triangulation of a polygon, subdivided so it follows the terrain, shared vertices."""
    try:
        tris = shapely.constrained_delaunay_triangles(poly)
    except Exception:
        return 0
    vid, verts, out = {}, [], []
    stack = [tuple(t.exterior.coords)[:3] for t in tris.geoms]
    res = []
    while stack:
        a, b, c = stack.pop()
        e = [(math.dist(a, b), 0), (math.dist(b, c), 1), (math.dist(c, a), 2)]
        L, k = max(e)
        if L <= maxlen:
            res.append((a, b, c))
            continue
        if k == 0:
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            stack += [(a, m, c), (m, b, c)]
        elif k == 1:
            m = ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2)
            stack += [(a, b, m), (a, m, c)]
        else:
            m = ((c[0] + a[0]) / 2, (c[1] + a[1]) / 2)
            stack += [(a, b, m), (m, b, c)]
    for a, b, c in res:
        # counter-clockwise for an upward normal
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            b, c = c, b
        ids = []
        for q in (a, b, c):
            key = (round(q[0], 3), round(q[1], 3))
            if key not in vid:
                vid[key] = len(verts)
                verts.append(key)
            ids.append(vid[key])
        out.append(tuple(ids))
    if not out:
        return 0
    V = [(x - ox, y - oy, z_of(x, y) + lift) for x, y in verts]
    U = [(x * uvs, y * uvs) for x, y in verts]
    # chunk to keep parts below the mesh vertex limit
    CH = 20000
    for s in range(0, len(out), CH):
        part = out[s:s + CH]
        used = sorted({i for t in part for i in t})
        remap = {i: k for k, i in enumerate(used)}
        mesh.indexed(mat, [V[i] for i in used], [U[i] for i in used], [tuple(remap[i] for i in t) for t in part], (0, 0, 1))
    return len(out)


def _boundary_faces(mesh, ox, oy, geom, carriage_edge, z_of, mat_kerb):
    """Vertical faces along a pavement polygon's boundary: full kerb (road level -> +KERB) along the carriageway,
    small skirt elsewhere."""
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
    m = 0.0
    for pg in polys:
        for ring in [pg.exterior] + list(pg.interiors):
            cs = list(ring.coords)
            for a, b in zip(cs, cs[1:]):
                L = math.dist(a, b)
                if L < 0.05:
                    continue
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                at_road = carriage_edge.distance(shapely.Point(mid)) < 0.15
                n = max(1, int(math.ceil(L / 3.0)))
                for k in range(n):
                    p = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                    q = (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
                    zp, zq = z_of(*p), z_of(*q)
                    bot = -0.15 if at_road else -0.25
                    mesh.poly(mat_kerb, [(p[0] - ox, p[1] - oy, zp + bot), (q[0] - ox, q[1] - oy, zq + bot),
                                         (q[0] - ox, q[1] - oy, zq + KERB), (p[0] - ox, p[1] - oy, zp + KERB)],
                              [(0, 0), (math.dist(p, q), 0), (math.dist(p, q), 0.3), (0, 0.3)])
                if at_road:
                    m += L
    return m


def build(c):
    """c: pieces, tiles, deck_tiles, hs, TILE, LIMIT, buildings (list of rings), parcels (list of rings), water_polys,
    density_at(x, y), stats"""
    st = c.stats
    TILE = c.TILE
    by_tile = defaultdict(list)

    def tiles_of(pts, pad):
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        for i in range(int(math.floor((min(xs) - pad) / TILE)), int(math.floor((max(xs) + pad) / TILE)) + 1):
            for j in range(int(math.floor((min(ys) - pad) / TILE)), int(math.floor((max(ys) + pad) / TILE)) + 1):
                yield (i, j)
    for p in c.pieces:
        for k in tiles_of(p.pts, 20):
            by_tile[k].append(p)
    bld_t = defaultdict(list)
    for ring in c.buildings:
        if len(ring) >= 3:
            for k in tiles_of(ring, 2):
                bld_t[k].append(ring)
    par_t = defaultdict(list)
    for ring in c.parcels:
        if len(ring) >= 3:
            for k in tiles_of(ring, 2):
                par_t[k].append(ring)
    for (ti, tj), plist in sorted(by_tile.items()):
        x0, y0 = ti * TILE, tj * TILE
        tb = box(x0, y0, x0 + TILE, y0 + TILE)
        work = tb.buffer(25)
        road, decks, level, bands = [], [], [], []
        for p in plist:
            if len(p.pts) < 2:
                continue
            ln = LineString(p.pts)
            pave = p.pw if (p.pave_l or p.pave_r) else 0.0
            if p.deck is not None:
                decks.append(ln.buffer(p.width / 2 + pave + 0.6, cap_style="flat"))
                continue
            if not p.drivable:
                level.append(ln.buffer(p.width / 2, cap_style="flat"))
                continue
            road.append(ln.buffer(p.width / 2, cap_style="flat", join_style="round"))
            if p.pave_l or p.pave_r:
                mid = p.pts[len(p.pts) // 2]
                town = p.centre < 1300 or c.density_at(*mid) > 0.14
                reach = p.width / 2 + (8.0 if town else p.pw)
                for side, on in ((1, p.pave_l), (-1, p.pave_r)):
                    if on:
                        bands.append((ln.buffer(side * reach, single_sided=True, cap_style="flat"), town, p))
        if not road:
            continue
        carr = unary_union(road).intersection(work)
        kerbline = carr.buffer(2.5, join_style="round").buffer(-2.5, join_style="round").intersection(work)
        deck_u = unary_union(decks) if decks else None
        lvl_u = unary_union(level) if level else None
        # junction corner fills (asphalt), inside this tile only
        fill = kerbline.difference(carr)
        if deck_u is not None:
            fill = fill.difference(deck_u)
        fill = fill.intersection(tb)
        meshd, ox, oy = c.deck_tiles.get(x0 + TILE / 2, y0 + TILE / 2)
        if not fill.is_empty:
            for g in getattr(fill, "geoms", [fill]):
                if isinstance(g, Polygon) and g.area > 0.3:
                    st["kerb_radius_fill_m2"] += g.area
                    _tri_mesh(meshd, ox, oy, g, c.hs, 0.01, "tw_asphalt_fill", 3.0)
        if not bands:
            continue
        # extended town-centre reach only where ONE road owns the space: where the wide bands of different roads
        # overlap (fork interiors, the middle of big junctions) it is carriageway / islands, not footway
        town_b = [(bb, p) for bb, town, p in bands if town]
        contested = []
        if len(town_b) > 1:
            tree = shapely.STRtree([bb for bb, _ in town_b])
            for i, (bb, p) in enumerate(town_b):
                for j in tree.query(bb):
                    if j > i and town_b[j][1].way != p.way:
                        inter = bb.intersection(town_b[j][0])
                        if not inter.is_empty and inter.area > 1.0:
                            contested.append(inter)
        near = unary_union([bb for bb, town, p in bands])
        if contested:
            std_all = unary_union([LineString(p.pts).buffer(p.width / 2 + p.pw, cap_style="flat") for _, _, p in bands])
            near = near.difference(unary_union(contested).difference(std_all))
            st["pavement_contested_m2"] += unary_union(contested).area
        near = near.buffer(1.0, join_style="round").buffer(-1.0, join_style="round")
        pave = near.difference(kerbline)
        # town-centre reach: only public land (not inside a freehold parcel) beyond the normal footway width
        std = kerbline.buffer(max((p.pw for _, _, p in bands), default=2.0), join_style="round")
        pars = [Polygon(r) for r in par_t.get((ti, tj), ()) if len(r) >= 3]
        pars = [g if g.is_valid else g.buffer(0) for g in pars]
        if pars:
            private = unary_union(pars)
            pave = pave.intersection(std).union(pave.difference(private))
        else:
            pave = pave.intersection(std)
        cut = []
        blds = [Polygon(r) for r in bld_t.get((ti, tj), ()) if len(r) >= 3]
        blds = [g if g.is_valid else g.buffer(0) for g in blds]
        if blds:
            cut.append(unary_union(blds))
        if deck_u is not None:
            cut.append(deck_u)
        if lvl_u is not None:
            cut.append(lvl_u)
        if cut:
            pave = pave.difference(unary_union(cut))
        pave = pave.intersection(tb)
        if pave.is_empty:
            continue
        pave = pave.buffer(0)
        meshc, ox, oy = c.tiles.get(x0 + TILE / 2, y0 + TILE / 2)
        edge = kerbline.boundary
        for g in getattr(pave, "geoms", [pave]):
            if not isinstance(g, Polygon) or g.area < 0.5:
                continue
            g = g.simplify(0.05)
            if g.is_empty or not isinstance(g, Polygon):
                continue
            n = _tri_mesh(meshc, ox, oy, g, c.hs, KERB, "tw_pavement", 4.0, uvs=0.66)
            if n:
                st["pavement_m2"] += g.area
                st["kerb_m"] += _boundary_faces(meshc, ox, oy, g, edge, c.hs, "tw_kerb")
