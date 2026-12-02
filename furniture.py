"""Street furniture at real positions (Mapillary detections, denoised) and road-surface wear.

Objects: street lights (replace the evenly spaced generated ones wherever photographed), telegraph poles, BT/street
cabinets, pillar boxes, benches, litter bins, Sheffield cycle stands, parking meters, bollards, phone boxes,
manhole covers and gullies. Wear: utility-trench reinstatements, patches, crack strips, broken lane edges on rural
lanes, gullies along kerbed roads.
"""
import json, math, os, random
from collections import defaultdict

OBJ_KINDS = {"object--street-light": "lamp", "object--support--utility-pole": "pole", "object--junction-box": "cabinet",
             "object--mailbox": "postbox", "object--bench": "bench", "object--trash-can": "bin",
             "object--bike-rack": "bikerack", "object--parking-meter": "meter", "object--bollard": "bollard",
             "object--phone-booth": "phonebox", "object--manhole": "manhole", "object--catch-basin": "gully"}


class Ctx:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def load_objects(path, proj, inb, pieces, stats, refine):
    """Denoise with the same camera-based refinement as signs (>= 2 images, not stale, duplicates merged)."""
    if not os.path.exists(path):
        return []
    rs = refine(path, None, pieces, proj, inb, stats) or []
    out = []
    for r in rs:
        k = OBJ_KINDS.get(r["v"])
        if k:
            out.append(dict(r, kind=k))
    return out


def _prism(mesh, mat, x, y, z0, z1, r, n=8, cap_mat=None):
    pts = [(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    for k in range(n):
        a, b = pts[k], pts[(k + 1) % n]
        nx, ny = math.cos(2 * math.pi * (k + 0.5) / n), math.sin(2 * math.pi * (k + 0.5) / n)
        mesh.poly(mat, [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)],
                  [(k / n * 2, z0), ((k + 1) / n * 2, z0), ((k + 1) / n * 2, z1), (k / n * 2, z1)], (nx, ny, 0))
    mesh.poly(cap_mat or mat, [(q[0], q[1], z1) for q in pts], [(0, 0)] * n, (0, 0, 1))


def _box(mesh, mat, x, y, z0, z1, hx, hy, ang):
    mesh.box(mat, x, y, z0, z1, hx, hy, ang, s=1.0)


def place(c, kind, x, y, gz, ang):
    """Build one object (tile-local coordinates handled here). ang = direction the object faces (towards the road)."""
    st = c.stats
    meshc, ox, oy = c.tiles.get(x, y)
    lx, ly = x - ox, y - oy
    if kind == "postbox":                         # pillar box
        _prism(meshc, "tw_sign_black", lx, ly, gz - 0.2, gz + 0.12, 0.26)
        _prism(meshc, "tw_furn_red", lx, ly, gz + 0.12, gz + 1.45, 0.24, cap_mat="tw_furn_red")
        _prism(meshc, "tw_furn_red", lx, ly, gz + 1.45, gz + 1.6, 0.27, n=12, cap_mat="tw_furn_red")
    elif kind == "cabinet":                       # BT / street cabinet
        _box(meshc, "tw_furn_green", lx, ly, gz - 0.2, gz + 1.25, 0.55, 0.22, ang + math.pi / 2)
    elif kind == "bench":
        c_, s_ = math.cos(ang), math.sin(ang)
        tx, ty = -s_, c_                          # along the bench
        for o in (-0.75, 0.75):
            _box(meshc, "tw_sign_black", lx + tx * o, ly + ty * o, gz - 0.1, gz + 0.45, 0.04, 0.22, ang)
        _box(meshc, "tw_fence", lx, ly, gz + 0.42, gz + 0.48, 0.24, 0.9, ang)
        bx, by = lx - c_ * 0.22, ly - s_ * 0.22
        _box(meshc, "tw_fence", bx, by, gz + 0.55, gz + 0.85, 0.03, 0.9, ang)
    elif kind == "bin":
        _prism(meshc, "tw_sign_black", lx, ly, gz - 0.1, gz + 0.95, 0.27, cap_mat="tw_sign_black")
    elif kind == "bikerack":                      # two Sheffield stands
        c_, s_ = math.cos(ang), math.sin(ang)
        tx, ty = -s_, c_
        for o in (-0.5, 0.5):
            px, py = lx + tx * o, ly + ty * o
            for e in (-0.35, 0.35):
                _box(meshc, "tw_rail", px + c_ * e, py + s_ * e, gz - 0.1, gz + 0.8, 0.025, 0.025, ang)
            _box(meshc, "tw_rail", px, py, gz + 0.78, gz + 0.83, 0.38, 0.025, ang)
    elif kind == "meter":
        _box(meshc, "tw_sign_post", lx, ly, gz - 0.1, gz + 1.1, 0.04, 0.04, ang)
        _box(meshc, "tw_sign_black", lx, ly, gz + 1.1, gz + 1.55, 0.12, 0.15, ang)
    elif kind == "bollard":
        _prism(meshc, "tw_sign_black", lx, ly, gz - 0.2, gz + 0.95, 0.08, cap_mat="tw_sign_black")
    elif kind == "phonebox":
        _box(meshc, "tw_furn_red", lx, ly, gz - 0.1, gz + 2.5, 0.46, 0.46, ang)
        meshv, _, _ = c.tiles.get(x, y, visual=True)
        for k in range(4):
            a = ang + k * math.pi / 2
            nx_, ny_ = math.cos(a), math.sin(a)
            px, py = lx + nx_ * 0.47, ly + ny_ * 0.47
            tx, ty = -ny_, nx_
            meshv.poly("tw_sign_black", [(px - tx * 0.33, py - ty * 0.33, gz + 0.6), (px + tx * 0.33, py + ty * 0.33, gz + 0.6),
                                         (px + tx * 0.33, py + ty * 0.33, gz + 2.1), (px - tx * 0.33, py - ty * 0.33, gz + 2.1)],
                       [(0, 0)] * 4, (nx_, ny_, 0))
    elif kind == "pole":
        c.forest.add("tw_pole", x, y, gz - 0.3, 1.0, rot=[math.cos(ang), math.sin(ang), 0, -math.sin(ang), math.cos(ang), 0, 0, 0, 1])
    st["furniture_" + kind] += 1


def flat_cover(c, x, y, z, ang, hx, hy, mat):
    meshv, ox, oy = c.tiles.get(x, y, visual=True)
    ca, sa = math.cos(ang), math.sin(ang)
    P = [(x + ca * a - sa * b - ox, y + sa * a + ca * b - oy, z) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
    meshv.poly(mat, P, [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1))


def build(c, objs):
    """c: pieces, tiles, forest, hs, carriage, clear_spot(x,y,nx,ny), stats, decal, groups, mk(x,y,w,zf), resample,
    normals, polyline_len, urban(x,y), lamp_rot(rx, ry)"""
    st = c.stats
    lamp_pieces = defaultdict(int)
    for o in objs:
        p, (tx, ty) = o["piece"], o["t"]
        kind = o["kind"]
        rx, ry = o["raw"]
        if kind in ("manhole", "gully"):
            continue
        if kind == "bin" and o.get("src") != "osm" and not (p.centre < 1500 or p.rank >= 5):
            st["furniture_bins_skipped_residential"] += 1    # wheelie bins out on collection day, not street furniture
            continue
        # side of the road the object stands on: where it was triangulated
        lat = (rx - o["x"]) * -ty + (ry - o["y"]) * tx
        s_ = 1 if lat >= 0 else -1
        lx, ly = -ty * s_, tx * s_
        pave = p.pw if (p.pave_l or p.pave_r) else 0.0
        if kind == "lamp":
            off = p.width / 2 + 0.5                 # lamp columns stand at the back of the kerb
        elif kind in ("cabinet", "postbox", "phonebox", "bench"):
            off = p.width / 2 + max(pave - 0.5, 0.8)
        elif kind == "pole":
            off = p.width / 2 + max(pave, 0.6) + 0.3
        else:
            off = p.width / 2 + max(pave * 0.6, 0.7)
        # keep the photographed lateral offset when it is plausible (between the kerb and 8 m beyond it)
        if p.width / 2 + 0.4 < abs(lat) < p.width / 2 + 8:
            off = abs(lat)
        x, y = o["x"] + lx * off, o["y"] + ly * off
        r = c.clear_spot(x, y, lx, ly)
        if r is None:
            st["furniture_dropped"] += 1
            continue
        x, y = r
        face = math.atan2(-ly, -lx)               # towards the road
        gz = c.hs(x, y) + (0.12 if pave and (abs(off) - p.width / 2) < pave + 0.3 else 0.0)
        if kind == "lamp":
            c.forest.add("tw_lamp", x, y, gz + 0.02, 1.0, rot=c.lamp_rot(-lx, -ly))
            lamp_pieces[p.idx] += 1
            st["furniture_lamp"] += 1
            continue
        place(c, kind, x, y, gz, face)
    # manhole covers and gullies at their photographed positions
    for o in objs:
        if o["kind"] not in ("manhole", "gully"):
            continue
        p, (tx, ty) = o["piece"], o["t"]
        rx, ry = o["raw"]
        lat = (rx - o["x"]) * -ty + (ry - o["y"]) * tx
        ang = math.atan2(ty, tx)
        if o["kind"] == "gully":                  # kerbside, in the channel
            s_ = 1 if lat >= 0 else -1
            off = p.width / 2 - 0.3
            x, y = o["x"] - ty * s_ * off, o["y"] + tx * s_ * off
            flat_cover(c, x, y, p.zf(x, y) + 0.015, ang, 0.38, 0.22, "tw_gully")
            st["gullies_mapillary"] += 1
        else:
            x, y = rx, ry
            onroad = c.carriage.inside(x, y, 0.0)
            z = (p.zf(x, y) if onroad else c.hs(x, y) + 0.12) + 0.015
            flat_cover(c, x, y, z, ang, 0.32, 0.32, "tw_manhole")
            st["manholes"] += 1
    return lamp_pieces


def road_wear(c):
    """Reinstatement strips, patches, cracks, broken rural edges and gullies, deterministic per road piece."""
    st = c.stats
    for p in c.pieces:
        if not p.drivable or p.deck is not None or p.hw in ("track",) or len(p.pts) < 2:
            continue
        L = c.polyline_len(p.pts)
        if L < 15:
            continue
        rng = random.Random(p.idx * 7919 + 17)
        rs = c.resample(p.pts, 2.0)
        ns = c.normals(rs)
        cum = [0.0]
        for a, b in zip(rs, rs[1:]):
            cum.append(cum[-1] + math.dist(a, b))

        def sub(s0, s1):
            return [q for q, s in zip(rs, cum) if s0 <= s <= s1]

        def off_line(pts, o):
            nn = c.normals(pts)
            return [(q[0] + n[0] * o, q[1] + n[1] * o) for q, n in zip(pts, nn)]

        def add(mat, pts, w, tl, prio=15):
            if len(pts) >= 2:
                c.groups["road_wear"].append(c.decal("road_wear", mat, [c.mk(x, y, w, p.zf) for x, y in pts], prio, tl,
                                                     extra={"distanceFade": [250, 120]}))
                st["wear_" + mat] += 1
        urban = p.urban
        per100 = L / 100.0
        # utility trench reinstatements (long strips, typical of UK streets)
        if rng.random() < min(0.9, (0.45 if urban else 0.15) * per100):
            s0 = rng.uniform(0, max(L - 20, 1))
            seg = sub(s0, s0 + rng.uniform(15, 70))
            add("tw_reinstate", off_line(seg, rng.uniform(-p.width / 2 + 0.8, p.width / 2 - 0.8)), rng.uniform(0.6, 1.0), 8)
        # patches
        for _ in range(int(per100 * (0.8 if urban else 0.4) + rng.random())):
            s0 = rng.uniform(0, max(L - 6, 1))
            seg = sub(s0, s0 + rng.uniform(2.5, 7))
            add("tw_patch", off_line(seg, rng.uniform(-p.width / 4, p.width / 4)), rng.uniform(1.5, min(3.0, p.width - 0.5)), 6)
        # crack strips in the wheel paths of older roads
        if p.rank <= 5 and rng.random() < min(0.8, 0.3 * per100):
            s0 = rng.uniform(0, max(L - 30, 1))
            seg = sub(s0, s0 + rng.uniform(20, 80))
            add("tw_cracks", off_line(seg, rng.choice([-1, 1]) * p.width / 4), 1.4, 6)
        # broken edges on rural lanes
        if not urban and p.rank <= 4:
            for sgn in (1, -1):
                if rng.random() < 0.7:
                    s0 = rng.uniform(0, max(L * 0.5, 1))
                    seg = sub(s0, min(L, s0 + rng.uniform(30, 120)))
                    add("tw_edge_break", off_line(seg, sgn * (p.width / 2 - 0.3)), 0.7, 5, prio=14)
        # gullies along kerbed roads, about every 30 m on both sides
        if urban and (p.pave_l or p.pave_r):
            acc = rng.uniform(5, 25)
            for k in range(1, len(rs)):
                acc += cum[k] - cum[k - 1]
                if acc < 30:
                    continue
                acc = 0
                (x, y), (nx, ny) = rs[k], ns[k]
                ang = math.atan2(rs[k][1] - rs[k - 1][1], rs[k][0] - rs[k - 1][0])
                for sgn, on in ((1, p.pave_l), (-1, p.pave_r)):
                    if on:
                        gx, gy = x + nx * sgn * (p.width / 2 - 0.3), y + ny * sgn * (p.width / 2 - 0.3)
                        if not c.carriage.inside(gx, gy, -0.05, exclude=p.idx) and not c.near_mly_gully(gx, gy):
                            flat_cover(c, gx, gy, p.zf(gx, gy) + 0.015, ang, 0.38, 0.22, "tw_gully")
                            st["gullies_rule"] += 1


def osm_objects(points, pieces, inb, PieceIndex):
    """Post boxes, phone boxes and benches from OSM (Mapillary rarely recognises UK pillar boxes)."""
    idx = PieceIndex(pieces)
    out = []
    kinds = {"post_box": "postbox", "telephone": "phonebox", "bench": "bench"}
    for e in points:
        k = kinds.get(e.get("tags", {}).get("amenity"))
        if not k or "x" not in e or not inb(e["x"], e["y"]):
            continue
        hit = idx.nearest(e["x"], e["y"], 25.0)
        if not hit:
            continue
        d, p, kk, t_, (px, py), (ux, uy), side = hit
        out.append({"kind": k, "piece": p, "t": (ux, uy), "raw": (e["x"], e["y"]), "x": px, "y": py, "src": "osm"})
    return out
