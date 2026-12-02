"""UK road markings, traffic signs, speed limits and traffic calming for the generated level.

Sources, in order of authority:
  1. Mapillary map features (cache3/mapillary.json, from fetch_mapillary.py): signs and carriageway markings that were
     actually photographed (speed limits, give way, no entry, keep left, warnings, lane arrows, SLOW/STOP/30 text,
     zebra crossings ...). Placed at their real position, snapped to the kerb of the road they belong to.
  2. OpenStreetMap tags: maxspeed, give_way / stop / crossing / traffic_calming / mini_roundabout nodes, turn lanes.
  3. TSRGD 2016 / Traffic Signs Manual rules for everything a road of that kind always has (centre lines with hazard
     warning lines near junctions and bends, give way lines + triangles at minor junctions, zebra zig-zags and Belisha
     beacons, no entry at one-way exits, terminal speed limit signs where the limit changes ...).

All geometry is flat-coloured mesh (see uk_signs.py), carriageway markings are visual-only, sign posts collide.
"""
import json, math, os
from collections import defaultdict
import uk_signs as U

MPH = 0.44704


class Ctx:
    """Everything the marking code needs from the level builder."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ============================================================================== Mapillary
def load_mapillary(path, proj, inb):
    if not os.path.exists(path):
        return []
    out = []
    for f in json.load(open(path)):
        lon, lat = f["geometry"]["coordinates"]
        x, y = proj(lat, lon)
        if not inb(x, y):
            continue
        b = f.get("aligned_direction")
        n = (math.sin(math.radians(b)), math.cos(math.radians(b))) if b is not None else None
        out.append({"v": f["object_value"], "x": x, "y": y, "n": n, "id": f["id"]})
    return out


class PieceIndex:
    """Nearest drivable road piece to a point (with the projection onto it)."""
    def __init__(self, pieces, cell=40.0):
        self.cell = cell
        self.g = defaultdict(list)
        for p in pieces:
            if not p.drivable:
                continue
            for k, ((ax, ay), (bx, by)) in enumerate(zip(p.pts, p.pts[1:])):
                for i in range(int(math.floor(min(ax, bx) / cell)) - 1, int(math.floor(max(ax, bx) / cell)) + 2):
                    for j in range(int(math.floor(min(ay, by) / cell)) - 1, int(math.floor(max(ay, by) / cell)) + 2):
                        self.g[(i, j)].append((p, k))

    def nearest(self, x, y, maxd=15.0, pred=None):
        best = None
        for p, k in self.g.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))), ()):
            if pred and not pred(p):
                continue
            (ax, ay), (bx, by) = p.pts[k], p.pts[k + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 1e-9:
                continue
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py) - p.width / 2
            if d < maxd and (best is None or d < best[0]):
                L = math.sqrt(L2)
                ux, uy = dx / L, dy / L
                side = (x - px) * -uy + (y - py) * ux          # + = left of the piece direction
                best = (d, p, k, t, (px, py), (ux, uy), side)
        return best


# ============================================================================== speed limits
def resolve_speeds(pieces, mly, speed_limit, stats):
    """OSM maxspeed where tagged; Mapillary speed signs override stale OSM and fill untagged roads (propagated along
    same-named roads); national defaults for the rest. Sets p.speed (m/s) and p.mph."""
    idx = PieceIndex(pieces)
    pieces_at = defaultdict(list)
    for p in pieces:
        for q in (p.pts[0], p.pts[-1]):
            pieces_at[(round(q[0], 1), round(q[1], 1))].append(p)
    votes = defaultdict(lambda: defaultdict(float))   # way id -> mph -> weight
    for f in mly:
        v = f["v"]
        mph = None
        if v.startswith("regulatory--maximum-speed-limit-"):
            try:
                mph = int(v.split("limit-")[1].split("--")[0])
            except ValueError:
                pass
        elif v == "regulatory--speed-limit-zone--g1":
            mph = 20
        w_ = 1.0
        if v.startswith("marking--discrete--text--") and v.split("--")[-1].isdigit():
            mph, w_ = int(v.split("--")[-1]), 0.5               # painted roundel: half a vote
        if mph not in (10, 15, 20, 30, 40, 50, 60, 70):
            continue
        if "piece" in f:                              # refined: road + travel direction known from the cameras
            p, (tx, ty) = f["piece"], f["t"]
            if p.rank < 2:
                continue
            # a terminal sign applies to the road ahead: if the piece ends within 10 m, vote for its continuation
            ex, ey = (p.pts[-1] if (tx * (p.pts[-1][0] - p.pts[0][0]) + ty * (p.pts[-1][1] - p.pts[0][1])) > 0 else p.pts[0])
            target = p
            if math.hypot(ex - f["x"], ey - f["y"]) < 10:
                for q in pieces_at.get((round(ex, 1), round(ey, 1)), ()):
                    if q is not p and q.tags.get("name") and q.tags.get("name") == p.tags.get("name"):
                        target = q
            votes[target.way][mph] += w_
        else:
            hit = idx.nearest(f["x"], f["y"], 12.0, pred=lambda p: p.rank >= 2)
            if hit:
                votes[hit[1].way][mph] += 1
    by_way = defaultdict(list)
    for p in pieces:
        by_way[p.way].append(p)
    way_mph = {}
    for wid, vv in votes.items():
        mph, n = max(vv.items(), key=lambda kv: kv[1])
        t = by_way[wid][0].tags
        osm = (t.get("maxspeed") or "").replace("mph", "").strip()
        if osm.isdigit() and int(osm) != mph and n < 2:
            continue                                     # one stray detection does not beat a tagged limit
        way_mph[wid] = mph
    # propagate along same-named untagged roads
    ends = defaultdict(list)
    for p in pieces:
        for n in (p.nids[0], p.nids[-1]):
            if n is not None:
                ends[n].append(p)
    frontier = list(way_mph.items())
    seen = set(way_mph)
    while frontier:
        wid, mph = frontier.pop()
        for p in by_way[wid]:
            name = p.tags.get("name")
            for n in (p.nids[0], p.nids[-1]):
                for q in ends.get(n, ()):
                    if q.way in seen or not name or q.tags.get("name") != name or q.tags.get("maxspeed"):
                        continue
                    seen.add(q.way)
                    way_mph[q.way] = mph
                    frontier.append((q.way, mph))
    changed = 0
    for p in pieces:
        if p.way in way_mph:
            new = way_mph[p.way] * MPH
            if abs(new - p.speed) > 0.5:
                changed += 1
            p.speed = new
        p.mph = int(round(p.speed / MPH / 5.0) * 5)
    stats["speed_limits_from_mapillary"] = changed


# ============================================================================== mesh helpers
def ground(ctx, tris, ox, oy, tx, ty, z_of, mat, lift=0.03):
    """Lay carriageway-glyph triangles (x across to the right, y along travel) on the road surface."""
    if not tris:
        return
    rx, ry = ty, -tx
    mesh, mox, moy = ctx.tiles.get(ox, oy, visual=True)
    for a, b, c in U.subdivide(tris, 1.2):
        P = []
        for (u, v) in (a, b, c):
            x, y = ox + rx * u + tx * v, oy + ry * u + ty * v
            P.append((x - mox, y - moy, z_of(x, y) + lift))
        mesh.poly(mat, P, [(q[0] * 0.5, q[1] * 0.5) for q in P], (0, 0, 1))


def paint_line(ctx, pts, width, pattern, z_of, mat, lift=0.025, phase=0.0, step=1.0):
    """Paint a (dashed) line along a world polyline. pattern = (mark, gap) or None for continuous."""
    if len(pts) < 2:
        return 0.0
    dense = ctx.resample(pts, step)
    ns = ctx.normals(dense)
    s = [0.0]
    for a, b in zip(dense, dense[1:]):
        s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    cyc = (pattern[0] + pattern[1]) if pattern else None

    def on(d):
        return True if not pattern else ((d + phase) % cyc) < pattern[0]
    mid = dense[len(dense) // 2]
    mesh, mox, moy = ctx.tiles.get(mid[0], mid[1], visual=True)
    h = width / 2
    painted = 0.0
    for k in range(len(dense) - 1):
        a, b = dense[k], dense[k + 1]
        s0, s1 = s[k], s[k + 1]
        if s1 - s0 < 1e-6:
            continue
        # split the segment at mark/gap boundaries
        cuts = [s0, s1]
        if pattern:
            c0 = math.floor((s0 + phase) / cyc)
            for m in range(int(c0), int(math.floor((s1 + phase) / cyc)) + 1):
                for edge in (m * cyc - phase, m * cyc + pattern[0] - phase):
                    if s0 < edge < s1:
                        cuts.append(edge)
        cuts.sort()
        for e0, e1 in zip(cuts, cuts[1:]):
            if e1 - e0 < 1e-4 or not on((e0 + e1) / 2):
                continue
            f0, f1 = (e0 - s0) / (s1 - s0), (e1 - s0) / (s1 - s0)
            p0 = (a[0] + (b[0] - a[0]) * f0, a[1] + (b[1] - a[1]) * f0)
            p1 = (a[0] + (b[0] - a[0]) * f1, a[1] + (b[1] - a[1]) * f1)
            nx, ny = ns[k]
            quad = [(p0[0] - nx * h, p0[1] - ny * h), (p1[0] - nx * h, p1[1] - ny * h),
                    (p1[0] + nx * h, p1[1] + ny * h), (p0[0] + nx * h, p0[1] + ny * h)]
            P = [(q[0] - mox, q[1] - moy, z_of(*q) + lift) for q in quad]
            mesh.poly(mat, P, [(q[0] * 0.5, q[1] * 0.5) for q in P], (0, 0, 1))
            painted += e1 - e0
    return painted


def sign(ctx, face, x, y, gz, nx, ny, bottom=None, pole=True, push=None, back=None):
    """Free-standing sign: face polygons on a plate facing (nx, ny), on a grey post. push = outward direction (away
    from the carriageway): the post is moved along it until it stands clear of every road and building, or the sign is
    dropped if there is no room. Returns plate top height (None if dropped)."""
    if not face:
        return gz
    if push is not None:
        back = back if back is not None else (nx, ny)   # default: step back towards the traffic it faces
        r = None
        for k in range(5):
            r = clear_spot(ctx, x + back[0] * 1.5 * k, y + back[1] * 1.5 * k, push[0], push[1])
            if r is not None:
                break
        if r is None:
            ctx.stats["signs_dropped_no_room"] += 1
            return None
        if r != (x, y):
            ctx.stats["signs_moved_off_road"] += 1
            gz = gz - ctx.hs(x, y) + ctx.hs(*r)
            x, y = r
    x0, x1, y0, y1 = U.face_size(face)
    bottom = bottom if bottom is not None else (2.1 if ctx.urban(x, y) else 1.5)
    cz = gz + bottom - y0                       # face y -> world z
    rx, ry = -ny, nx                            # viewer's right
    mesh, mox, moy = ctx.tiles.get(x, y, visual=True)
    fx, fy = x + nx * 0.06, y + ny * 0.06       # plate stands just in front of the post

    def W(px, py, off):
        return (fx + rx * px + nx * off - mox, fy + ry * px + ny * off - moy, cz + py)
    for mat, layer, tris in face:
        m = ctx.signmat[mat]
        off = 0.004 * layer
        for a, b, c in tris:
            P = [W(*a, off), W(*b, off), W(*c, off)]
            mesh.poly(m, P, [(0, 0), (0, 0), (0, 0)], (nx, ny, 0))
    for a, b, c in U.outline_of(face):            # grey back
        P = [W(*a, -0.006), W(*b, -0.006), W(*c, -0.006)]
        mesh.poly("tw_sign_back", P, [(0, 0), (0, 0), (0, 0)], (-nx, -ny, 0))
    if pole:
        top = cz + y1
        meshc, cox, coy = ctx.tiles.get(x, y)
        meshc.box("tw_sign_post", x - cox, y - coy, gz - 0.3, top - 0.05, 0.038, 0.038, math.atan2(ny, nx), s=0.5)
    ctx.stats["signs"] += 1
    if hasattr(ctx, "sign_log"):
        ctx.sign_log.append((round(x, 2), round(y, 2), round(nx, 3), round(ny, 3)))
    return cz + y1


# ============================================================================== main entry
def build(ctx):
    """ctx: pieces, ends_at, tiles, groups, decal, pt_tags, nodepos, mly, carriage, stats, sig_junctions,
    resample, normals, offset_line, polyline_len, runs_where, inb, urban(x, y), hs, signmat, density_at ..."""
    P = ctx.pieces
    st = ctx.stats
    idx = PieceIndex(P)
    W, Y = "tw_paint_white", "tw_paint_yellow"
    placed_signs = []                                   # (x, y, kind) for de-duplication
    gw_lines = []                                       # give-way line midpoints

    def near_sign(x, y, kinds, r):
        return any(k in kinds and math.hypot(x - a, y - b) < r for a, b, k in placed_signs)

    def real_ends(nid):
        return [(q, e) for q, e in ctx.ends_at.get(nid, ()) if q.drivable and q.hw != "track" and
                q.tags.get("service") not in ("driveway", "parking_aisle", "drive-through")]

    def walk(p, at_end, dist):
        """Point dist metres into piece p from one end, plus the unit direction pointing TOWARDS that end."""
        pt, d = ctx.point_at_dist_from_end(p.pts, dist, from_end=at_end)
        return pt, d

    # ------------------------------------------------------------------ 1. centre lines / lane lines (TSRGD 1004/1005/1008)
    junction_nodes = {n for n in ctx.ends_at if len(real_ends(n)) >= 3}
    crossing_pts = [ctx.nodepos[n] for n, t in ctx.pt_tags.items()
                    if n in ctx.nodepos and (t.get("highway") in ("crossing", "traffic_signals"))]

    def higher_carriage(x, y, p, margin):
        for s in ctx.carriage.g.get((int(math.floor(x / ctx.carriage.cell)), int(math.floor(y / ctx.carriage.cell))), ()):
            q = P[s[5]]
            if q is p or q.way == p.way or q.rank < p.rank:
                continue
            ax, ay, bx, by, half, _ = s
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            if math.hypot(x - ax - t * dx, y - ay - t * dy) < half + margin:
                return True
        return False

    for p in P:
        if not p.drivable or p.hw in ("service", "track", "pedestrian", "living_street") or p.roundabout:
            continue
        fast = p.speed > 18.5
        rs = ctx.resample(p.pts, 2.0)
        if len(rs) < 2:
            continue
        s = [0.0]
        for a, b in zip(rs, rs[1:]):
            s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        Lt = s[-1]
        hz_d = 50.0 if fast else 30.0
        jd0 = 0.0 if p.nids[0] in junction_nodes else 1e9
        jd1 = 0.0 if p.nids[-1] in junction_nodes else 1e9
        # bends: heading change over +-15 m
        head = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(rs, rs[1:])] + [0.0]
        head[-1] = head[-2] if len(head) > 1 else 0.0

        def bend(k):
            k0, k1 = max(k - 7, 0), min(k + 7, len(head) - 1)
            d = abs((head[k1] - head[k0] + math.pi) % (2 * math.pi) - math.pi)
            return d > math.radians(28)

        def hazard(k, x, y):
            if min(s[k] + jd0, Lt - s[k] + jd1) < hz_d:
                return True
            if bend(k):
                return True
            return any(abs(x - cx) < 25 and abs(y - cy) < 25 and math.hypot(x - cx, y - cy) < 25 for cx, cy in crossing_pts)
        if not p.oneway:
            wants = (p.width >= 5.5 and (p.rank >= 5 or p.lanes >= 2 or (p.rank == 4 and p.width >= 6)))
            lm = p.tags.get("lane_markings")
            zone20 = "zone20" in p.tags.get("maxspeed:type", "") or p.tags.get("maxspeed", "").startswith("20")
            if lm == "yes":
                wants = p.width >= 5.0
            elif lm == "no":
                wants = False
            elif zone20 and p.rank <= 5 and p.lanes < 2:
                wants = False                  # 20 mph zone streets are usually left unmarked (aerial audit)
            if not wants:
                if zone20 or lm == "no":
                    st["centre_line_skipped_unmarked"] += 1
                continue
            ot = p.tags.get("overtaking") or p.tags.get("overtaking:motor_vehicle")
            keep = [not higher_carriage(x, y, p, 0.3) for x, y in rs]
            hz = [h for h in (ctx.hatched or []) if h["way"] == p.way]
            if hz:                                  # hand-checked hatched centre strip (TSRGD 1040) replaces the line
                hat = [any(_near_poly(x, y, h["pts"], 4.0) for h in hz) for x, y in rs]
                hw_ = max(h["width"] for h in hz)
                for run_idx in _runs([k and h for k, h in zip(keep, hat)]):
                    seg = [rs[k] for k in run_idx]
                    if len(seg) >= 2:
                        hatched_strip(ctx, seg, hw_, p.zf, W)
                        st["hatched_centre_m"] += ctx.polyline_len(seg)
                keep = [k and not h for k, h in zip(keep, hat)]
            for run_idx in _runs(keep):
                seg = [rs[k] for k in run_idx]
                if len(seg) < 2:
                    continue
                if ot == "no":                     # double continuous white lines (1013.1)
                    for o in (-0.15, 0.15):
                        paint_line(ctx, ctx.offset_line(seg, o), 0.1, None, p.zf, W)
                    st["double_white_m"] += ctx.polyline_len(seg)
                    continue
                # split into hazard / normal stretches
                flags = [hazard(k, *rs[k]) for k in run_idx]
                for sub in _runs_val(flags):
                    pts = [rs[run_idx[k]] for k in sub[1]]
                    if len(pts) < 2:
                        continue
                    if sub[0]:
                        paint_line(ctx, pts, 0.15, (6.0, 3.0) if fast else (4.0, 2.0), p.zf, W, phase=0.0)
                        st["hazard_line_m"] += ctx.polyline_len(pts)
                    else:
                        paint_line(ctx, pts, 0.1, (3.0, 6.0) if fast else (4.0, 5.0), p.zf, W, phase=0.0)
                        st["centre_line_m"] += ctx.polyline_len(pts)
        elif p.lf >= 2:
            n = p.lf
            for li in range(1, n):
                off = p.width / 2 - li * p.width / n
                keep = [not higher_carriage(x, y, p, 0.2) for x, y in rs]
                for run_idx in _runs(keep):
                    seg = [rs[k] for k in run_idx]
                    if len(seg) >= 2:
                        paint_line(ctx, ctx.offset_line(seg, off), 0.1, (2.0, 7.0) if fast else (1.0, 5.0), p.zf, W)
                        st["lane_line_m"] += ctx.polyline_len(seg)

    # ------------------------------------------------------------------ 2. junction control: give way / stop
    stop_nodes = {n for n, t in ctx.pt_tags.items() if t.get("highway") == "stop"}
    mini_nodes = {n for n, t in ctx.pt_tags.items() if t.get("highway") == "mini_roundabout"}
    for n in mini_nodes:
        if n in ctx.nodepos and ctx.inb(*ctx.nodepos[n]):
            x, y = ctx.nodepos[n]
            r = 1.6
            ground(ctx, U.disc_tris(0, 0, r, 24), x, y, 1.0, 0.0, ctx.hs, W, lift=0.04)
            st["mini_roundabouts"] += 1

    def dir_at_node(p, at_end):
        a = p.pts[-1] if at_end else p.pts[0]
        b = p.pts[-2] if at_end else p.pts[1]
        L = math.hypot(a[0] - b[0], a[1] - b[1]) or 1.0
        return (a[0] - b[0]) / L, (a[1] - b[1]) / L          # pointing into the node

    for nid in list(ctx.ends_at):
        if nid in ctx.sig_junctions:
            continue
        drv = real_ends(nid)
        ring = [q for q, _ in drv if q.roundabout]
        mini = nid in mini_nodes
        if len(drv) < 3 and not ring:
            continue
        if ring:
            majors = ring
        elif mini:
            majors = []
        else:
            top = max(q.rank for q, _ in drv)
            tops = [(q, e) for q, e in drv if q.rank == top]
            if len(tops) >= 3 or (len(tops) == 1 and len(drv) >= 3 and False):
                best, pair = -2.0, None
                for i1 in range(len(tops)):
                    for i2 in range(i1 + 1, len(tops)):
                        d1, d2 = dir_at_node(*tops[i1]), dir_at_node(*tops[i2])
                        straight = -(d1[0] * d2[0] + d1[1] * d2[1])
                        if straight > best:
                            best, pair = straight, (tops[i1][0], tops[i2][0])
                majors = list(pair)
            elif len(tops) == 2:
                majors = [tops[0][0], tops[1][0]]
            else:
                # one top road and the rest lower: the top road plus the most collinear other is the through route
                q0 = tops[0]
                d0 = dir_at_node(*q0)
                rest = [(q, e) for q, e in drv if q is not q0[0]]
                q1 = max(rest, key=lambda qe: -(d0[0] * dir_at_node(*qe)[0] + d0[1] * dir_at_node(*qe)[1]) + qe[0].rank * 0.2)
                majors = [q0[0], q1[0]]
        maj_half = max((q.width for q in majors), default=6.0) / 2
        for p, at_end in drv:
            if p in majors or p.roundabout:
                continue
            if p.oneway and not at_end:
                continue
            if ctx.polyline_len(p.pts) < maj_half + 3:
                continue
            back = maj_half + 0.6 if not mini else 3.0
            pt, d = walk(p, at_end, back)
            if pt is None:
                continue
            ux, uy = d[0], d[1]                          # travel direction (towards the node)
            lx, ly = -uy, ux                             # left of travel
            e0 = -(p.width / 2 - 0.2) if p.oneway else 0.1
            e1 = p.width / 2 - 0.2
            A = (pt[0] + lx * e0, pt[1] + ly * e0)
            Bp = (pt[0] + lx * e1, pt[1] + ly * e1)
            is_stop = nid in stop_nodes
            if is_stop:                                  # 1002.1 stop line + STOP legend
                paint_line(ctx, [A, Bp], 0.3, None, p.zf, W)
                tp, _ = walk(p, at_end, back + 3.5)
                if tp:
                    lane_c = 0.0 if p.oneway else p.width / 4
                    ground(ctx, U.ground_text("STOP", 1.6), tp[0] + lx * lane_c, tp[1] + ly * lane_c, ux, uy, p.zf, W)
                st["stop_lines"] += 1
            else:                                        # 1003 double broken give way line (single for mini roundabouts)
                for k, off in enumerate((0.0, 0.5) if not mini else (0.0,)):
                    a2 = (A[0] - ux * off, A[1] - uy * off)
                    b2 = (Bp[0] - ux * off, Bp[1] - uy * off)
                    paint_line(ctx, [a2, b2], 0.2, (0.6, 0.3), p.zf, W, step=0.3)
                st["give_way_lines"] += 1
            gw_lines.append(((A[0] + Bp[0]) / 2, (A[1] + Bp[1]) / 2))
            # 1023 triangle in advance on approaches to busier roads
            major_rank = max((q.rank for q in majors), default=0)
            if not is_stop and not mini and (major_rank >= 4 or ring) and p.rank >= 1 and \
                    ctx.polyline_len(p.pts) > back + 16 and p.hw != "service":
                lane_c = 0.0 if p.oneway else p.width / 4
                tp, _ = walk(p, at_end, back + 15.0)
                if tp:
                    ground(ctx, U.giveway_triangle(2.8 if p.speed < 18.5 else 3.75, 0.9 if p.speed < 18.5 else 1.25),
                           tp[0] + lx * lane_c, tp[1] + ly * lane_c, ux, uy, p.zf, W)
                    st["give_way_triangles"] += 1
            # short hazard centre line on the approach (two-way minor roads wide enough)
            if not p.oneway and p.width >= 5.0 and p.tags.get("lane_markings") != "no":
                seg = []
                for dd in range(int(back) + 1, int(back) + 16):
                    q_, _ = walk(p, at_end, float(dd))
                    if q_:
                        seg.append(q_)
                if len(seg) >= 2:
                    paint_line(ctx, seg[::-1], 0.1, (4.0, 2.0), p.zf, W)
            # signs: give way (on busier junctions / roundabouts) or stop, mini roundabout
            sx, sy = pt[0] + lx * (p.width / 2 + (p.pw * 0.75 if (p.pave_l or p.pave_r) else 0.7)), \
                pt[1] + ly * (p.width / 2 + (p.pw * 0.75 if (p.pave_l or p.pave_r) else 0.7))
            face = None
            if is_stop:
                face, kind = U.sign_stop(), "stop"
            elif mini:
                face, kind = U.sign_roundabout(mini=True), "mini"
            elif ring or major_rank >= 5:
                face, kind = U.sign_giveway(0.75 if p.speed < 18.5 else 0.9), "giveway"
            if face and not near_sign(sx, sy, (kind,), 25.0):
                sign(ctx, face, sx, sy, ctx.hs(sx, sy) + (0.12 if (p.pave_l or p.pave_r) else 0.0), -ux, -uy, push=(lx, ly))
                placed_signs.append((sx, sy, kind))
                st["rule_signs_" + kind] += 1

    # ------------------------------------------------------------------ 3. crossings: zebras (OSM + Mapillary), signal crossings
    zebra_pts = []
    for nid, t in ctx.pt_tags.items():
        if t.get("highway") != "crossing" or nid not in ctx.node_piece:
            continue
        kind = t.get("crossing_ref") or t.get("crossing", "")
        if kind in ("zebra",) or (kind in ("marked", "uncontrolled") and t.get("crossing_ref") != "pelican"):
            p, i = ctx.node_piece[nid]
            if p.drivable and p.hw not in ("service", "track"):
                zebra_pts.append((p, p.pts[i]))
    for r in (ctx.mref or []):
        if r["v"] == "marking--discrete--crosswalk-zebra" and r["piece"].hw not in ("service", "track") and \
                not any(math.hypot(r["x"] - q[0], r["y"] - q[1]) < 20 for _, q in zebra_pts):
            zebra_pts.append((r["piece"], (r["x"], r["y"])))
            st["zebras_from_mapillary"] += 1
    for p, (cx, cy) in zebra_pts:
        ux, uy = piece_dir(p, cx, cy)
        lx, ly = -uy, ux
        hw = p.width / 2 - 0.2
        ctx.groups["markings"].append(ctx.decal("markings", "tw_zebra", [ctx.mk(cx - lx * hw, cy - ly * hw, 2.6, p.zf),
                                                                         ctx.mk(cx + lx * hw, cy + ly * hw, 2.6, p.zf)], 23, 5))
        for sgn in (1, -1):                              # each approach: give way line 1001.1 + zig-zags 1001.3
            tx, ty = ux * sgn, uy * sgn                  # pointing away from the crossing on this side
            gx, gy = cx + tx * 2.4, cy + ty * 2.4
            paint_line(ctx, [(gx - lx * hw, gy - ly * hw), (gx + lx * hw, gy + ly * hw)], 0.2, (0.6, 0.3), p.zf, W, step=0.3)
            zz = U.zigzag(16.0, 8, 0.3)
            for lat in ([hw - 0.15, -(hw - 0.15), 0.0] if not p.oneway else [hw - 0.15, -(hw - 0.15)]):
                pts = [(gx + tx * (0.3 + v) + lx * (lat + u), gy + ty * (0.3 + v) + ly * (lat + u)) for u, v in zz]
                paint_line(ctx, pts, 0.1, None, p.zf, W, step=0.5)
        for sgn in (1, -1):                              # Belisha beacons on both kerbs
            bx = cx + lx * sgn * (p.width / 2 + 0.5)
            by = cy + ly * sgn * (p.width / 2 + 0.5)
            beacon(ctx, bx, by, ctx.hs(bx, by) + 0.12)
        st["zebras"] += 1
    for nid, t in ctx.pt_tags.items():                   # signal-controlled crossings: studs + zig-zags
        kind = t.get("crossing_ref") or t.get("crossing", "")
        if t.get("highway") != "crossing" or nid not in ctx.node_piece or \
                kind not in ("traffic_signals", "pelican", "puffin", "toucan"):
            continue
        p, i = ctx.node_piece[nid]
        if not p.drivable or p.hw in ("service", "track"):
            continue
        cx, cy = p.pts[i]
        ux, uy = piece_dir(p, cx, cy)
        lx, ly = -uy, ux
        hw = p.width / 2 - 0.2
        for off in (-1.2, 1.2):
            paint_line(ctx, [(cx + ux * off - lx * hw, cy + uy * off - ly * hw), (cx + ux * off + lx * hw, cy + uy * off + ly * hw)],
                       0.1, (0.1, 0.3), p.zf, W, step=0.2)
        for sgn in (1, -1):
            tx, ty = ux * sgn, uy * sgn
            gx, gy = cx + tx * 3.5, cy + ty * 3.5
            zz = U.zigzag(16.0, 8, 0.3)
            for lat in ([hw - 0.15, -(hw - 0.15), 0.0] if not p.oneway else [hw - 0.15, -(hw - 0.15)]):
                pts = [(gx + tx * (0.3 + v) + lx * (lat + u), gy + ty * (0.3 + v) + ly * (lat + u)) for u, v in zz]
                paint_line(ctx, pts, 0.1, None, p.zf, W, step=0.5)
        st["signal_crossings"] += 1

    # ------------------------------------------------------------------ 4. Mapillary carriageway markings
    jpts_ = [ctx.nodepos[n] for n in junction_nodes if n in ctx.nodepos]
    roundels = []

    def near_any_j(x, y, r):
        return any(abs(a - x) < r and abs(b - y) < r and math.hypot(a - x, b - y) < r for a, b in jpts_)
    arrow_kind = {"marking--discrete--arrow--straight": "straight", "marking--discrete--arrow--left": "left",
                  "marking--discrete--arrow--right": "right", "marking--discrete--arrow--split-left-or-straight": "left_straight",
                  "marking--discrete--arrow--split-right-or-straight": "right_straight"}
    texts = {"marking--discrete--text--slow": ("SLOW", W), "marking--discrete--text--stop": ("STOP", W),
             "marking--discrete--text--bus": ("BUS", W), "marking--discrete--text--school": ("SCHOOL", Y)}
    for r in (ctx.mref or []):
        v = r["v"]
        if v not in arrow_kind and v not in texts and not v.startswith("marking--discrete--text--") and \
                v not in ("marking--discrete--give-way-single", "marking--discrete--give-way-row"):
            continue
        p, (tx, ty) = r["piece"], r["t"]
        if p.hw == "track":
            continue
        px, py = r["x"], r["y"]
        lx, ly = -ty, tx
        if p.oneway and p.lf >= 2:
            lane_w = p.width / p.lf
            lat_c = [p.width / 2 - (li + 0.5) * lane_w for li in range(p.lf)]
            lat = min(lat_c, key=lambda c: abs(c - r["lat"]))
        else:
            lat = 0.0 if p.oneway else p.width / 4      # the left (UK) lane of the camera's direction of travel
        cx_, cy_ = px + lx * lat, py + ly * lat
        fast = p.speed > 18.5
        if v in arrow_kind:
            L = 6.0 if fast else 4.5
            ground(ctx, U.arrow_glyph(arrow_kind[v], L, 0.6), cx_ - tx * L / 2, cy_ - ty * L / 2, tx, ty, p.zf, W)
            st["arrows"] += 1
        elif v in texts:
            txt, mat = texts[v]
            h = 2.8 if fast else 1.6
            ground(ctx, U.ground_text(txt, h), cx_ - tx * h / 2, cy_ - ty * h / 2, tx, ty, p.zf, mat)
            st["road_text"] += 1
        elif v.startswith("marking--discrete--text--") and v.split("--")[-1].isdigit():
            # the number painted is the road's resolved limit (same source as the signs and the AI), so a misread
            # "50" can never sit next to a "30"; one roundel per road and direction within 30 m
            num = str(p.mph)
            if p.mph not in (20, 30, 40, 50, 60):
                continue
            if any(k == (p.way, round(tx, 1), round(ty, 1)) and math.hypot(cx_ - a, cy_ - b) < 30 for a, b, k in roundels):
                st["road_roundels_merged"] += 1
                continue
            roundels.append((cx_, cy_, (p.way, round(tx, 1), round(ty, 1))))
            if v.split("--")[-1] != num:
                st["road_roundels_corrected"] += 1
            ground(ctx, U.roundel_text(num, 2.4 if fast else 1.6), cx_ - tx * 0.8, cy_ - ty * 0.8, tx, ty, p.zf, W)
            st["road_roundels"] += 1
        else:                                            # give way line seen in imagery: only at junction mouths
            if any(math.hypot(px - a, py - b) < 10 for a, b in gw_lines) or not near_any_j(px, py, 25):
                continue
            e0, e1 = (-(p.width / 2 - 0.2), p.width / 2 - 0.2) if p.oneway else (0.1, p.width / 2 - 0.2)
            A = (px + lx * e0, py + ly * e0)
            Bp = (px + lx * e1, py + ly * e1)
            for off in (0.0, 0.5):
                paint_line(ctx, [(A[0] - tx * off, A[1] - ty * off), (Bp[0] - tx * off, Bp[1] - ty * off)], 0.2, (0.6, 0.3),
                           p.zf, W, step=0.3)
            gw_lines.append((px, py))
            st["give_way_lines_from_mapillary"] += 1

    # ------------------------------------------------------------------ 4b. yellow box junctions (TSRGD 1043)
    for bx in (ctx.boxes or []):
        box_junction(ctx, bx, real_ends, Y)
    # ------------------------------------------------------------------ 4c. chevrons at splits/merges, car-park bays
    chevron_areas(ctx, real_ends, W)
    carpark_bays(ctx, W)

    # ------------------------------------------------------------------ 5. traffic calming (OSM): humps, tables, cushions
    for nid, t in ctx.pt_tags.items():
        tc = t.get("traffic_calming")
        if tc not in ("hump", "bump", "table", "cushion", "yes") or nid not in ctx.node_piece:
            continue
        p, i = ctx.node_piece[nid]
        if not p.drivable:
            continue
        cx, cy = p.pts[i]
        ux, uy = piece_dir(p, cx, cy)
        hump(ctx, p, cx, cy, ux, uy, tc)
        st["traffic_calming_" + tc] += 1

    # ------------------------------------------------------------------ 6. signs from Mapillary (denoised, real positions)
    oneway_exits = [p.pts[-1] for p in P if p.drivable and p.oneway and not p.roundabout]
    jn_pts = [ctx.nodepos[n] for n in junction_nodes if n in ctx.nodepos] + \
        [q for p in P if p.roundabout for q in (p.pts[0], p.pts[-1])]

    def near_any(pts, x, y, r):
        return any(abs(a - x) < r and abs(b - y) < r and math.hypot(a - x, b - y) < r for a, b in pts)
    src = ctx.mref if ctx.mref is not None else []
    for r in src:
        v = r["v"]
        face = U.mapillary_face(v)
        if face is None:
            continue
        p, (tx, ty) = r["piece"], r["t"]
        x0, y0 = r["x"], r["y"]
        # plausibility (what a real UK sign of that kind needs around it)
        if v.startswith("regulatory--maximum-speed-limit-"):
            n_ = int(v.split("limit-")[1].split("--")[0])
            if n_ in (5, 10, 15) and p.rank >= 3:
                st["mly_dropped_implausible"] += 1
                continue
            # a speed sign shows the limit of the road it stands on or of the road it leads into; anything else is a
            # misread 20/30/50 and would contradict the carriageway roundels and the AI
            ok_ = {p.mph}
            for nd_ in (p.nids[0], p.nids[-1]):
                for q_, _ in ctx.ends_at.get(nd_, ()):
                    if q_.drivable:
                        ok_.add(q_.mph)
            if n_ >= 10 and n_ not in ok_:
                st["mly_dropped_speed_mismatch"] += 1
                continue
        if v in ("regulatory--no-entry--g1",) and not near_any(oneway_exits, x0, y0, 40) and r["n_img"] < 4:
            st["mly_dropped_implausible"] += 1
            continue
        if v in ("regulatory--yield--g1", "regulatory--stop--g1", "regulatory--stop--g10") and \
                not near_any(jn_pts, x0, y0, 50) and r["n_img"] < 4:
            st["mly_dropped_implausible"] += 1
            continue
        lx, ly = -ty, tx
        if v in ("regulatory--keep-left--g1", "regulatory--keep-right--g1"):
            # these stand on traffic islands: only where the map has one (two one-way carriageways split around it)
            isl = None
            if p.oneway:
                cands = {q for i_ in (-1, 0, 1) for j_ in (-1, 0, 1)
                         for q, _ in idx.g.get((int(math.floor(x0 / idx.cell)) + i_, int(math.floor(y0 / idx.cell)) + j_), ())}
                for q in cands:
                    if q is p or not q.oneway or not q.drivable:
                        continue
                    hit = None
                    for (ax, ay), (bx, by) in zip(q.pts, q.pts[1:]):
                        dx, dy = bx - ax, by - ay
                        L2 = dx * dx + dy * dy
                        if L2 < 1e-9 or min(abs(ax - x0), abs(bx - x0)) > 40:
                            continue
                        t_ = max(0.0, min(1.0, ((x0 - ax) * dx + (y0 - ay) * dy) / L2))
                        qx, qy = ax + t_ * dx, ay + t_ * dy
                        d = math.hypot(qx - x0, qy - y0)
                        if d < 14 and (dx * tx + dy * ty) < 0 and (hit is None or d < hit[0]):
                            hit = (d, qx, qy, q)
                    if hit and hit[0] - p.width / 2 - hit[3].width / 2 >= 1.0:
                        isl = ((x0 + hit[1]) / 2, (y0 + hit[2]) / 2)
                        break
            if isl is None:
                st["mly_dropped_no_island"] += 1
                continue
            sign(ctx, face, isl[0], isl[1], ctx.hs(*isl) + 0.12, -tx, -ty, bottom=0.6)
            placed_signs.append((isl[0], isl[1], v))
            st["signs_from_mapillary"] += 1
            continue
        # kerb: UK signs stand on the near side unless clearly photographed on the off side
        right = r["lat"] < -(p.width / 2 + 1.0)
        s_ = -1 if right else 1
        along_piece = (tx * (p.pts[-1][0] - p.pts[0][0]) + ty * (p.pts[-1][1] - p.pts[0][1])) >= 0
        left_is_piece_left = along_piece
        has_pave = (p.pave_l if (left_is_piece_left == (s_ > 0)) else p.pave_r)
        off = p.width / 2 + (p.pw * 0.8 if has_pave else 0.8)
        x, y = x0 + lx * s_ * off, y0 + ly * s_ * off
        if near_sign(x, y, (v,), 3.0):
            continue
        if sign(ctx, face, x, y, ctx.hs(x, y) + (0.12 if has_pave else 0.0), -tx, -ty, push=(lx * s_, ly * s_)) is not None:
            placed_signs.append((x, y, v))
            st["signs_from_mapillary"] += 1

    # ------------------------------------------------------------------ 7. rule signs: no entry at one-way exits, speed terminals
    for p in P:
        if not p.drivable or not p.oneway or p.roundabout or p.nids[-1] is None:
            continue
        nid = p.nids[-1]
        others = [(q, e) for q, e in ctx.ends_at.get(nid, ()) if q is not p and q.drivable]
        arrivals = [q for q, e in others if (not q.oneway) or e]
        if not arrivals or ctx.polyline_len(p.pts) < 8:
            continue
        pt, d = walk(p, True, 3.0)
        if pt is None:
            continue
        ux, uy = d[0], d[1]                              # travel direction at the exit
        if near_sign(pt[0], pt[1], ("regulatory--no-entry--g1", "noentry"), 30.0):
            continue
        lx, ly = -uy, ux
        for s_ in (1, -1):
            off = p.width / 2 + 0.7
            x, y = pt[0] + lx * s_ * off, pt[1] + ly * s_ * off
            sign(ctx, U.sign_no_entry(), x, y, ctx.hs(x, y) + 0.12, ux, uy, push=(lx * s_, ly * s_), back=(-ux, -uy))
        placed_signs.append((pt[0], pt[1], "noentry"))
        st["rule_signs_no_entry"] += 1

    # speed limit terminal signs where the limit changes along a named road (if not photographed)
    for nid, lst in ctx.ends_at.items():
        drv = [(q, e) for q, e in lst if q.drivable and q.rank >= 2]
        for i1 in range(len(drv)):
            for i2 in range(len(drv)):
                (a, ea), (b, eb) = drv[i1], drv[i2]
                if a is b or a.mph == b.mph:
                    continue
                if not (a.tags.get("name") and a.tags.get("name") == b.tags.get("name")) and \
                        not (a.tags.get("ref") and a.tags.get("ref") == b.tags.get("ref")):
                    continue
                if b.oneway and eb:                      # can't drive into b from this node
                    continue
                pt, d = walk(b, eb, 4.0)                 # 4 m into the new limit
                if pt is None:
                    continue
                tx, ty = -d[0], -d[1]                    # direction of travel into b (away from node)
                if any(k.startswith("regulatory--maximum-speed-limit") or k in ("speedterm", "regulatory--end-of-prohibition--g1",
                                                                            "regulatory--speed-limit-zone--g1")
                       for a_, b_, k in placed_signs if math.hypot(pt[0] - a_, pt[1] - b_) < 60):
                    continue
                face = U.sign_nsl(0.75) if b.mph >= 60 and not b.urban else U.sign_speed(b.mph, 0.6 if b.mph <= 40 else 0.75)
                lx, ly = -ty, tx
                for s_ in ((1, -1) if not b.oneway or b.lf >= 1 else (1,)):
                    off = b.width / 2 + 0.8
                    x, y = pt[0] + lx * s_ * off, pt[1] + ly * s_ * off
                    sign(ctx, face, x, y, ctx.hs(x, y), -tx, -ty, push=(lx * s_, ly * s_))
                placed_signs.append((pt[0], pt[1], "speedterm"))
                st["rule_signs_speed"] += 1


def beacon(ctx, x, y, gz):
    """Belisha beacon: black/white banded post with an amber globe."""
    meshc, cox, coy = ctx.tiles.get(x, y)
    meshv, vox, voy = ctx.tiles.get(x, y, visual=True)
    for k in range(8):
        z0 = gz + k * 0.32
        mat = "tw_sign_black" if k % 2 == 0 else "tw_sign_white"
        (meshc if k == 0 else meshv).box(mat, x - (cox if k == 0 else vox), y - (coy if k == 0 else voy), z0, z0 + 0.32,
                                         0.045, 0.045, 0.0, s=0.5)
    # globe: two stacked octagonal frustums
    r = 0.17
    zc = gz + 2.56 + r
    for zz0, zz1, r0, r1 in ((zc - r, zc, r * 0.4, r), (zc, zc + r, r, r * 0.4)):
        ring0 = [(x + r0 * math.cos(a * math.pi / 4) - vox, y + r0 * math.sin(a * math.pi / 4) - voy, zz0) for a in range(8)]
        ring1 = [(x + r1 * math.cos(a * math.pi / 4) - vox, y + r1 * math.sin(a * math.pi / 4) - voy, zz1) for a in range(8)]
        for a in range(8):
            b = (a + 1) % 8
            meshv.poly("tw_beacon", [ring0[a], ring0[b], ring1[b], ring1[a]], [(0, 0)] * 4,
                       (math.cos((a + 0.5) * math.pi / 4), math.sin((a + 0.5) * math.pi / 4), 0))
    ctx.stats["belisha_beacons"] += 1


def hump(ctx, p, cx, cy, ux, uy, kind):
    """Speed hump (75 mm round-top, 3.7 m), speed table (flat top), cushion (pads) or short bump, as collidable mesh
    with the TSRGD 1062 white triangles."""
    lx, ly = -uy, ux
    mesh, mox, moy = ctx.tiles.get(cx, cy)
    hwid = p.width / 2 - 0.25
    if kind == "table":
        prof = [(-4.6, 0.0), (-3.0, 0.075), (3.0, 0.075), (4.6, 0.0)]
    elif kind == "bump":
        prof = [(-0.45, 0.0), (-0.15, 0.06), (0.15, 0.06), (0.45, 0.0)]
    else:
        prof = [(-1.85 + 3.7 * k / 10, 0.075 * math.sin(math.pi * k / 10)) for k in range(11)]
    pads = [(-hwid, hwid)]
    if kind == "cushion":
        pads = []
        lanes = [p.width / 4, -p.width / 4] if not p.oneway else [0.0]
        for c in lanes:
            pads.append((c - 0.85, c + 0.85))
        prof = [(-1.5, 0.0), (-1.0, 0.07), (1.0, 0.07), (1.5, 0.0)]

    def Z(x, y):
        return p.zf(x, y)
    for (u0, u1) in pads:
        for (s0, h0), (s1, h1) in zip(prof, prof[1:]):
            q = [(cx + ux * s0 + lx * u0, cy + uy * s0 + ly * u0, h0), (cx + ux * s1 + lx * u0, cy + uy * s1 + ly * u0, h1),
                 (cx + ux * s1 + lx * u1, cy + uy * s1 + ly * u1, h1), (cx + ux * s0 + lx * u1, cy + uy * s0 + ly * u1, h0)]
            mesh.poly("tw_hump", [(a - mox, b - moy, Z(a, b) + h + 0.01) for a, b, h in q],
                      [(a * 0.3, b * 0.3) for a, b, _ in q], (0, 0, 1))
        # sides
        for u in (u0, u1):
            for (s0, h0), (s1, h1) in zip(prof, prof[1:]):
                a = (cx + ux * s0 + lx * u, cy + uy * s0 + ly * u)
                b = (cx + ux * s1 + lx * u, cy + uy * s1 + ly * u)
                mesh.poly("tw_hump", [(a[0] - mox, a[1] - moy, Z(*a) - 0.05), (b[0] - mox, b[1] - moy, Z(*b) - 0.05),
                                      (b[0] - mox, b[1] - moy, Z(*b) + h1 + 0.01), (a[0] - mox, a[1] - moy, Z(*a) + h0 + 0.01)],
                          [(0, 0)] * 4, (lx * (1 if u > 0 else -1), ly * (1 if u > 0 else -1), 0))
    # white triangles on the up-slopes, pointing in the direction of travel (both directions on two-way roads)
    if kind in ("hump", "table", "yes", "cushion"):
        width = p.width - 0.6
        for sgn in ((1, -1) if not p.oneway else (1,)):
            tx, ty = ux * sgn, uy * sgn
            start = prof[0][0]
            half_w = width / 2 if p.oneway else width / 4
            lat = 0.0 if p.oneway else width / 4
            llx, lly = -ty, tx
            ox_, oy_ = cx + tx * start + llx * lat, cy + ty * start + lly * lat
            tris = U.hump_triangles(half_w * 2, size=0.9 if kind != "cushion" else 0.6)
            ground(ctx, tris, ox_, oy_, tx, ty, lambda x, y: hump_z(p, x, y, cx, cy, ux, uy, prof), W_PAINT, lift=0.02)


W_PAINT = "tw_paint_white"


def hump_z(p, x, y, cx, cy, ux, uy, prof):
    s = (x - cx) * ux + (y - cy) * uy
    h = 0.0
    for (s0, h0), (s1, h1) in zip(prof, prof[1:]):
        if s0 <= s <= s1:
            h = h0 + (h1 - h0) * (s - s0) / max(s1 - s0, 1e-6)
    return p.zf(x, y) + h + 0.01


def piece_dir(p, x, y):
    """Unit direction of piece p (in node order) at the segment nearest to (x, y)."""
    best, bd = None, 1e18
    for (ax, ay), (bx, by) in zip(p.pts, p.pts[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-9:
            continue
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        d = (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2
        if d < bd:
            L = math.sqrt(L2)
            bd, best = d, (dx / L, dy / L)
    return best or (1.0, 0.0)


def _runs(keep):
    out, cur = [], []
    for k, v in enumerate(keep):
        if v:
            cur.append(k)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _runs_val(flags):
    out = []
    for k, v in enumerate(flags):
        if out and out[-1][0] == v:
            out[-1][1].append(k)
        else:
            if out:
                out[-1][1].append(k)                 # overlap one sample so stretches join
            out.append((v, [k]))
    return out


# ============================================================================== Mapillary denoising
SIGN_PREFIX = ("regulatory--", "warning--", "information--parking", "information--dead-end", "complementary--")


def refine_mapillary(detail_path, raw, pieces, proj, inb, stats):
    """Denoise Mapillary detections using the camera poses of the images that saw each object.

    For every sign / marking: drop low-confidence (seen in < 2 images) and stale ones (newer imagery of the spot no longer
    shows it); find the road and the direction of travel from the cameras that photographed it (cameras sit in the
    traffic stream the sign is for: far more reliable than snapping the triangulated point to the nearest road);
    constrain the position along the road to just beyond the last camera that saw it; merge duplicates.
    Returns refined dicts: v, x, y (on the road centreline), piece, t (travel dir), lat (signed lateral offset of the
    raw detection, + = left of travel), n_img, n (face normal).
    """
    if not os.path.exists(detail_path):
        return None
    det = json.load(open(detail_path))
    idx = PieceIndex(pieces)
    # all camera positions with capture times (imagery coverage, for staleness)
    cams_all = defaultdict(list)                  # 25 m grid cell -> [(x, y, t_ms)]
    feats = []
    for f in det:
        imgs = (f.get("images") or {}).get("data", [])
        lon, lat = f["geometry"]["coordinates"]
        x, y = proj(lat, lon)
        if not inb(x, y):
            continue
        cams = []
        for im in imgs:
            g = im.get("computed_geometry")
            if not g:
                continue
            cx, cy = proj(g["coordinates"][1], g["coordinates"][0])
            a = im.get("computed_compass_angle")
            tms = im.get("captured_at") or 0
            cams.append((cx, cy, None if a is None else (math.sin(math.radians(a)), math.cos(math.radians(a))), tms))
            cams_all[(int(cx // 25), int(cy // 25))].append((cx, cy, tms, cams[-1][2]))
        b = f.get("aligned_direction")
        n = (math.sin(math.radians(b)), math.cos(math.radians(b))) if b is not None else None
        last = max((c[3] for c in cams), default=0)
        feats.append({"v": f["object_value"], "x": x, "y": y, "n": n, "cams": cams, "last": last, "id": f["id"]})
    out, drop = [], defaultdict(int)
    YEAR = 365.25 * 86400 * 1000
    for f in feats:
        sign_like = f["v"].startswith(SIGN_PREFIX)
        if len(f["cams"]) < 2:
            drop["one_image"] += 1
            continue
        # staleness: imagery of this spot newer than 2 years after the object was last seen
        newest = 0
        cx0, cy0 = int(f["x"] // 25), int(f["y"] // 25)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for cx, cy, tms, h in cams_all.get((cx0 + i, cy0 + j), ()):
                    if tms <= newest or h is None or math.hypot(cx - f["x"], cy - f["y"]) > 35:
                        continue
                    # only cameras that would have seen it: in front of the face, looking at it (signs); objects such
                    # as lamps or cabinets are visible from any side, so any newer camera within 20 m counts
                    if not f["v"].startswith(SIGN_PREFIX):
                        if math.hypot(cx - f["x"], cy - f["y"]) > 20:
                            continue
                    elif f["n"] is not None:
                        if (cx - f["x"]) * f["n"][0] + (cy - f["y"]) * f["n"][1] < 3.0:
                            continue
                        if -(h[0] * f["n"][0] + h[1] * f["n"][1]) < 0.6:
                            continue
                    newest = tms
        if newest - f["last"] > 2 * YEAR:
            drop["stale"] += 1
            continue
        # road + direction from the cameras
        votes = defaultdict(float)
        heads = defaultdict(lambda: [0.0, 0.0])
        for cx, cy, h, tms in f["cams"]:
            hit = idx.nearest(cx, cy, 6.0)
            if not hit or h is None:
                continue
            d, p, k, t_, (px, py), (ux, uy), side = hit
            sgn = 1 if (h[0] * ux + h[1] * uy) >= 0 else -1
            if p.oneway and sgn < 0:
                continue
            if sign_like and f["n"] is not None and (f["n"][0] * h[0] + f["n"][1] * h[1]) > -0.2:
                continue                              # camera not facing the sign's face
            votes[(p.idx, sgn)] += 1.0
            heads[(p.idx, sgn)][0] += ux * sgn
            heads[(p.idx, sgn)][1] += uy * sgn
        if votes:
            (pi, sgn), w = max(votes.items(), key=lambda kv: kv[1])
            p = pieces[pi]
            # project the detection onto that piece
            best = None
            for k, ((ax, ay), (bx, by)) in enumerate(zip(p.pts, p.pts[1:])):
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                if L2 < 1e-9:
                    continue
                tt = max(0.0, min(1.0, ((f["x"] - ax) * dx + (f["y"] - ay) * dy) / L2))
                qx, qy = ax + tt * dx, ay + tt * dy
                dd = math.hypot(f["x"] - qx, f["y"] - qy)
                if best is None or dd < best[0]:
                    L = math.sqrt(L2)
                    best = (dd, qx, qy, dx / L, dy / L)
            dd, qx, qy, ux, uy = best
            if dd > 25:
                drop["far_from_camera_road"] += 1
                continue
            tx, ty = ux * sgn, uy * sgn
            # signs stand beyond the last camera that saw them (seen from behind on approach)
            if sign_like:
                ahead = [((cx - qx) * tx + (cy - qy) * ty) for cx, cy, h, _ in f["cams"]]
                lastcam = max(ahead)
                if lastcam > -2.0:
                    shift = lastcam + 2.0
                    if shift < 15:
                        qx, qy = qx + tx * shift, qy + ty * shift
            lat = (f["x"] - qx) * -ty + (f["y"] - qy) * tx
            out.append({"v": f["v"], "x": qx, "y": qy, "piece": p, "t": (tx, ty), "lat": lat, "n_img": len(f["cams"]),
                        "n": f["n"], "raw": (f["x"], f["y"])})
        else:
            drop["no_camera_road"] += 1
    # duplicates: same class, same piece/way + direction, within 12 m
    out.sort(key=lambda r: -r["n_img"])
    kept = []
    for r in out:
        dup = False
        for k in kept:
            if k["v"] == r["v"] and k["piece"].way == r["piece"].way and \
                    (k["t"][0] * r["t"][0] + k["t"][1] * r["t"][1]) > 0.5 and \
                    math.hypot(k["x"] - r["x"], k["y"] - r["y"]) < 12 and (k["lat"] > 0) == (r["lat"] > 0):
                dup = True
                break
        if dup:
            drop["duplicate"] += 1
            continue
        kept.append(r)
    for k_, v_ in drop.items():
        stats["mly_dropped_" + k_] = v_
    stats["mly_refined"] = len(kept)
    return kept


def clear_spot(ctx, x, y, nx, ny, margin=0.45, maxpush=5.0):
    """Move a post position (x, y) along (nx, ny) until it is off every carriageway and not inside a building."""
    for step in range(int(maxpush / 0.25) + 1):
        px, py = x + nx * step * 0.25, y + ny * step * 0.25
        if ctx.carriage.inside(px, py, margin):
            continue
        # building mask is on the 2 m terrain grid: on narrow terraced pavements it covers the footway, so only
        # refuse spots well away from the kerb
        if ctx.bld is not None and step * 0.25 > 2.5 and ctx.mask_at(ctx.bld, px, py):
            return None
        return px, py
    return None


def _near_poly(x, y, pts, r):
    for (ax, ay), (bx_, by_) in zip(pts, pts[1:]):
        if min(ax, bx_) - r > x or max(ax, bx_) + r < x or min(ay, by_) - r > y or max(ay, by_) + r < y:
            continue
        dx, dy = bx_ - ax, by_ - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        if math.hypot(x - ax - t * dx, y - ay - t * dy) < r:
            return True
    return False


def hatched_strip(ctx, seg, width, z_of, mat):
    """Hatched centre (TSRGD 1040.2): broken boundary lines either side, diagonal hatching between."""
    hw = width / 2
    for o in (-hw, hw):
        paint_line(ctx, ctx.offset_line(seg, o), 0.1, (2.0, 1.0), z_of, mat, phase=0.0)
    dense = ctx.resample(seg, 0.5)
    ns = ctx.normals(dense)
    acc, nxt = 0.0, 1.5
    for k in range(1, len(dense)):
        acc += math.dist(dense[k - 1], dense[k])
        if acc < nxt or k + 3 >= len(dense):
            continue
        nxt = acc + 3.0
        (x, y), (nx, ny) = dense[k], ns[k]
        tx, ty = ny, -nx                                 # along the road
        a = (x + nx * (hw - 0.15) - tx * (hw - 0.15), y + ny * (hw - 0.15) - ty * (hw - 0.15))
        b = (x - nx * (hw - 0.15) + tx * (hw - 0.15), y - ny * (hw - 0.15) + ty * (hw - 0.15))
        paint_line(ctx, [a, b], 0.15, None, z_of, mat, step=0.3)


def chevron_areas(ctx, real_ends, W):
    """Chevrons (TSRGD 1042) in the wedge where a one-way road splits in two (slip roads, one-way splits) or two
    merge: paved, solid boundary along both branch edges, chevrons pointing at the oncoming traffic."""
    st = ctx.stats
    done = set()
    for n, ends in ctx.ends_at.items():
        allr = [(q, a) for q, a in real_ends(n) if not q.roundabout and q.rank >= 4]
        ones = [(q, a) for q, a in allr if q.oneway]
        if len(ones) < 2 or n not in ctx.nodepos:
            continue
        nx0, ny0 = ctx.nodepos[n]
        dirs = []
        for q, a in ones:
            pt, _ = ctx.point_at_dist_from_end(q.pts, 12.0, from_end=a)
            dirs.append(None if pt is None else math.atan2(pt[1] - ny0, pt[0] - nx0))
        best = None
        for i in range(len(ones)):
            for j in range(i + 1, len(ones)):
                if dirs[i] is None or dirs[j] is None:
                    continue
                ang = abs((dirs[i] - dirs[j] + math.pi) % (2 * math.pi) - math.pi)
                if ang < math.radians(35) and (best is None or ang < best[0]):
                    best = (ang, i, j)
        if best is None:
            continue
        pair = [ones[best[1]], ones[best[2]]]
        arr = sum(1 for _, a in pair if a)
        style, upstream_at_node = ("chevron", True) if arr == 0 else (("chevron", False) if arr == 2 else ("hatch", True))
        (A, ae), (B, be) = pair
        if max(A.speed, B.speed) < 13.0 or n in done:
            continue
        done.add(n)
        left, right, mids, gaps = [], [], [], []
        for d in [i * 1.0 for i in range(1, 90)]:
            pa, da = ctx.point_at_dist_from_end(A.pts, d, from_end=ae)
            if pa is None:
                break
            # nearest point on B
            best = None
            for (bx_, by_), (cx_, cy_) in zip(B.pts, B.pts[1:]):
                dx, dy = cx_ - bx_, cy_ - by_
                L2 = dx * dx + dy * dy
                t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((pa[0] - bx_) * dx + (pa[1] - by_) * dy) / L2))
                q_ = (bx_ + t * dx, by_ + t * dy)
                dd = math.dist(pa, q_)
                if best is None or dd < best[0]:
                    best = (dd, q_)
            dist, pb = best
            gap = dist - (A.width + B.width) / 2
            if gap > 5.0:
                break
            if gap < 0.4:
                continue
            ux, uy = (pb[0] - pa[0]) / dist, (pb[1] - pa[1]) / dist
            ea = (pa[0] + ux * A.width / 2, pa[1] + uy * A.width / 2)
            eb = (pb[0] - ux * B.width / 2, pb[1] - uy * B.width / 2)
            left.append(ea); right.append(eb)
            mids.append(((ea[0] + eb[0]) / 2, (ea[1] + eb[1]) / 2)); gaps.append(gap)
        if len(mids) < 8:
            continue
        z_of = A.zf
        mk = lambda x, y, w: [round(x, 3), round(y, 3), round(z_of(x, y) + 0.005, 3), round(w, 2)]
        ctx.groups["markings"].append(ctx.decal("markings", "tw_asphalt_main",
                                                [mk(x, y, g + 0.8) for (x, y), g in zip(mids, gaps)], 13, 16))
        paint_line(ctx, left, 0.15, None, z_of, W)
        paint_line(ctx, right, 0.15, None, z_of, W)
        if style == "hatch":                                # opposing traffic: diagonal hatching (TSRGD 1040)
            from shapely.geometry import Polygon, LineString
            wedge = Polygon(left + right[::-1])
            if not wedge.is_valid:
                wedge = wedge.buffer(0)
            wedge = wedge.buffer(-0.2)
            for k in range(2, len(mids) - 1, 3):
                (mx, my), g = mids[k], gaps[k] + 2
                dx, dy = mids[k + 1][0] - mids[k - 1][0], mids[k + 1][1] - mids[k - 1][1]
                L = math.hypot(dx, dy) or 1.0
                ux, uy = dx / L, dy / L
                vx, vy = (ux - uy) / math.sqrt(2), (uy + ux) / math.sqrt(2)          # 45 degrees to the road
                ln = LineString([(mx - vx * g, my - vy * g), (mx + vx * g, my + vy * g)]).intersection(wedge)
                for gg in getattr(ln, "geoms", [ln]):
                    if gg.geom_type == "LineString" and gg.length > 0.3:
                        paint_line(ctx, list(gg.coords), 0.15, None, z_of, W, step=0.3)
            st["split_hatch_areas"] += 1
            continue
        fast = max(A.speed, B.speed) >= 17.5
        sp, sw = (9.0, 0.6) if fast else (6.0, 0.4)
        k = 3
        while k < len(mids) - 2:
            # apex on the midline, arms back to the edges a little downstream of it
            j = min(len(mids) - 1, k + max(1, int(gaps[k] * 0.7)))
            if not upstream_at_node:
                j = max(0, k - max(1, int(gaps[k] * 0.7)))
            for edge in (left, right):
                paint_line(ctx, [mids[k], edge[j]], sw, None, z_of, W, step=0.3)
            k += int(sp)
        st["chevron_areas"] += 1


def carpark_bays(ctx, W):
    """White bay lines (2.4 x 4.8 m) either side of every car-park aisle inside a surface car park."""
    from shapely.geometry import Polygon, Point, box as sbox
    from shapely import STRtree
    polys = []
    for r in ctx.parking or []:
        if len(r) >= 4:
            pg = Polygon(r)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.area > 150:
                polys.append(pg.buffer(-0.3))
    if not polys:
        return
    tree = STRtree(polys)
    zf = ctx.hs
    for p in ctx.pieces:
        if p.hw != "service" or p.tags.get("service") != "parking_aisle" or not p.drivable:
            continue
        rs = ctx.resample(p.pts, 0.5)
        if len(rs) < 10:
            continue
        mid = rs[len(rs) // 2]
        cand = [polys[i] for i in tree.query(Point(mid)) if polys[i].contains(Point(mid))]
        if not cand:
            continue
        pg = cand[0]
        ns = ctx.normals(rs)
        L = ctx.polyline_len(rs)
        acc, nxt = 0.0, 5.0
        for k in range(1, len(rs)):
            acc += math.dist(rs[k - 1], rs[k])
            if acc < nxt or acc > L - 5.0:
                continue
            nxt = acc + 2.4
            (x, y), (nx, ny) = rs[k], ns[k]
            k0, k1 = max(k - 8, 0), min(k + 8, len(ns) - 1)          # +-4 m: no bays round tight aisle bends
            if ns[k0][0] * ns[k1][0] + ns[k0][1] * ns[k1][1] < math.cos(math.radians(15)):
                continue
            for sgn in (1, -1):
                a = (x + sgn * nx * (p.width / 2 + 0.1), y + sgn * ny * (p.width / 2 + 0.1))
                b = (x + sgn * nx * (p.width / 2 + 4.8), y + sgn * ny * (p.width / 2 + 4.8))
                if not (pg.contains(Point(a)) and pg.contains(Point(b))):
                    continue
                if ctx.carriage.inside(b[0], b[1], 0.2, exclude=p.idx) or ctx.mask_at(ctx.bld, *b):
                    continue
                paint_line(ctx, [a, b], 0.1, None, zf, W, step=0.5)
                ctx.stats["carpark_bay_lines"] += 1


def box_junction(ctx, bx, real_ends, mat):
    """Yellow box: kerb-to-kerb over the junction area (out to the mouths of every arm), yellow border plus a
    criss-cross lattice at 45 degrees to the main road, lines 1.5-2 m apart."""
    import shapely
    from shapely.geometry import LineString, Polygon, MultiPoint
    from shapely.ops import unary_union
    x, y = bx["x"], bx["y"]
    if bx.get("polygon"):
        # outline measured from a photo (level metres): boxes that cover only some lanes or run along the road
        poly = Polygon(bx["polygon"])
        if not poly.is_valid:
            poly = poly.buffer(0)
        cx, cy = poly.centroid.x, poly.centroid.y
        main, bd = None, 1e9
        for q in ctx.pieces:
            if not q.drivable or q.deck is not None:
                continue
            for qx, qy in q.pts:
                d = (qx - cx) ** 2 + (qy - cy) ** 2
                if d < bd:
                    bd, main = d, q
        if main is None:
            ctx.stats["box_junctions_unmatched"] += 1
            return
        _box_paint(ctx, poly, main, cx, cy, mat)
        return
    best = None
    for n, (px, py) in ctx.nodepos.items():
        if abs(px - x) > 35 or abs(py - y) > 35:
            continue
        e = real_ends(n)
        if len(e) >= 3:
            d = math.hypot(px - x, py - y)
            if d < 35 and (best is None or d < best[0]):
                best = (d, n, e)
    if best is None:
        ctx.stats["box_junctions_unmatched"] += 1
        return
    _, n, ends = best
    jx, jy = ctx.nodepos[n]
    mouths = []
    strips = []
    maxw = max(q.width for q, _ in ends)
    main = max(ends, key=lambda qe: (qe[0].rank, qe[0].width))[0]
    for q, at_end in ends:
        dm = maxw / 2 + bx.get("extend", 1.5)
        pt, d = ctx.point_at_dist_from_end(q.pts, dm, from_end=at_end)
        if pt is None:
            continue
        lx, ly = -d[1], d[0]
        mouths += [(pt[0] + lx * q.width / 2, pt[1] + ly * q.width / 2), (pt[0] - lx * q.width / 2, pt[1] - ly * q.width / 2)]
    for q, _ in ends:
        strips.append(LineString(q.pts).buffer(q.width / 2, cap_style="flat"))
    if len(mouths) < 6:
        return
    carr = unary_union(strips).buffer(2.5).buffer(-2.5)
    poly = MultiPoint(mouths + [(jx, jy)]).convex_hull.intersection(carr)
    if poly.is_empty:
        return
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    _box_paint(ctx, poly, main, jx, jy, mat)


def _box_paint(ctx, poly, main, jx, jy, mat):
    from shapely.geometry import LineString
    inner = poly.buffer(-0.15)
    z_of = main.zf
    # border
    paint_line(ctx, list(poly.exterior.coords), 0.2, None, z_of, mat, step=0.5)
    # lattice
    (mx, my) = piece_dir(main, jx, jy)
    span = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) * 1.5
    for ang in (math.pi / 4, -math.pi / 4):
        c, s_ = math.cos(ang), math.sin(ang)
        ux, uy = mx * c - my * s_, mx * s_ + my * c            # line direction
        nx, ny = -uy, ux
        k = -span
        while k <= span:
            a = (jx + nx * k - ux * span, jy + ny * k - uy * span)
            b = (jx + nx * k + ux * span, jy + ny * k + uy * span)
            seg = LineString([a, b]).intersection(inner)
            for g in getattr(seg, "geoms", [seg]):
                if g.geom_type == "LineString" and g.length > 0.5:
                    paint_line(ctx, list(g.coords), 0.15, None, z_of, mat, step=0.5)
            k += 1.8
    ctx.stats["box_junctions"] += 1
    ctx.stats["box_junction_m2"] += poly.area
