"""Download OSM data + elevation grid for Royal Tunbridge Wells into ./cache.

Re-run safe: skips files that already exist (delete cache/ to refresh).
"""
import json, math, os, sys, time, urllib.request, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

# Map centre (Royal Tunbridge Wells town centre) and the half-extent of data we pull.
LAT0, LON0 = 51.1324, 0.2637
HALF = 3800.0          # metres; terrain is 8192 m wide so this leaves a margin
R = 6378137.0
M_PER_DEG_LAT = math.pi * R / 180.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))

S = LAT0 - HALF / M_PER_DEG_LAT
N = LAT0 + HALF / M_PER_DEG_LAT
W = LON0 - HALF / M_PER_DEG_LON
E = LON0 + HALF / M_PER_DEG_LON
BBOX = f"{S:.6f},{W:.6f},{N:.6f},{E:.6f}"

UA = {"User-Agent": "beamng-osm-level-generator/1.0"}
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]

QUERIES = {
    "highways": f'[out:json][timeout:300];way["highway"]({BBOX});out body geom;',
    "points": f'[out:json][timeout:300];(node["natural"="tree"]({BBOX});node["highway"~"crossing|traffic_signals|street_lamp|mini_roundabout|give_way|stop|bus_stop"]({BBOX});node["railway"="level_crossing"]({BBOX});node["amenity"~"post_box|telephone|bench"]({BBOX}););out body;',
    "water": f'[out:json][timeout:300];(way["natural"="water"]({BBOX});relation["natural"="water"]({BBOX});way["landuse"~"reservoir|basin"]({BBOX});way["waterway"~"river|stream"]({BBOX}););out body geom;',
    "landuse": f'[out:json][timeout:300];(way["landuse"]({BBOX});way["natural"~"wood|water|scrub|heath|grassland"]({BBOX});way["leisure"~"park|pitch|golf_course|common|recreation_ground"]({BBOX});way["amenity"="parking"]({BBOX});relation["landuse"]({BBOX});relation["natural"~"wood|water"]({BBOX});relation["leisure"~"park|golf_course|common"]({BBOX}););out geom tags;',
    "railways": f'[out:json][timeout:300];way["railway"~"rail|preserved|light_rail"]({BBOX});out geom tags;',
}


def http_get(url, data=None, tries=4):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=400) as r:
                return r.read()
        except Exception as e:
            print(f"  request failed ({e}); retry {t+1}/{tries}")
            time.sleep(10 * (t + 1))
    raise RuntimeError("giving up on " + url[:100])


def fetch_osm():
    for name, q in QUERIES.items():
        out = os.path.join(CACHE, name + ".json")
        if os.path.exists(out):
            print("cached:", name)
            continue
        print("fetching OSM:", name, flush=True)
        body = urllib.parse.urlencode({"data": q}).encode()
        last = None
        for ep in OVERPASS:
            try:
                raw = http_get(ep, body, tries=2)
                json.loads(raw)
                break
            except Exception as e:
                last = e
                raw = None
        if raw is None:
            raise RuntimeError(f"overpass failed for {name}: {last}")
        with open(out, "wb") as f:
            f.write(raw)
        print(f"  {len(raw)/1e6:.1f} MB")
        time.sleep(5)


def fetch_tiled(name, filt, parts=2):
    out = os.path.join(CACHE, name + ".json")
    if os.path.exists(out):
        print("cached:", name)
        return
    seen, elems = set(), []
    for j in range(parts):
        for i in range(parts):
            tf = os.path.join(CACHE, f"{name}_{i}_{j}.json")
            if not os.path.exists(tf):
                s_ = S + (N - S) * j / parts; n_ = S + (N - S) * (j + 1) / parts
                w_ = W + (E - W) * i / parts; e_ = W + (E - W) * (i + 1) / parts
                bb = f"{s_:.6f},{w_:.6f},{n_:.6f},{e_:.6f}"
                q = "[out:json][timeout:180];(" + "".join(f"way{f}({bb});" for f in filt) + ");out body geom;"
                print(f"fetching {name} tile {i},{j}", flush=True)
                body = urllib.parse.urlencode({"data": q}).encode()
                raw = None
                for ep in OVERPASS * 3:
                    try:
                        raw = http_get(ep, body, tries=1)
                        json.loads(raw)
                        break
                    except Exception as e:
                        print("  failed:", e, flush=True)
                        raw = None
                        time.sleep(20)
                if raw is None:
                    raise RuntimeError(name + " tile failed")
                open(tf, "wb").write(raw)
                time.sleep(3)
            for el in json.load(open(tf, encoding="utf-8"))["elements"]:
                k = (el["type"], el["id"])
                if k not in seen:
                    seen.add(k)
                    elems.append(el)
    json.dump({"elements": elems}, open(out, "w", encoding="utf-8"))
    print(f"  {len(elems)} {name}")


def fetch_buildings(parts=4):
    out = os.path.join(CACHE, "buildings.json")
    if os.path.exists(out):
        print("cached: buildings")
        return
    seen, elems = set(), []
    for j in range(parts):
        for i in range(parts):
            tf = os.path.join(CACHE, f"buildings_{i}_{j}.json")
            if not os.path.exists(tf):
                s_ = S + (N - S) * j / parts; n_ = S + (N - S) * (j + 1) / parts
                w_ = W + (E - W) * i / parts; e_ = W + (E - W) * (i + 1) / parts
                bb = f"{s_:.6f},{w_:.6f},{n_:.6f},{e_:.6f}"
                q = f'[out:json][timeout:180];(way["building"]({bb});relation["building"]["type"="multipolygon"]({bb}););out geom tags;'
                print(f"fetching buildings tile {i},{j}", flush=True)
                body = urllib.parse.urlencode({"data": q}).encode()
                raw = None
                for ep in OVERPASS * 2:
                    try:
                        raw = http_get(ep, body, tries=2)
                        json.loads(raw)
                        break
                    except Exception as e:
                        print("  failed:", e, flush=True)
                        raw = None
                if raw is None:
                    raise RuntimeError("buildings tile failed")
                open(tf, "wb").write(raw)
                time.sleep(3)
            for el in json.load(open(tf, encoding="utf-8"))["elements"]:
                k = (el["type"], el["id"])
                if k not in seen:
                    seen.add(k)
                    elems.append(el)
    json.dump({"elements": elems}, open(out, "w", encoding="utf-8"))
    print(f"  {len(elems)} buildings")


def fetch_elevation(step=100.0, extent=4200.0):
    out = os.path.join(CACHE, "elevation.json" if step == 100.0 else f"elevation_{int(step)}.json")
    if os.path.exists(out):
        print("cached: elevation", step)
        return
    n = int(round(2 * extent / step)) + 1
    pts = []
    for j in range(n):          # j = row, y (north) increasing
        for i in range(n):
            x = -extent + i * step
            y = -extent + j * step
            pts.append((LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON))
    part = out + ".partial"
    elev = json.load(open(part)) if os.path.exists(part) else []
    print(f"fetching elevation grid {n}x{n} ({len(pts)} pts), resuming at {len(elev)}", flush=True)
    k = len(elev)
    while k < len(pts):
        chunk = pts[k:k + 100]
        q = urllib.parse.urlencode({"locations": "|".join(f"{p[0]:.6f},{p[1]:.6f}" for p in chunk)})
        try:
            # OpenTopoData public API, EU-DEM 25 m (falls back to SRTM 30 m where EU-DEM has gaps)
            req = urllib.request.Request("https://api.opentopodata.org/v1/eudem25m,srtm30m?" + q, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                vals = [res["elevation"] for res in json.loads(r.read())["results"]]
            if any(v is None for v in vals):
                raise ValueError("null elevation in response")
        except Exception as e:
            print(f"  {e}; waiting 65s", flush=True)
            time.sleep(65)
            continue
        elev.extend(vals)
        k += len(chunk)
        json.dump(elev, open(part, "w"))
        print(f"  {k}/{len(pts)}", flush=True)
        time.sleep(1.2)
    with open(out, "w") as f:
        json.dump({"n": n, "step": step, "extent": extent, "elevation": elev}, f)


if __name__ == "__main__":
    print("bbox:", BBOX)
    fetch_osm()
    fetch_buildings()
    fetch_tiled("barriers", ['["barrier"~"hedge|wall|retaining_wall|fence|city_wall"]', '["natural"="tree_row"]'], 2)
    fetch_elevation()
    print("done")
