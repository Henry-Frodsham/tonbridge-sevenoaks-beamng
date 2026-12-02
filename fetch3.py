"""v3 data fetch: Tonbridge + Sevenoaks on the British National Grid.

  python fetch3.py lidar   -> Environment Agency LIDAR composite 1 m tiles (DTM, first- and last-return DSM)
  python fetch3.py osm     -> OpenStreetMap layers, tiled, for the whole level
  python fetch3.py         -> both

Everything lands in ./cache3 and is skipped when already present.
LIDAR (c) Environment Agency, Open Government Licence. Map data (c) OpenStreetMap contributors, ODbL.
"""
import json, os, sys, time, urllib.request, urllib.parse
import pyproj
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache3")
LID = os.path.join(CACHE, "lidar")
os.makedirs(LID, exist_ok=True)

# Level origin on the British National Grid (EPSG:27700) and half-size of the terrain
from region import E0, N0, HALF
UA = {"User-Agent": "beamng-osm-level-generator/1.0"}

LIDAR = {
    "dtm": ("lidar-composite-digital-terrain-model-dtm-1m",
            "13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m"),
    "fz": ("lidar-composite-digital-surface-model-first-return-dsm-1m",
           "df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb__Lidar_Composite_Elevation_FZ_DSM_1m"),
    "lz": ("lidar-composite-digital-surface-model-last-return-dsm-1m",
           "9ba4d5ac-d596-445a-9056-dae3ddec0178__Lidar_Composite_Elevation_LZ_DSM_1m"),
}
LT = 2000  # LIDAR tile size (m)
LE0, LE1 = int((E0 - HALF) // LT * LT), int(-(-(E0 + HALF) // LT) * LT)
LN0, LN1 = int((N0 - HALF) // LT * LT), int(-(-(N0 + HALF) // LT) * LT)


def http(url, data=None, timeout=400):
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_lidar():
    jobs = [(p, e, n) for p in LIDAR for n in range(LN0, LN1, LT) for e in range(LE0, LE1, LT)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(LID, j[0], f"{j[1]}_{j[2]}.tif"))]
    print(f"LIDAR: {len(jobs)} tiles, {len(todo)} to fetch", flush=True)
    for k, (p, e, n) in enumerate(todo):
        ds, cov = LIDAR[p]
        out = os.path.join(LID, p, f"{e}_{n}.tif")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        url = (f"https://environment.data.gov.uk/spatialdata/{ds}/wcs?service=WCS&version=2.0.1&request=GetCoverage"
               f"&coverageId={cov}&format=image/tiff&subset=E({e},{e+LT})&subset=N({n},{n+LT})")
        for t in range(6):
            try:
                raw = http(url, timeout=300)
                if raw[:2] not in (b"II", b"MM"):
                    raise ValueError("not a tiff: " + raw[:200].decode("latin1"))
                open(out + ".part", "wb").write(raw)
                os.replace(out + ".part", out)
                break
            except Exception as ex:
                print(f"  {p} {e},{n}: {ex}; retry", flush=True)
                time.sleep(10 * (t + 1))
        else:
            print(f"  giving up on {p} {e},{n}", flush=True)
        if k % 10 == 0:
            print(f"  {k+1}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- OSM
def osm_bbox():
    t = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    pts = [t.transform(E0 + sx * (HALF + 150), N0 + sy * (HALF + 150)) for sx in (-1, 1) for sy in (-1, 1)]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return min(lats), min(lons), max(lats), max(lons)


OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
# name: (overpass statements using {bb}, output, tiles per side)
LAYERS = {
    "highways": ('way["highway"]({bb});', "out body geom;", 3),
    "buildings": ('way["building"]({bb});relation["building"]["type"="multipolygon"]({bb});', "out geom tags;", 6),
    "building_parts": ('way["building:part"]({bb});', "out geom tags;", 3),
    "landuse": ('way["landuse"]({bb});way["natural"~"wood|water|scrub|heath|grassland|wetland"]({bb});'
                'way["leisure"~"park|pitch|golf_course|common|recreation_ground|garden|playground|sports_centre"]({bb});'
                'way["amenity"~"parking|school|hospital|grave_yard"]({bb});relation["landuse"]({bb});'
                'relation["natural"~"wood|water|scrub"]({bb});relation["leisure"~"park|golf_course|common"]({bb});'
                'relation["amenity"="parking"]({bb});', "out geom tags;", 3),
    "water": ('way["natural"="water"]({bb});relation["natural"="water"]({bb});way["landuse"~"reservoir|basin"]({bb});'
              'way["waterway"~"river|stream|canal|weir|dam|lock_gate"]({bb});', "out body geom;", 2),
    "railways": ('way["railway"~"rail|preserved|light_rail|platform"]({bb});way["public_transport"="platform"]["railway"]({bb});',
                 "out body geom;", 2),
    "points": ('node["natural"="tree"]({bb});node["highway"~"crossing|traffic_signals|street_lamp|mini_roundabout|give_way|stop|bus_stop"]({bb});'
               'node["railway"~"level_crossing|crossing|signal"]({bb});node["amenity"~"post_box|telephone|bench|fuel"]({bb});'
               'node["barrier"~"gate|bollard|lift_gate"]({bb});', "out body;", 2),
    "barriers": ('way["barrier"~"hedge|wall|retaining_wall|fence|city_wall|guard_rail|kerb"]({bb});way["natural"~"tree_row|cliff"]({bb});'
                 'way["man_made"~"embankment|bridge"]({bb});', "out body geom;", 3),
}


def fetch_osm():
    global OVERPASS
    S, W, N, E = osm_bbox()
    order = list(LAYERS.items())
    if os.environ.get("REVERSE"):
        order = order[::-1]
        OVERPASS = OVERPASS[::-1]
    print(f"OSM bbox {S:.5f},{W:.5f},{N:.5f},{E:.5f}", flush=True)
    for name, (stmts, out, parts) in order:
        dst = os.path.join(CACHE, name + ".json")
        if os.path.exists(dst):
            print("cached:", name)
            continue
        seen, elems = set(), []
        for j in range(parts):
            for i in range(parts):
                tf = os.path.join(CACHE, "tiles", f"{name}_{i}_{j}.json")
                os.makedirs(os.path.dirname(tf), exist_ok=True)
                if not os.path.exists(tf):
                    s_, n_ = S + (N - S) * j / parts, S + (N - S) * (j + 1) / parts
                    w_, e_ = W + (E - W) * i / parts, W + (E - W) * (i + 1) / parts
                    bb = f"{s_:.6f},{w_:.6f},{n_:.6f},{e_:.6f}"
                    q = "[out:json][timeout:300];(" + stmts.replace("{bb}", bb) + ");" + out
                    print(f"fetching {name} tile {i},{j}", flush=True)
                    raw = None
                    for ep in OVERPASS * 3:
                        try:
                            raw = http(ep, urllib.parse.urlencode({"data": q}).encode())
                            json.loads(raw)
                            break
                        except Exception as ex:
                            print("  failed:", str(ex)[:120], flush=True)
                            raw = None
                            time.sleep(30)
                    if raw is None:
                        raise RuntimeError(name + " tile failed")
                    open(tf, "wb").write(raw)
                    time.sleep(4)
                for el in json.load(open(tf, encoding="utf-8"))["elements"]:
                    k = (el["type"], el["id"])
                    if k not in seen:
                        seen.add(k)
                        elems.append(el)
        json.dump({"elements": elems}, open(dst, "w", encoding="utf-8"))
        print(f"  {name}: {len(elems)} elements", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("lidar", "all"):
        fetch_lidar()
    if what in ("osm", "all"):
        fetch_osm()
    print("done", what)
