"""Re-fetch the Mapillary features we actually use (signs + carriageway markings) with the camera poses of every
image they were detected in, for denoising (see uk_road.refine_mapillary). Output: cache3/mapillary_detail.json"""
import json, os, time, threading, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from fetch3 import osm_bbox, CACHE
TOK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapillary_token.txt")).read().strip()
OUT = os.path.join(CACHE, "mapillary_detail")
os.makedirs(OUT, exist_ok=True)
FIELDS = "id,object_value,geometry,aligned_direction,first_seen_at,last_seen_at,images{computed_geometry,computed_compass_angle,captured_at}"
base = json.load(open(os.path.join(CACHE, "mapillary.json")))
import sys
OBJECTS = "--objects" in sys.argv
if OBJECTS:                                   # street furniture for streetscape fidelity
    VALUES = ["object--street-light", "object--bench", "object--trash-can", "object--bike-rack", "object--manhole",
              "object--catch-basin", "object--junction-box", "object--mailbox", "object--phone-booth",
              "object--support--utility-pole", "object--parking-meter", "object--cctv-camera", "object--water-valve",
              "object--bollard", "object--traffic-cone", "object--fire-hydrant", "object--banner"]
    OUT = os.path.join(CACHE, "mapillary_objects")
    os.makedirs(OUT, exist_ok=True)
else:
    VALUES = sorted({f["object_value"] for f in base if f["object_value"].startswith(
        ("regulatory--", "warning--", "information--parking", "information--dead-end", "complementary--", "marking--discrete--",
         "construction--flat--crosswalk"))})
GROUPS = [VALUES[i:i + 20] for i in range(0, len(VALUES), 20)]


def get(bb, vals):
    q = {"access_token": TOK, "fields": FIELDS, "bbox": ",".join(f"{v:.6f}" for v in bb), "limit": "2000",
         "object_values": ",".join(vals)}
    u = "https://graph.mapillary.com/map_features?" + urllib.parse.urlencode(q)
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "beamng-level-generator"}), timeout=120) as r:
                return json.load(r).get("data", [])
        except Exception:
            time.sleep(5 * (t + 1))
    raise RuntimeError(f"failed {bb}")


def tile(bb, gi, name, depth=0):
    fn = os.path.join(OUT, f"{name}_g{gi}.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    d = get(bb, GROUPS[gi])
    if len(d) >= 1990 and depth < 5:
        w, s, e, n = bb
        mx, my = (w + e) / 2, (s + n) / 2
        d = []
        for k, sub in enumerate(((w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n))):
            d += tile(sub, gi, f"{name}_{k}", depth + 1)
    json.dump(d, open(fn, "w"))
    return d


def main():
    S, W, N, E = osm_bbox()
    jobs = []
    dx, dy = 0.02, 0.014
    j, y = 0, S
    while y < N:
        i, x = 0, W
        while x < E:
            for gi in range(len(GROUPS)):
                jobs.append(((x, y, min(x + dx, E), min(y + dy, N)), gi, f"t{i:02d}_{j:02d}"))
            x += dx
            i += 1
        y += dy
        j += 1
    print(len(VALUES), "classes,", len(jobs), "requests", flush=True)
    allf, lock, done = {}, threading.Lock(), [0]

    def run(job):
        d = tile(*job)
        with lock:
            for f in d:
                allf[f["id"]] = f
            done[0] += 1
            if done[0] % 50 == 0:
                print(f"  {done[0]}/{len(jobs)}  {len(allf)}", flush=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(run, jobs))
    json.dump(list(allf.values()), open(os.path.join(CACHE, "mapillary_objects.json" if OBJECTS else "mapillary_detail.json"), "w"))
    print("done", len(allf), flush=True)


if __name__ == "__main__":
    main()
