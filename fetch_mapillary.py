"""Download Mapillary map features (detected traffic signs, road markings, signals) for the level area.

Needs a Mapillary client token in ./mapillary_token.txt (not committed). Output: cache3/mapillary/<tile>.json and
cache3/mapillary.json (relevant features only). Imagery/detections (c) Mapillary contributors, CC BY-SA.
"""
import json, os, sys, time, threading, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from fetch3 import osm_bbox, CACHE

TOK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapillary_token.txt")).read().strip()
OUT = os.path.join(CACHE, "mapillary")
os.makedirs(OUT, exist_ok=True)
FIELDS = "id,object_value,geometry,aligned_direction,first_seen_at,last_seen_at"
KEEP = ("regulatory--", "warning--", "information--", "complementary--", "marking--", "construction--flat--crosswalk",
        "object--traffic-light", "object--traffic-sign", "object--street-light")
lock = threading.Lock()


def get(bb):
    q = {"access_token": TOK, "fields": FIELDS, "bbox": ",".join(f"{v:.6f}" for v in bb), "limit": "2000"}
    u = "https://graph.mapillary.com/map_features?" + urllib.parse.urlencode(q)
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "beamng-level-generator"}), timeout=90) as r:
                return json.load(r).get("data", [])
        except Exception as ex:
            time.sleep(5 * (t + 1))
    raise RuntimeError(f"failed {bb}")


def tile(bb, name, depth=0):
    fn = os.path.join(OUT, name + ".json")
    if os.path.exists(fn):
        return json.load(open(fn))
    d = get(bb)
    if len(d) >= 1990 and depth < 4:               # truncated: split in four
        w, s, e, n = bb
        mx, my = (w + e) / 2, (s + n) / 2
        d = []
        for k, sub in enumerate(((w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n))):
            d += tile(sub, f"{name}_{k}", depth + 1)
    d = [f for f in d if f.get("object_value", "").startswith(KEEP)]
    json.dump(d, open(fn, "w"))
    return d


def main():
    S, W, N, E = osm_bbox()
    dx, dy = 0.006, 0.004
    jobs = []
    j = 0
    y = S
    while y < N:
        i = 0
        x = W
        while x < E:
            jobs.append(((x, y, min(x + dx, E), min(y + dy, N)), f"t{i:03d}_{j:03d}"))
            x += dx
            i += 1
        y += dy
        j += 1
    print(len(jobs), "tiles", flush=True)
    allf, done = {}, [0]

    def run(job):
        d = tile(*job)
        with lock:
            for f in d:
                allf[f["id"]] = f
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]}/{len(jobs)}  features {len(allf)}", flush=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(run, jobs))
    json.dump(list(allf.values()), open(os.path.join(CACHE, "mapillary.json"), "w"))
    print("done", len(allf), "features", flush=True)


if __name__ == "__main__":
    main()
