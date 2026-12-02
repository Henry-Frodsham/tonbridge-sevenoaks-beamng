"""Download aerial imagery (Esri World Imagery, analysis only - never redistributed or traced into the map)
as 500 m tiles at 0.3 m/px in British National Grid, for sat_qa.py.  -> cache3/sat/s_<ix>_<iy>.jpg
Tile (ix, iy) covers level x in [ix*500, ix*500+500), y likewise (level = BNG - (region.E0, region.N0))."""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from region import E0, N0
T, PX = 500, 1667
URL = ("https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
       "?bbox={},{},{},{}&bboxSR=27700&imageSR=27700&size={},{}&format=jpg&f=image")
OUT = 'cache3/sat'

def get(ix, iy):
    fn = f'{OUT}/s_{ix}_{iy}.jpg'
    if os.path.exists(fn) and os.path.getsize(fn) > 5000: return 0
    x0, y0 = E0 + ix * T, N0 + iy * T
    for a in range(5):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(URL.format(x0, y0, x0 + T, y0 + T, PX, PX),
                                         headers={'User-Agent': 'map-qa/1.0'}), timeout=120).read()
            if raw[:2] == b'\xff\xd8':
                open(fn + '.tmp', 'wb').write(raw); os.replace(fn + '.tmp', fn); return 1
        except Exception as e:
            pass
        time.sleep(3 * (a + 1))
    print('FAIL', ix, iy, flush=True); return 0

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    r = int(sys.argv[1]) if len(sys.argv) > 1 else 16          # tiles each side of origin (16 -> +-8 km)
    jobs = [(ix, iy) for iy in range(-r, r) for ix in range(-r, r)]
    done = 0
    with ThreadPoolExecutor(int(os.environ.get("SAT_THREADS", "10"))) as ex:
        for k, v in enumerate(ex.map(lambda j: get(*j), jobs)):
            done += v
            if k % 50 == 0: print(k, '/', len(jobs), flush=True)
    print('done', done)
