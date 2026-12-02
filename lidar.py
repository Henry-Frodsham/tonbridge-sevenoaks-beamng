"""Resample the EA LIDAR 1 m tiles (cache3/lidar) onto the level's 2 m terrain vertex grid.

Outputs (float32 / uint8, shape 8192x8192, row j = north-increasing, col i = east-increasing;
vertex (i, j) sits at E = E0 - 8192 + 2i, N = N0 - 8192 + 2j):
  cache3/grid_dtm.npy   bare-earth height (mean of the 2x2 1 m cells around the vertex, gaps filled)
  cache3/grid_lz.npy    last-return surface (mean)  -> buildings, bridges
  cache3/grid_fz.npy    first-return surface (max)  -> tree canopy
  cache3/grid_veg.npy   number (0..4) of the 4 cells where first and last return differ by > 0.5 m (vegetation)
"""
import os, glob, sys, time
import numpy as np
import tifffile
import logging
logging.getLogger("tifffile").setLevel(logging.ERROR)

HERE = os.path.dirname(os.path.abspath(__file__))
C3 = os.path.join(HERE, "cache3")
from region import E0, N0, HALF
SQ = 2.0
NV = int(2 * HALF / SQ)               # 8192 vertices per side
M1 = NV * 2                           # 1 m mosaic size
EB, NB = int(E0 - HALF - 1), int(N0 - HALF - 1)   # south-west corner of the 1 m mosaic


def mosaic(prod):
    M = np.full((M1, M1), np.nan, dtype=np.float32)
    files = glob.glob(os.path.join(C3, "lidar", prod, "*.tif"))
    for f in files:
        e, n = map(int, os.path.basename(f)[:-4].split("_"))
        with tifffile.TiffFile(f) as tf:
            a = tf.pages[0].asarray().astype(np.float32)
        a[a < -1e4] = np.nan
        a = a[::-1]                              # south-up
        h, w = a.shape
        a0, b0 = n - NB, e - EB
        ya0, xb0 = max(a0, 0), max(b0, 0)
        ya1, xb1 = min(a0 + h, M1), min(b0 + w, M1)
        if ya1 <= ya0 or xb1 <= xb0:
            continue
        M[ya0:ya1, xb0:xb1] = a[ya0 - a0:ya1 - a0, xb0 - b0:xb1 - b0]
    print(f"  {prod}: {len(files)} tiles, {np.isnan(M).mean()*100:.2f}% nodata", flush=True)
    return M


def blocks(M):
    return M.reshape(NV, 2, NV, 2)


def fill_gaps(G):
    """Fill NaNs by multi-scale averaging (coarse-to-fine pyramid)."""
    mask = np.isnan(G)
    if not mask.any():
        return G
    levels = [(np.where(mask, 0, G).astype(np.float64), (~mask).astype(np.float64))]
    while levels[-1][0].shape[0] > 4:
        v, w = levels[-1]
        s = v.shape[0] // 2
        levels.append((v.reshape(s, 2, s, 2).sum(axis=(1, 3)), w.reshape(s, 2, s, 2).sum(axis=(1, 3))))
    est = None
    for v, w in reversed(levels):
        cur = np.where(w > 0, v / np.maximum(w, 1e-9), np.nan)
        if est is not None:
            up = np.repeat(np.repeat(est, 2, axis=0), 2, axis=1)
            cur = np.where(np.isnan(cur), up, cur)
        est = cur
    out = G.copy()
    out[mask] = est[mask]
    # smooth the filled area a little so pyramid blocks don't show
    for _ in range(6):
        P = np.pad(out, 1, mode="edge")
        sm = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
        out[mask] = sm[mask]
    print(f"  filled {mask.mean()*100:.2f}% gaps", flush=True)
    return out.astype(np.float32)


def main():
    t0 = time.time()
    D = mosaic("dtm")
    np.save(os.path.join(C3, "grid_dtm.npy"), fill_gaps(np.nanmean(blocks(D), axis=(1, 3)).astype(np.float32)))
    F = mosaic("fz")
    L = mosaic("lz")
    veg = ((F - L) > 0.5).astype(np.uint8)
    np.save(os.path.join(C3, "grid_veg.npy"), blocks(veg).sum(axis=(1, 3)).astype(np.uint8))
    del veg
    Fm = np.nanmax(blocks(F), axis=(1, 3))
    del F
    Lm = np.nanmean(blocks(L), axis=(1, 3))
    del L
    dtm = np.load(os.path.join(C3, "grid_dtm.npy"))
    Fm = np.where(np.isnan(Fm), dtm, Fm).astype(np.float32)
    Lm = np.where(np.isnan(Lm), dtm, Lm).astype(np.float32)
    np.save(os.path.join(C3, "grid_fz.npy"), Fm)
    np.save(os.path.join(C3, "grid_lz.npy"), Lm)
    print(f"done in {time.time()-t0:.0f}s; dtm {np.nanmin(dtm):.1f}..{np.nanmax(dtm):.1f}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
