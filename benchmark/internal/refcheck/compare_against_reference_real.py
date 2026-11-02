#!/usr/bin/env python3
"""Bit-compare the ported estimator against the research source on REAL data.

The inputs are the ones the research driver itself built from a real COLMAP
database (exported to .npz because the two modules load in an interpreter whose
pycolmap is too old to read the newer database schema). Both modules run
single-threaded, so any difference is in the 46 lines that differ between the
two sources, not thread-order noise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/storage/local/sida/ga_refsrc/build")
sys.path.insert(0, "/home/wiss/sida/projects/gravity_colmap/clean_git_repo/"
                   "gravity_averaging/build")
import refsampson as REF
import pygravity_averaging as NEW

d = np.load(sys.argv[1], allow_pickle=True)
node_i = [int(x) for x in d["node_i"]]
node_j = [int(x) for x in d["node_j"]]
off = np.asarray(d["offsets"], np.int64)
f1, f2 = np.asarray(d["pix1_flat"], float), np.asarray(d["pix2_flat"], float)
pix1 = [np.ascontiguousarray(f1[off[k]:off[k + 1]]) for k in range(len(off) - 1)]
pix2 = [np.ascontiguousarray(f2[off[k]:off[k + 1]]) for k in range(len(off) - 1)]
calib0, cs = np.asarray(d["calib0"], float), np.asarray(d["cs"], float)
g_prior, sigmas = np.asarray(d["g_prior"], float), np.asarray(d["sigmas"], float)
print(f"real inputs: {len(calib0)} images, {len(node_i)} pairs, "
      f"{sum(len(p) for p in pix1)} correspondences, K={calib0.shape[1]}")

def run(mod, pin):
    o = mod.GravitySampsonOptions()
    o.pipeline = 1
    o.shared_calib = True
    o.random_seed = 0
    o.use_hartley_init = False
    if pin:
        o.num_threads = 1
    return mod.run_gravity_calib_sampson(node_i, node_j, pix1, pix2, calib0, cs,
                                         g_prior, o, sigmas)

a = run(REF, pin=False)   # the research source, threads pinned at compile time
b = run(NEW, pin=True)

worst = 0.0
for n, x, y in zip(["gravity", "calib", "inlier_frac", "pair_nodes",
                    "pair_yaw", "pair_t"], a, b):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        print(f"  {n:<12} SHAPE DIFFERS {x.shape} vs {y.shape}")
        worst = np.inf
        continue
    dd = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) if x.size else 0.0
    worst = max(worst, dd)
    print(f"  {n:<12} max |diff| {dd:.3e}   {'IDENTICAL' if dd == 0 else ''}")
print()
print("VERDICT:", "BIT-IDENTICAL on real data" if worst == 0.0
      else f"differs by {worst:.3e}")

# Emit the comparison as data so the equivalence table is generated from a
# measurement rather than transcribed. LABEL names the input set.
out_json = os.environ.get("REFCHECK_JSON")
if out_json:
    import json
    json.dump({"label": os.environ.get("LABEL", os.path.basename(sys.argv[1])),
               "images": int(len(calib0)),
               "pairs": int(len(node_i)),
               "correspondences": int(sum(len(p) for p in pix1)),
               "max_abs_diff": (None if worst == float("inf") else float(worst)),
               "fields": ["gravity", "calib", "inlier_frac", "pair_nodes",
                          "pair_yaw", "pair_t"]},
              open(out_json, "w"), indent=2)
    print(f"wrote {out_json}")
