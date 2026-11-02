#!/usr/bin/env python3
"""Bit-compare the ported estimator against the unmodified research source.

Both modules are built from the same files with the same flags; the port
differs by 46 lines (includes, the namespace wrapper, the thread option). Both
run single-threaded, so any difference in the output is a difference in those
46 lines rather than thread-order noise.
"""
import sys
import numpy as np

sys.path.insert(0, "/storage/local/sida/ga_refsrc/build")
sys.path.insert(0, "/home/wiss/sida/projects/gravity_colmap/clean_git_repo/"
                   "gravity_averaging/build")
import refsampson as REF
import pygravity_averaging as NEW

rng = np.random.default_rng(7)
num_images, num_points = 8, 300
scale, focal = 960.0, 600.0
half_w, half_h = 480.0, 360.0

R_wc, t_wc, gravity = [], [], []
for i in range(num_images):
    a = 2 * np.pi * i / num_images
    c = np.array([4 * np.cos(a), 0.6 * rng.normal(), 4 * np.sin(a)])
    fwd = -c / np.linalg.norm(c)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    R_wc.append(R); t_wc.append(-R @ c)
    gravity.append(R @ np.array([0.0, -1.0, 0.0]))
pts = rng.uniform(-2, 2, size=(num_points, 3))

node_i, node_j, pix1, pix2 = [], [], [], []
for i in range(num_images):
    for j in range(i + 1, num_images):
        p1, p2 = [], []
        for X in pts:
            A = R_wc[i] @ X + t_wc[i]; B = R_wc[j] @ X + t_wc[j]
            if A[2] < 0.2 or B[2] < 0.2:
                continue
            a = np.array([focal * A[0] / A[2], focal * A[1] / A[2]])
            b = np.array([focal * B[0] / B[2], focal * B[1] / B[2]])
            if abs(a[0]) > half_w or abs(a[1]) > half_h:
                continue
            if abs(b[0]) > half_w or abs(b[1]) > half_h:
                continue
            a = a + 0.3 * rng.normal(size=2) + [half_w, half_h]
            b = b + 0.3 * rng.normal(size=2) + [half_w, half_h]
            p1.append(a); p2.append(b)
        if len(p1) < 60:
            continue
        node_i.append(i); node_j.append(j)
        pix1.append(np.ascontiguousarray(p1)); pix2.append(np.ascontiguousarray(p2))

K = 5
calib0 = np.zeros((num_images, K))
calib0[:, 0] = focal / scale
calib0[:, 1] = half_w
calib0[:, 2] = half_h
center_scale = np.tile([half_w, half_h, scale], (num_images, 1)).astype(float)
g_prior = np.array([g / np.linalg.norm(g) for g in gravity])
sigmas = np.full(num_images, np.deg2rad(2.0))
print(f"synthetic scene: {num_images} images, {len(node_i)} pairs")

def run(mod, label, pin):
    o = mod.GravitySampsonOptions()
    o.pipeline = 1
    o.shared_calib = True
    o.random_seed = 0
    o.use_hartley_init = False
    if pin:
        o.num_threads = 1
    return mod.run_gravity_calib_sampson(
        node_i, node_j, pix1, pix2, calib0, center_scale, g_prior, o, sigmas)

a = run(REF, "reference source", pin=False)   # threads hardcoded to 1
b = run(NEW, "ported", pin=True)

names = ["gravity", "calib", "inlier_frac", "pair_nodes", "pair_yaw", "pair_t"]
worst = 0.0
for n, x, y in zip(names, a, b):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape:
        print(f"  {n:<12} SHAPE DIFFERS {x.shape} vs {y.shape}"); worst = np.inf; continue
    d = float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) if x.size else 0.0
    worst = max(worst, d)
    print(f"  {n:<12} max |diff| {d:.3e}   {'IDENTICAL' if d == 0 else ''}")
print()
print("VERDICT:", "BIT-IDENTICAL" if worst == 0.0 else f"differs by {worst:.3e}")
