#!/usr/bin/env python3
"""Pose and calibration error of a driver .npz against COLMAP GT, per run.

POSE. The npz stores per-pair (yaw, t) in the gravity-aligned frame, so
  R_ij = U(g_j)^T Ry(yaw) U(g_i),   t_ij = U(g_j)^T t
with U the rotation taking gravity to +Y. Those are compared against the GT
relative pose: rotation angle, and the angle between translation DIRECTIONS
(the scale is not observable).

Both are gauge-free: a global rotation S acting as g_i -> R_wc[i] S R_wc[i]^T
cancels in R_ij, so pose error measures the part of the solution the gauge
cannot touch.

CALIBRATION. Pixels, not percent. Each pixel goes through the pipeline's model
  ray = ((px-cx)/s, (py-cy)/s, f/s + sum_m c_m r^(2m))
and back through the GT camera; the residual is the self-reprojection error.
Removing the single best global scale leaves the distortion-only part.
"""
import sys
import numpy as np

def read_gt(sparse):
    R, T = {}, {}
    L = [l for l in open(f"{sparse}/images.txt") if not l.startswith('#')]
    for i in range(0, len(L), 2):
        p = L[i].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz = [float(v) for v in p[1:5]]
        n = np.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz = qw/n,qx/n,qy/n,qz/n
        R[p[9]] = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
            [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
            [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
        T[p[9]] = np.array([float(v) for v in p[5:8]])
    cam = None
    for raw in open(f"{sparse}/cameras.txt"):
        if raw.startswith('#'):
            continue
        q = raw.split()
        if len(q) >= 5:
            cam = (q[1], int(q[2]), int(q[3]), [float(v) for v in q[4:]])
            break
    return R, T, cam

def align_to_y(g):
    g = g/np.linalg.norm(g); ey = np.array([0.,1.,0.])
    v = np.cross(g, ey); c = g@ey
    vx = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3) + vx + vx@vx/(1.0+c)

def pose_errors(npz, Rgt, Tgt):
    d = np.load(npz, allow_pickle=True)
    names = [str(x) for x in d['names']]
    g = np.asarray(d['gravity'], float)
    pn = np.asarray(d['pair_nodes'], int)
    yaw = np.asarray(d['pair_yaw'], float)
    tv = np.asarray(d['pair_t'], float)
    U = [align_to_y(g[i]) for i in range(len(names))]
    er, et = [], []
    for p in range(len(yaw)):
        i, j = pn[p]
        ni, nj = names[i], names[j]
        if ni not in Rgt or nj not in Rgt:
            continue
        c, s = np.cos(yaw[p]), np.sin(yaw[p])
        Ry = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        R = U[j].T @ Ry @ U[i]
        t = U[j].T @ tv[p]
        Rg = Rgt[nj] @ Rgt[ni].T
        tg = Tgt[nj] - Rg @ Tgt[ni]
        er.append(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
        n1, n2 = np.linalg.norm(t), np.linalg.norm(tg)
        if n1 > 1e-12 and n2 > 1e-12:
            et.append(np.degrees(np.arccos(np.clip(abs(t@tg/(n1*n2)), -1, 1))))
    return np.array(er), np.array(et)

def calib_errors(npz, cam):
    model, W, H, params = cam
    if model != 'OPENCV_FISHEYE':
        return None
    fx, fy, cxg, cyg = params[:4]; ks = params[4:8]
    fgt = 0.5*(fx+fy)
    def gt_r(th):
        t2 = th*th; poly = 1.0
        for i, k in enumerate(ks):
            poly = poly + k*t2**(i+1)
        return fgt*th*poly
    d = np.load(npz, allow_pickle=True)
    cal = np.asarray(d['calib'], float); cs = np.asarray(d['center_scale'], float)
    s = cs[0, 2]; f = cal[0, 0]; cx, cy = cal[0, 1], cal[0, 2]; coef = cal[0, 3:]
    rmax = float(np.hypot(max(cxg, W-cxg), max(cyg, H-cyg)))
    r = np.linspace(1.0, rmax, 400)
    x = r/s; r2 = x*x
    z = np.full_like(x, f)
    for m, c in enumerate(coef, start=1):
        z = z + c*r2**m
    th = np.arctan2(x, z)
    rb = gt_r(th)
    full = np.abs(rb-r)
    al = float(np.sum(rb*r)/max(1e-12, np.sum(rb*rb)))
    shape = np.abs(al*rb-r)
    return np.median(full), np.median(shape), f*s, al

sparse, runs = sys.argv[1], sys.argv[2:]
Rgt, Tgt, cam = read_gt(sparse)
print(f"GT camera: {cam[0]} {cam[1]}x{cam[2]} focal {0.5*(cam[3][0]+cam[3][1]):.2f} px")
print(f"{'run':<28}{'pose R med':>11}{'pose t med':>11}{'pairs':>7}"
      f"{'focal px':>10}{'self-rep':>10}{'dist-only':>11}")
for npz in runs:
    er, et = pose_errors(npz, Rgt, Tgt)
    ce = calib_errors(npz, cam)
    name = npz.split('/')[-1].replace('.npz', '')
    if ce is None:
        print(f"{name:<28}{np.median(er):11.4f}{np.median(et):11.4f}{len(er):7d}"
              f"{'--':>10}{'--':>10}{'--':>11}")
    else:
        full, shape, fpx, al = ce
        print(f"{name:<28}{np.median(er):11.4f}{np.median(et):11.4f}{len(er):7d}"
              f"{fpx:10.2f}{full:10.2f}{shape:11.2f}")
