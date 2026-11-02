"""Run GeoCalib on a folder of images; save per-image gravity (camera frame,
UP vec3d), roll/pitch, focal, scalar gravity uncertainty, AND the 2x2 gravity
tangent covariance `cov` (N x 3: [c11, c22, c12]) obtained by pushing GeoCalib's
roll/pitch covariance through the exact gravity(rp) map onto the DOWN-hemisphere
tangent plane (basis = tools/lib_s2.tangent_basis == C++ TangentBasisD). This is
the anisotropic prior for run_bayesian_gravity_sampson (docs/bayesian_gravity.md).

Produces the `geocalib.npz` that a scene directory needs. Needs torch and the
`geocalib` package, which the rest of this repository does not -- run it in an
environment that has them:

  python benchmark/run_geocalib.py <image_dir> <out.npz>

Keys written: names, gravity (camera-frame UP), rp, focal, gunc, cov, cx, cy,
dist, model_type. benchmark/export_geocalib.py turns these into the two prior
text files the refiner reads. `cov` is only needed by the Bayesian variant.
"""
import os
import numpy as np
import torch
from geocalib import GeoCalib
from geocalib.gravity import Gravity

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".PNG")


def tangent_basis(g):
    """Deterministic B=[b1 b2] (3x2) at unit g; matches lib_s2 / C++ TangentBasisD."""
    g = g / np.linalg.norm(g)
    e = np.zeros(3); e[int(np.argmin(np.abs(g)))] = 1.0
    b1 = np.cross(g, e); b1 /= np.linalg.norm(b1)
    b2 = np.cross(g, b1)
    return np.column_stack([b1, b2])


def gravity_vec3d_up(roll, pitch, dev):
    """GeoCalib gravity(rp) vec3d (UP in cam frame)."""
    r = torch.tensor([roll], dtype=torch.float32, device=dev)
    p = torch.tensor([pitch], dtype=torch.float32, device=dev)
    return Gravity.from_rp(r, p).vec3d[0].detach().cpu().numpy()


def rp_cov_to_tangent(roll, pitch, cov_rp, dev, h=1e-3):
    """Push 2x2 roll/pitch cov to the down-hemisphere gravity tangent (2x2)."""
    up = gravity_vec3d_up(roll, pitch, dev)
    g_down = -up
    if g_down[1] < 0:
        g_down = -g_down
    B = tangent_basis(g_down)
    J3 = np.zeros((3, 2))
    for k, (dr, dp) in enumerate([(h, 0.0), (0.0, h)]):
        gp = gravity_vec3d_up(roll + dr, pitch + dp, dev)
        gm = gravity_vec3d_up(roll - dr, pitch - dp, dev)
        J3[:, k] = (gp - gm) / (2 * h)       # sign irrelevant for covariance
    J2 = B.T @ J3                             # (2,2)
    C = J2 @ np.asarray(cov_rp) @ J2.T        # (2,2) tangent cov
    return C


def camera_dist(cam):
    """Extract GeoCalib camera principal point + distortion coeff(s), robustly."""
    c = cam.c[0].detach().cpu().numpy()             # (cx, cy) pixels
    dist = np.array([])
    for attr in ("k1", "dist", "k"):
        if hasattr(cam, attr):
            try:
                dist = np.atleast_1d(getattr(cam, attr).detach().cpu().numpy().ravel())
                break
            except Exception:
                pass
    return float(c[0]), float(c[1]), dist.astype(float)


def main(img_dir, out_path, weights="distorted", camera_model="simple_divisional"):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeoCalib(weights=weights).to(dev)
    names, gravs, rps, focals, guncs, covs = [], [], [], [], [], []
    cxs, cys, dists = [], [], []
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(IMG_EXT))
    for k, f in enumerate(files):
        img = model.load_image(os.path.join(img_dir, f)).to(dev)
        with torch.no_grad():
            res = model.calibrate(img, camera_model=camera_model)
        g = res["gravity"].vec3d[0].cpu().numpy()      # (3,) UP in camera frame
        rp = res["gravity"].rp[0].cpu().numpy()         # (roll, pitch) rad
        f_px = float(res["camera"].f[0].mean().cpu())
        cx, cy, dist = camera_dist(res["camera"])
        gunc = float(res.get("gravity_uncertainty", torch.tensor([np.nan]))[0]
                     if "gravity_uncertainty" in res else np.nan)
        cov_rp = res["covariance"][0, :2, :2].cpu().numpy()  # roll/pitch cov (rad^2)
        C = rp_cov_to_tangent(float(rp[0]), float(rp[1]), cov_rp, dev)
        names.append(f); gravs.append(g / np.linalg.norm(g)); rps.append(rp)
        focals.append(f_px); guncs.append(gunc); cxs.append(cx); cys.append(cy)
        dists.append(dist)
        covs.append([C[0, 0], C[1, 1], C[0, 1]])
        if k % 20 == 0:
            print(f"  {k}/{len(files)}  {f}  f={f_px:.1f} dist={np.round(dist,4)} "
                  f"sigma={gunc:.3f}rad")
    dists = np.array(dists) if dists and len(dists[0]) else np.zeros((len(names), 1))
    np.savez(out_path, names=np.array(names), gravity=np.array(gravs),
             rp=np.array(rps), focal=np.array(focals), gunc=np.array(guncs),
             cov=np.array(covs), cx=np.array(cxs), cy=np.array(cys),
             dist=dists, model_type=np.array(camera_model))
    print(f"saved {len(names)} to {out_path} (weights={weights} model={camera_model})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir")
    ap.add_argument("out_path")
    ap.add_argument("--weights", default="distorted", choices=("pinhole", "distorted"))
    ap.add_argument("--camera_model", default="simple_divisional",
                    choices=("pinhole", "radial", "simple_radial", "simple_divisional"))
    a = ap.parse_args()
    main(a.img_dir, a.out_path, a.weights, a.camera_model)
