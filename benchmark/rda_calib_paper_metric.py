#!/usr/bin/env python3
"""Calibration error of a RDA fit (or ours) under the PAPER's metric.

This is the metric behind the paper's calibration table. A 1-D radial sweep
with a least-squares gauge is easier to write and compares two fits against
each other perfectly well, but it is a DIFFERENT measurement, and numbers from
one must never share a table with numbers from the other. The published
e_cal/e_dist are:

  e_cal   median, over a 40px grid pooled across all images, of
          || GT.project( EST.unproject(p) ) - p ||, on grid points inside
          0.95 x the radius at which the GT camera still round-trips
          (the fisheye circle -- rectangular margins keep image corners, which
          lie outside the lens and where GT itself errs by ~120px);
  e_dist  the same after the single best PER-IMAGE focal gauge, found by
          minimising the median over a scale on the ray's z. The gauge acts on
          rays, so it is exact and identical for every method.

Both sides go through benchmark/calib_metric_lib.py, which is the metric
vendored into this repository, so the numbers land in the same units and
definitions as the published table rather than near them.

RDA estimates no principal point, so its camera is centred -- that is the
method's own assumption, not a handicap imposed here.

Usage (needs the research venv, which has pycolmap + scipy):
  rda_calib_paper_metric.py --gt GT_SPARSE --fit rda.json [--ours-npz O.npz]
"""

import argparse
import json
import os
import sys

import pycolmap  # noqa: F401  MUST precede numpy: importing numpy first binds an
                 # older libstdc++ and pycolmap then fails on GLIBCXX_3.4.30.
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT sparse dir (COLMAP model)")
    ap.add_argument("--fit", default="", help="rda_calibrate --output_json")
    ap.add_argument("--ours-npz", default="", help="our refined solution")
    ap.add_argument("--database", default="",
                    help="scene database, to map images to cameras when a "
                         "scene carries more than one (ETH3D)")
    ap.add_argument("--step", type=int, default=40)
    ap.add_argument("--metric-lib", default=HERE,
                    help="directory holding calib_metric_lib.py; point it at "
                         "another implementation only to compare scorers")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    if bool(args.fit) == bool(args.ours_npz):
        ap.error("pass exactly one of --fit or --ours-npz")

    sys.path.insert(0, args.metric_lib)
    import calib_metric_lib as SL

    gt = pycolmap.Reconstruction(args.gt)
    gt_by_name = {im.name: gt.cameras[im.camera_id] for im in gt.images.values()}
    wh_by_name = {im.name: (gt.cameras[im.camera_id].width,
                            gt.cameras[im.camera_id].height)
                  for im in gt.images.values()}

    if args.ours_npz:
        d = np.load(args.ours_npz, allow_pickle=True)
        names = [str(n) for n in d["names"]]
        calib = np.asarray(d["calib"], float)
        cs = np.asarray(d["center_scale"], float)
        est = {n: SL.unproj_poly(calib[k, 0], calib[k, 1], calib[k, 2],
                                 cs[k, 2], calib[k, 3:])
               for k, n in enumerate(names)}
        desc = f"ours ({calib.shape[1] - 3} coeffs)"
    else:
        fit = json.load(open(args.fit))
        fit_cams = {int(c["camera_id"]): c for c in fit["cameras"]}

        # ETH3D scenes carry up to 76 cameras, so the image -> camera map
        # matters: taking cameras[0] would score one camera's parameters
        # against every image in the scene.
        db_of = {}
        if args.database and len(fit_cams) > 1:
            import sqlite3
            con = sqlite3.connect(args.database)
            try:
                db_of = {n: int(c) for n, c in
                         con.execute("SELECT name, camera_id FROM images")}
            finally:
                con.close()

        def unproj_for(cam, w, h):
            scale = float(cam["scale"])
            f_norm = float(cam["focal_px"]) / scale
            # xi -> the ray form unproj_poly expects: the lift
            # consumes scale-normalised points, so c_m = xi_m * f_norm.
            poly = [float(xi) * f_norm for xi in cam["division_coeffs"]]
            # RDA places the principal point at the image centre.
            return SL.unproj_poly(f_norm, 0.5 * w, 0.5 * h, scale, poly)

        est = {}
        only = next(iter(fit_cams.values()))
        for n, (w, h) in wh_by_name.items():
            cam = fit_cams.get(db_of.get(n), only) if db_of else only
            est[n] = unproj_for(cam, w, h)
        ncoef = len(only["division_coeffs"])
        desc = (f"RDA n={ncoef} ({len(fit_cams)} cam, "
                f"{fit.get('num_pairs_used', 0)} pairs)")

    errs, shape, scales = [], [], []
    for n, unproj in est.items():
        if n not in gt_by_name:
            continue
        w, h = wh_by_name[n]
        errs.append(SL.calib_err_pixels(gt_by_name[n], unproj, w, h, args.step))
        e_s, s = SL.calib_err_pixels_shape(gt_by_name[n], unproj, w, h,
                                           args.step, ret_scale=True)
        shape.append(e_s)
        scales.append(s)
    if not errs:
        raise SystemExit("no image matched the GT model by name")

    errs = np.concatenate(errs)
    shape = np.concatenate(shape)
    scales = np.asarray(scales, float)
    out = {
        "label": args.label or desc,
        "desc": desc,
        "n_images": len(scales),
        "e_cal_med": float(np.median(errs)),
        "e_cal_mean": float(np.mean(errs)),
        "e_dist_med": float(np.median(shape)),
        "e_dist_mean": float(np.mean(shape)),
        "focal_gauge_med": float(np.median(scales)),
    }
    print(f"{out['label']:<34} e_cal={out['e_cal_med']:9.4f} "
          f"(mean {out['e_cal_mean']:9.4f})   "
          f"e_dist={out['e_dist_med']:9.4f} (mean {out['e_dist_mean']:9.4f})   "
          f"focal gauge x{out['focal_gauge_med']:.4f}  imgs={out['n_images']}")
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
