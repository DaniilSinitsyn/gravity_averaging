#!/usr/bin/env python3
"""Turn a GeoCalib .npz into the two text files gravity_averaging_refine reads.

The research driver seeds the calibration from GeoCalib's own prediction, not
from a pinhole: GeoCalib's `simple_divisional` model is exactly first order in
r^2, so its (f, k1) map in closed form onto the pipeline's even polynomial as
  focal_n = f / scale,   c_1 = k1 * scale / f,
with the principal point taken straight from GeoCalib. Seeding from the
database camera with zero distortion instead is a different starting point,
and the global stage is non-convex, so it does not converge to the same place.

Writes:
  <out>.gravity.txt   NAME gx gy gz sigma_rad     (COLMAP down convention)
  <out>.calib.txt     NAME focal_px cx cy c1      (pipeline units)
"""

import argparse
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geocalib", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--scale", type=float,
                        help="max(width, height); needed for c_1 and taken "
                             "from the npz when it stores it")
    args = parser.parse_args()

    d = np.load(args.geocalib, allow_pickle=True)
    names = [str(n) for n in d["names"]]
    gravity = np.asarray(d["gravity"], float)
    gravity = -gravity / np.linalg.norm(gravity, axis=1, keepdims=True)
    gunc = np.asarray(d["gunc"], float) if "gunc" in d.files else None
    focal = np.asarray(d["focal"], float)
    has_dist = "dist" in d.files and "cx" in d.files

    with open(f"{args.out_prefix}.gravity.txt", "w") as f:
        f.write("# NAME gx gy gz sigma_rad  (COLMAP down)\n")
        for i, n in enumerate(names):
            sigma = f" {gunc[i]:.10f}" if gunc is not None else ""
            f.write(f"{n} {gravity[i,0]:.12f} {gravity[i,1]:.12f} "
                    f"{gravity[i,2]:.12f}{sigma}\n")

    if not has_dist:
        print("npz carries no GeoCalib principal point / distortion; "
              "wrote gravity only", file=sys.stderr)
        return 0
    if args.scale is None:
        raise SystemExit("--scale is required to convert k1 to c_1")

    cx = np.asarray(d["cx"], float)
    cy = np.asarray(d["cy"], float)
    dist = np.asarray(d["dist"], float)
    with open(f"{args.out_prefix}.calib.txt", "w") as f:
        f.write("# NAME focal_px cx cy c_1  (pipeline units)\n")
        for i, n in enumerate(names):
            k1 = float(np.atleast_1d(dist[i])[0])
            c1 = k1 * args.scale / focal[i]
            f.write(f"{n} {focal[i]:.10f} {cx[i]:.10f} {cy[i]:.10f} "
                    f"{c1:.12f}\n")
    print(f"wrote {args.out_prefix}.gravity.txt and "
          f"{args.out_prefix}.calib.txt ({len(names)} images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
