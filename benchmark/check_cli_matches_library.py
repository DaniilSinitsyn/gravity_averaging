#!/usr/bin/env python3
"""Does gravity_averaging_refine agree with the library it wraps?

The CLI is not just a thin shell: it decides which pairs to use, how to
subsample them, and how to seed the calibration. A bug there would not show up
in any C++ gate, and comparing the CLI against the research driver cannot
isolate it either, because the two build their inputs differently on purpose.

So this rebuilds the CLI's inputs in Python -- same pair source, same stride,
same calibration seed -- calls the library directly, and compares against the
CLI's own --output_json. Run the CLI with --num_threads 1 and pass the same
here: the pipeline is only bit-reproducible single-threaded, so anything else
compares two samples of a distribution rather than two computations.

Usage:
  check_cli_matches_library.py --database PATH --gravity PATH --cli-json PATH \
      [--module-dir DIR] [--num-division-coeffs N] [--max-corrs-per-pair N]
"""

import argparse
import json
import sys

# pycolmap BEFORE numpy, deliberately. numpy can bind an older libstdc++ (from
# a conda environment on the library path), after which pycolmap's extension
# fails to find GLIBCXX_3.4.30 and reports it as a broken install. Importing
# pycolmap first resolves the newer library and numpy then loads against it.
import pycolmap  # isort: skip
import numpy as np  # isort: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True)
    parser.add_argument("--gravity", required=True)
    parser.add_argument("--cli-json", required=True)
    parser.add_argument("--module-dir")
    parser.add_argument("--num-division-coeffs", type=int, default=2)
    parser.add_argument("--max-corrs-per-pair", type=int, default=300)
    parser.add_argument("--min-num-matches", type=int, default=30)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--prior-sigma-deg", type=float, default=2.0)
    parser.add_argument("--shared-calib", type=int, default=1)
    parser.add_argument("--pipeline", type=int, default=1)
    args = parser.parse_args()

    if args.module_dir:
        sys.path.insert(0, args.module_dir)
    import pygravity_averaging as ga

    # Gravity priors: NAME gx gy gz [sigma_rad], '#' starts a comment.
    priors = {}
    for raw in open(args.gravity):
        line = raw.split("#", 1)[0].split()
        if len(line) < 4:
            continue
        g = np.array([float(x) for x in line[1:4]])
        sigma = float(line[4]) if len(line) > 4 else -1.0
        priors[line[0]] = (g / np.linalg.norm(g), sigma)

    db = pycolmap.Database.open(args.database)
    images = db.read_all_images()
    cam_of_id = {c.camera_id: c for c in db.read_all_cameras()}

    # Node order: database image order, keeping those with a prior -- the CLI
    # walks ReadAllImages() in the same order.
    names, image_ids, cams = [], [], []
    for im in images:
        if im.name in priors:
            names.append(im.name)
            image_ids.append(im.image_id)
            cams.append(cam_of_id[im.camera_id])
    num = len(names)
    if num < 2:
        raise SystemExit("fewer than two images carry a gravity prior")

    keypoints = {i: np.asarray(db.read_keypoints(i))[:, :2].astype(np.float64)
                 for i in image_ids}
    node_of_image = {i: k for k, i in enumerate(image_ids)}

    K = 3 + args.num_division_coeffs
    calib0 = np.zeros((num, K))
    center_scale = np.zeros((num, 3))
    gravity_prior = np.zeros((num, 3))
    prior_sigmas = np.zeros(num)
    default_sigma = np.deg2rad(args.prior_sigma_deg)
    for k, (name, cam) in enumerate(zip(names, cams)):
        scale = float(max(cam.width, cam.height))
        calib0[k, 0] = cam.mean_focal_length() / scale
        calib0[k, 1] = cam.principal_point_x
        calib0[k, 2] = cam.principal_point_y
        center_scale[k] = [cam.principal_point_x, cam.principal_point_y, scale]
        g, sigma = priors[name]
        gravity_prior[k] = g
        prior_sigmas[k] = sigma if sigma > 0 else default_sigma

    # Pairs: the verified two-view geometries, stride-subsampled, exactly as the
    # CLI does it.
    node_i, node_j, pix1, pix2 = [], [], [], []
    # pycolmap returns (pair_ids, geometries) as two parallel lists.
    pair_ids, geometries = db.read_two_view_geometries()
    for pair_id, two_view in zip(pair_ids, geometries):
        id1, id2 = pycolmap.pair_id_to_image_pair(pair_id)
        if id1 not in node_of_image or id2 not in node_of_image:
            continue
        matches = np.asarray(two_view.inlier_matches)
        if len(matches) < args.min_num_matches:
            continue
        stride = (max(1, len(matches) // args.max_corrs_per_pair)
                  if args.max_corrs_per_pair > 0 else 1)
        sel = matches[::stride]
        kp1, kp2 = keypoints[id1], keypoints[id2]
        ok = (sel[:, 0] < len(kp1)) & (sel[:, 1] < len(kp2))
        sel = sel[ok]
        if len(sel) < args.min_num_matches:
            continue
        node_i.append(node_of_image[id1])
        node_j.append(node_of_image[id2])
        pix1.append(np.ascontiguousarray(kp1[sel[:, 0]]))
        pix2.append(np.ascontiguousarray(kp2[sel[:, 1]]))
    print(f"rebuilt inputs: {num} images, {len(node_i)} pairs", file=sys.stderr)

    options = ga.GravitySampsonOptions()
    options.pipeline = args.pipeline
    options.shared_calib = bool(args.shared_calib)
    options.num_threads = args.num_threads

    gravity, calib, inlier_frac, *_ = ga.run_gravity_calib_sampson(
        node_i, node_j, pix1, pix2, calib0, center_scale, gravity_prior,
        options, prior_sigmas)

    cli = json.load(open(args.cli_json))
    assert len(cli["images"]) == num, (
        f"CLI reported {len(cli['images'])} images, library path has {num}")
    cli_by_name = {im["name"]: im for im in cli["images"]}

    worst = {}
    for k, name in enumerate(names):
        row = cli_by_name[name]
        scale = center_scale[k, 2]
        worst["focal_px"] = max(worst.get("focal_px", 0.0),
                                abs(row["focal_px"] - calib[k, 0] * scale))
        worst["cx_px"] = max(worst.get("cx_px", 0.0), abs(row["cx"] - calib[k, 1]))
        worst["cy_px"] = max(worst.get("cy_px", 0.0), abs(row["cy"] - calib[k, 2]))
        worst["gravity"] = max(worst.get("gravity", 0.0),
                               float(np.max(np.abs(np.asarray(row["gravity"])
                                                   - gravity[k]))))
        if K > 3:
            worst["division_coeff"] = max(
                worst.get("division_coeff", 0.0),
                float(np.max(np.abs(np.asarray(row["division_coeffs"])
                                    - calib[k, 3:]))))
    worst["inlier_fraction"] = abs(cli["inlier_fraction"] - inlier_frac)

    print(f"{'quantity':<18}{'max |CLI - library|':>22}")
    for key in sorted(worst):
        print(f"{key:<18}{worst[key]:>22.3e}")
    # The CLI's numbers arrive through JSON text. At 17 significant digits that
    # round-trips an IEEE double exactly, so the bar is the last bit of a
    # double scaled by the magnitude of the quantity -- not literal zero.
    tolerance = {
        "focal_px": 1e-9,
        "cx_px": 1e-10,
        "cy_px": 1e-10,
        "gravity": 1e-12,
        "division_coeff": 1e-12,
        "inlier_fraction": 1e-12,
    }
    identical = all(v <= tolerance.get(k, 0.0) for k, v in worst.items())
    print()
    print("VERDICT:", "AGREE (within double round-trip)" if identical
          else "DIFFERS")
    if not identical and args.num_threads != 1:
        print("  (num_threads != 1, so a nonzero difference may just be "
              "thread-order nondeterminism; rerun both with 1)")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
