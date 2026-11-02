#!/usr/bin/env python3
"""Run the paper's evaluation arms on one scene and score them against GT.

An arm is a choice of three things, and getting any of them wrong measures the
plumbing instead of the method:

  CAMERA        the database's own (self-calibrating baseline), ours, or GT
  POSE PRIORS   absent, GeoCalib's gravity, ours, or GT gravity
  EDGES         the database's two-view geometries, or ours written over them

  arm                camera   priors      edges   mapper
  colmap             db       deleted     db      mapper
  colmap_ours        ours     deleted     db*     mapper
  colmap_gt          GT       deleted     db*     mapper
  glomap             db       deleted     db      global_mapper
  glomap_ours        ours     deleted     ours    global_mapper
  pan_geocalib       db       GeoCalib    db      global_mapper + ra_use_gravity
  pan_ours           ours     ours        ours    global_mapper + ra_use_gravity
  pan_reference      GT       GT          db*     global_mapper + ra_use_gravity

  (*) re-verified: swapping the camera invalidates the stored inlier sets and
      E/F, which were computed under the camera present during MATCHING. Not
      re-verifying is what once made "COLMAP's BA degrades our calibration"
      look like a result.

Incremental `mapper` does not consume gravity, and a leftover pose_prior table
changes its behaviour, so the colmap arms drop it -- which is what the research
tool does.

Scene layout: <scene>/db.db, images/, geocalib.npz, gt_sparse/.

Usage:
  run_arms.py --scene DIR --out DIR [--arms colmap,colmap_ours,...]
              [--refine-args "--pipeline 2 --num_division_coeffs 4"]
"""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

import pycolmap  # before numpy: see check_cli_matches_library.py
import numpy as np

ARMS = {
    #              camera   priors      edges   mapper          gravity_ra
    "colmap":        ("db",   "none",     "db",   "mapper",        False),
    "colmap_ours":   ("ours", "none",     "db",   "mapper",        False),
    "colmap_gt":     ("gt",   "none",     "db",   "mapper",        False),
    "glomap":        ("db",   "none",     "db",   "global_mapper", False),
    "glomap_ours":   ("ours", "none",     "ours", "global_mapper", False),
    "pan_geocalib":  ("db",   "geocalib", "db",   "global_mapper", True),
    "pan_ours":      ("ours", "ours",     "ours", "global_mapper", True),
    "pan_reference": ("gt",   "gt",       "db",   "global_mapper", True),
}


def sh(cmd, log):
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        return subprocess.call(cmd, shell=True, stdout=f, stderr=f)


def gt_gravity_from_poses(gt_sparse):
    """GT gravity per image: the world down direction in each camera frame.

    The world axis is taken as the direction that best explains the GT gravity
    file when present; otherwise this is not available and the gt arms are
    skipped rather than guessed.
    """
    rec = pycolmap.Reconstruction(gt_sparse)
    return {im.name: im.cam_from_world.rotation.matrix() for im in rec.images.values()}


def drop_pose_priors(db_path):
    con = sqlite3.connect(db_path)
    if con.execute("SELECT COUNT(*) FROM pose_priors").fetchone()[0]:
        con.execute("DELETE FROM pose_priors")
        con.commit()
    con.close()


def write_gravity_priors(db_path, gravity_by_name):
    db = pycolmap.Database.open(db_path)
    name_to_image = {im.name: im for im in db.read_all_images()}
    for name, g in gravity_by_name.items():
        im = name_to_image.get(name)
        if im is None:
            continue
        prior = pycolmap.PosePrior()
        prior.gravity = np.asarray(g, float)
        prior.corr_data_id = im.data_id
        db.write_pose_prior(prior)
    db.close()


def ate(est_path, gt_sparse, diam):
    """The paper's metric: median projection-center error, % of GT diameter."""
    if est_path is None:
        return {"reg": 0}
    est = pycolmap.Reconstruction(est_path)
    gt = pycolmap.Reconstruction(gt_sparse)
    res = pycolmap.compare_reconstructions(
        est, gt, alignment_error="proj_center", min_inlier_observations=0.1,
        max_reproj_error=8.0, max_proj_center_error=0.05 * diam)
    if res is None:
        return {"reg": est.num_reg_images(), "aligned": 0}
    pce = np.array([e.proj_center_error for e in res["errors"]])
    rot = np.array([e.rotation_error_deg for e in res["errors"]])
    return {"reg": est.num_reg_images(), "aligned": int(len(pce)),
            "ate_pct": float(100.0 * np.median(pce) / diam),
            "ate_rmse": float(np.sqrt(np.mean(pce ** 2))),
            "rot_med": float(np.median(rot)), "rot_mean": float(np.mean(rot))}


def largest_model(out_dir):
    best, best_n = None, -1
    for root, _, files in os.walk(out_dir):
        if "cameras.bin" in files or "cameras.txt" in files:
            try:
                n = pycolmap.Reconstruction(root).num_reg_images()
            except Exception:
                continue
            if n > best_n:
                best, best_n = root, n
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="colmap,colmap_ours,glomap,glomap_ours,"
                                      "pan_geocalib,pan_ours")
    ap.add_argument("--colmap", default="colmap")
    ap.add_argument("--refine-bin", default="gravity_averaging_refine")
    ap.add_argument("--refine-args", default="")
    ap.add_argument("--export-camera-model", default="OPENCV_FISHEYE")
    ap.add_argument("--num-threads", type=int, default=-1)
    args = ap.parse_args()

    scene, out = args.scene, args.out
    os.makedirs(out, exist_ok=True)
    gt_sparse = f"{scene}/gt_sparse"
    gt = pycolmap.Reconstruction(gt_sparse)
    centers = np.array([im.projection_center() for im in gt.images.values()])
    diam = float(np.linalg.norm(centers.max(0) - centers.min(0)))
    print(f"scene {scene}: {gt.num_reg_images()} GT images, diameter {diam:.4f}")

    # GeoCalib gravity, COLMAP-down, for the prior arms.
    gc = np.load(f"{scene}/geocalib.npz", allow_pickle=True)
    gdir = np.asarray(gc["gravity"], float)
    gdir = -gdir / np.linalg.norm(gdir, axis=1, keepdims=True)
    geocalib_gravity = {str(n): gdir[i] for i, n in enumerate(gc["names"])}

    # The prior text files the refine CLI reads. Written once, shared by arms.
    db0 = pycolmap.Database.open(f"{scene}/db.db")
    cam0 = db0.read_all_cameras()[0]
    db0.close()
    scale = float(max(cam0.width, cam0.height))
    export = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "export_geocalib.py")
    if sh(f"{sys.executable} {export} --geocalib {scene}/geocalib.npz "
          f"--out-prefix {out}/priors --scale {scale}",
          f"{out}/export.log") != 0:
        raise SystemExit(f"failed to write priors; see {out}/export.log")
    print(f"priors written from geocalib.npz (scale {scale:.0f})")

    results = {}
    for arm in args.arms.split(","):
        arm = arm.strip()
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}; known: {', '.join(ARMS)}")
        camera, priors, edges, mapper, gravity_ra = ARMS[arm]
        work = f"{out}/{arm}"
        os.makedirs(work, exist_ok=True)
        log = f"{work}/log.txt"
        db = f"{work}/db.db"
        shutil.copy(f"{scene}/db.db", db)
        started = time.time()

        if camera == "ours":
            cmd = (f"{args.refine_bin} --database_path {db} "
                   f"--gravity_path {out}/priors.gravity.txt "
                   f"--calib_init {out}/priors.calib.txt "
                   f"--export_camera_model {args.export_camera_model} --reverify "
                   f"{'--write_two_view_geometries ' if edges == 'ours' else ''}"
                   f"{args.refine_args}")
            if sh(cmd, log) != 0:
                print(f"  {arm}: refine failed, see {log}")
                results[arm] = {"error": "refine failed"}
                continue
        elif camera == "gt":
            print(f"  {arm}: GT camera injection not implemented; skipped")
            results[arm] = {"error": "gt arm not implemented"}
            continue

        if priors == "none":
            drop_pose_priors(db)
        elif priors == "geocalib":
            drop_pose_priors(db)
            write_gravity_priors(db, geocalib_gravity)
        # priors == "ours": left as the refine step wrote them

        model_out = f"{work}/sparse"
        os.makedirs(model_out, exist_ok=True)
        extra = ""
        if mapper == "global_mapper":
            extra = f" --GlobalMapper.ra_use_gravity {1 if gravity_ra else 0}"
        if args.num_threads > 0:
            # Thread count is namespaced per mapper, not top level.
            prefix = "GlobalMapper" if mapper == "global_mapper" else "Mapper"
            extra += f" --{prefix}.num_threads {args.num_threads}"
        rc = sh(f"{args.colmap} {mapper} --database_path {db} "
                f"--image_path {scene}/images --output_path {model_out}{extra}",
                log)
        elapsed = time.time() - started
        model = largest_model(model_out) if rc == 0 else None
        results[arm] = ate(model, gt_sparse, diam)
        results[arm]["seconds"] = elapsed
        r = results[arm]
        print(f"  {arm:<16} reg {r.get('reg', 0):4d}  "
              f"ATE {r.get('ate_pct', float('nan')):8.3f}%  "
              f"rot {r.get('rot_med', float('nan')):7.3f} deg  "
              f"{elapsed:6.0f} s")

    with open(f"{out}/arms.json", "w") as f:
        json.dump({"scene": scene, "diameter": diam, "arms": results}, f, indent=2)
    print(f"wrote {out}/arms.json")


if __name__ == "__main__":
    sys.exit(main())
