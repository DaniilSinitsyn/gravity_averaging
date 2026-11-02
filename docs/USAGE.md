# Usage

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -Dcolmap_DIR=<colmap-install>/share/colmap \
  -DCeres_DIR=<ceres-install>/lib/cmake/Ceres
cmake --build build -j
ctest --test-dir build
```

`-DGA_BUILD_PYTHON=ON` adds the Python module. Point `Ceres_DIR` at the same
Ceres COLMAP was built against — its types cross the ABI boundary, so a
different version links and then misbehaves. PoseLib is fetched at the revision
COLMAP pins; set `FETCHCONTENT_SOURCE_DIR_POSELIB=<colmap-build>/_deps/poselib-src`
to reuse an existing checkout.

## Refine a scene

The input is a COLMAP database that has been through feature extraction and
matching, plus per-image gravity priors.

```bash
# priors.gravity.txt (NAME gx gy gz [sigma_rad]) and priors.calib.txt
# (NAME focal_px cx cy [c_1 ...]) from a GeoCalib .npz:
benchmark/export_geocalib.py --geocalib geocalib.npz --out-prefix priors --scale 3264

build/gravity_averaging_refine \
  --database_path db.db --output_database_path refined.db \
  --gravity_path priors.gravity.txt --calib_init priors.calib.txt \
  --export_camera_model OPENCV_FISHEYE --reverify \
  --write_two_view_geometries \
  --pipeline 1 --num_division_coeffs 4 --shared_calib 1 \
  --output_json calib.json --timing_path frontend.json

colmap mapper --database_path refined.db --image_path images/ --output_path sparse/
```

What lands in the database: the fitted camera, the refined gravity in
`pose_priors`, and (with `--write_two_view_geometries`) our relative poses in
`two_view_geometries`. The division coefficients also go to `--output_json`,
since no COLMAP model holds them exactly.

`--pipeline 2` uses the projective middle with the Hartley focal init. Use it
when the prior focal cannot be trusted — pipeline 1 keeps it, and on a scene
where GeoCalib is far off (fiord: 1781 px against a GT of 996) pipeline 1
cannot recover.

`--num_threads 1` makes a run bit-reproducible. `--help` lists everything.

## Run the paper's arms

```bash
benchmark/run_arms.py --scene <prepared-scene> --out arms/ \
  --arms colmap,colmap_ours,glomap,glomap_ours,pan_geocalib,pan_ours \
  --refine-bin build/gravity_averaging_refine \
  --refine-args "--pipeline 2 --num_division_coeffs 4 --shared_calib 1"
```

The scene directory needs `db.db`, `images/`, `geocalib.npz`, `gt_sparse/`. Each
arm runs on its own copy of the database and is scored by the paper's metric
(median projection-center error as a percentage of the GT camera-spread
diameter, plus rotation error). Results go to `arms/arms.json`.

Example output, `eth3d/courtyard` (23 images, GT diameter 14.98):

| arm | registered | ATE % | rot median | seconds |
|-----|-----------|-------|-----------|---------|
| colmap | 23 | 0.240 | 0.127 deg | 31 |
| colmap_ours | 23 | **0.077** | 0.144 deg | 52 |
| glomap | 23 | 4.029 | 2.142 deg | 48 |
| glomap_ours | 23 | **0.088** | 0.153 deg | 52 |
| pan_geocalib | **16** | 0.187 | 0.059 deg | 25 |
| pan_ours | 23 | 0.088 | 0.152 deg | 54 |

Always read `registered` alongside the error: `pan_geocalib` placed 16 of 23
images here, so its 0.187% is over a different image set than the rest and is
not comparable to them.

### Which configuration the paper used

`benchmark/scene_configs.json` is extracted from the research run logs -- the
actual `optimize_gravity_calib.py` invocation for each of 111 scenes. There are
only two:

| scenes | flags |
|--------|-------|
| 106 (eth3d, euroc, fiord, kitti360, lamar, mip360, phototourism, scannetpp, tumvi) | `--K 7 --pipeline 2 --analytic 1` |
| 5 (eth3d_rig) | the same plus `--min_pair_motion_px 10 --second_ransac 1` |

So **every published scene used pipeline 2**, with `K = 7` (focal, principal
point and four even coefficients). Pipeline 1 is a valid mode but is not the
configuration behind any published number -- do not reach for it by default.

For the CLI those map to `--pipeline 2 --num_division_coeffs 4`.

**Two settings are per scene, not global.** `--export-camera-model` must be one
the lens can live in (`OPENCV_FISHEYE` for fisheye; the fit RMS is logged and
says so), and `--refine-args` carries the pipeline: pipeline 1 keeps the prior
focal, so a scene whose prior focal is far off needs `--pipeline 2`. Getting
either wrong produces a plausible result rather than an error -- running fiord
under pipeline 1 returns a focal 174% high where pipeline 2 returns +4%.

And the **input database matters**: two prepared trees here hold fiord
databases with identical image, match and camera counts but different content
(one is a symlink elsewhere), and they give 1040 px against the published
994 px. Absolute numbers are only comparable to published ones on the database
that produced them.

## RDA

```bash
build/rda_calibrate --database_path db.db --num_coeffs 1 \
  --output_json rda.json --timing_path frontend.json
```

`--num_coeffs` sets n for the **averaging only**. The per-pair stage is always
RDA's n = 1 minimal solver (PoseLib's 9-point): a larger n changes Eq. (14),
not the initialisation, and there is no per-pair solver for n > 1 in this
codebase. Coefficients the solver does not provide start at `--init_xi`
(default `1e-6`) rather than at zero, which is a stationary point of the
objective: their prior target is zero and the objective is symmetric about it,
so a coefficient started there never moves.

## Evaluation helpers

| script | what it measures |
|--------|------------------|
| `benchmark/pose_calib_err.py` | relative pose error (gauge-free) and calibration error in pixels, against a COLMAP GT model |
| `benchmark/rda_calib_paper_metric.py` | a calibration against GT under the paper's `e_cal`/`e_dist`, in pixels |
| `benchmark/rda_all_datasets.py` | the same across every scene, aggregated per dataset, and the LaTeX table |
| `benchmark/frontend_time.py` | front-end runtime under one rule for every method: everything before the global bundle adjustment |
| `benchmark/check_cli_matches_library.py` | that the CLI agrees with the library it wraps |
| `benchmark/export_geocalib.py` | GeoCalib `.npz` into the two text files the CLI reads |
