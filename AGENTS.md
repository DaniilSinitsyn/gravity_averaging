# Repository map

This is a rewrite of the original research repository with Claude Code to
ensure reproducibility. Results are identical to the paper's, up to
floating-point error and RANSAC randomness. Equivalence is established by
measurement, not inspection (`benchmark/internal/`), so where a choice looks
unnecessarily specific it is usually matching the original exactly.

What lives where, and the conventions that are not visible from a file
listing. Read this before changing anything; several of the rules below exist
because breaking them produces a plausible wrong number rather than an error.

## Layout

```
include/gravity_averaging/      public headers
  sampson.h                     gravity-aligned Sampson refinement (Stages I-III)
  averaging_global.h            global gravity averaging
  cost_functions/               Ceres cost functors
  rda/                         RDA: radial model, pair estimator, averaging
src/gravity/                    the method
src/rda/                       RDA
src/exe/
  refine.cc                     -> gravity_averaging_refine
  rda_calibrate.cc             -> rda_calibrate
python/bindings.cc              pygravity_averaging (+ the rda submodule)
tests/                          four ctest gates
benchmark/                      evaluation; see below
  internal/                     provenance tools; need the research tree
scripts/                        run everything end to end; see below
docs/                           USAGE, INTEGRATION
paper_tables/                   generated LaTeX for the paper
```

## Libraries

| target | contents | depends on |
|--------|----------|------------|
| `ga_gravity` | the method | COLMAP, Ceres, Eigen |
| `ga_rda` | RDA's radial model and Eq. (14) averaging | Ceres, Eigen |
| `ga_rda_estimator` | RDA's per-pair stage | `ga_rda`, PoseLib |
| `gravity_averaging` | interface target pulling in all three | |

`ga_rda` deliberately does not depend on COLMAP or PoseLib, so the averaging
can be lifted on its own.

## Scripts

Numbered in running order. Each reads its configuration from the environment,
skips work that is already done, and writes under `$OUT` (default `./out`).

| script | does | cost |
|--------|------|------|
| `scripts/00_build.sh` | configure, build, run the gates | minutes |
| `scripts/05_prepare.sh` | raw images to a scene directory | ~minutes/scene |
| `scripts/10_refine.sh` | front-end over every scene | ~minutes/scene |
| `scripts/20_baselines.sh` | the evaluation arms, scored against GT | hours/dataset |
| `scripts/30_rda.sh` | RDA over every scene | ~minutes/scene |
| `scripts/40_tables.sh` | emit the paper tables from whatever is present | minutes |

Environment: `DATA` (root of `<dataset>/<scene>/`), `OUT`, `BUILD`, `JOBS`,
`PYTHON`, `DATASETS` (comma-separated subset), `ARMS`, `N_COEFFS`, and for
preparation `RAW`, `MATCHER`, `CAMERA_MODEL`, `GEOCALIB_PYTHON`.

A scene directory holds `db.db`, `images/`, `geocalib.npz`, `gt_sparse/`.

## Evaluation scripts

| script | measures |
|--------|----------|
| `benchmark/calib_metric_lib.py` | **the** calibration metric, vendored verbatim from the code that produced the published numbers |
| `benchmark/run_arms.py` | one scene through the arms, scored against GT |
| `benchmark/rda_all_datasets.py` | RDA per dataset row, and the LaTeX table |
| `benchmark/ate_tables.py` | the arm results per dataset row, beside the published cells |
| `benchmark/rda_calib_paper_metric.py` | one fit under `e_cal`/`e_dist` |
| `benchmark/pose_calib_err.py` | relative pose error (gauge-free) and calibration in px |
| `benchmark/frontend_time.py` | front-end runtime, one rule for every method |
| `benchmark/check_cli_matches_library.py` | the CLI agrees with the library it wraps |
| `benchmark/run_geocalib.py` | images to a `geocalib.npz` (needs torch + geocalib) |
| `benchmark/export_geocalib.py` | a GeoCalib `.npz` to the prior text files |
| `benchmark/internal/` | how the equivalence claim was established; needs the research tree, does not run on a clone |

Every table in the paper is generated, not transcribed: `tab_rda.tex` and
`tab_repro_ate.tex` from `scripts/40_tables.sh`, and `tab_equivalence.tex`
from `benchmark/internal/equivalence_table.py` over the JSON that refcheck
writes when `REFCHECK_JSON` is set. Generated `.tex` is not tracked.

`calib_metric_lib.py` is vendored on purpose and should not be "improved": its
value is that it is the same code that produced the published cells. A better
implementation exists elsewhere and disagrees by roughly 2x, which is fine as
a cross-check and wrong to mix into one table.

## Conventions that fail silently

* **Gravity has a global 2-DoF gauge** the geometry cannot observe. Judge
  pose, or judge gravity's shape with the gauge removed in the **world** frame;
  a single camera-frame Kabsch is invalid once cameras span much orientation.
* **Replacing a camera invalidates the stored inlier sets and two-view
  geometries** — they were verified under the camera present during matching.
  Re-verify (`--reverify`).
* **COLMAP has no division camera model.** Our calibration is least-squares
  fitted onto one of its models on export: `OPENCV_FISHEYE` costs 0.0003 px,
  `OPENCV` 21.6 px, `SIMPLE_RADIAL` 48.3 px. The exact coefficients only
  survive in `--output_json`.
* **Eq. (14)'s distortion prior sits inside the sum over pairs.** Once per
  camera is ~8000x weaker on a 4000-pair scene, and the coefficient collapses.
* **Coefficients started at exactly zero never move**: zero is their prior
  target and the objective is symmetric about it, so the solver sits on a
  stationary point. `--init_xi` defaults to `1e-6`.
* **A scene may hold more than one camera** — ETH3D reaches 76. Map image to
  camera through the database rather than taking the first.
* **Ceres is nondeterministic above one thread** (residuals reduce in
  thread-completion order). `--num_threads 1` is bit-reproducible; use it for
  any comparison that claims exactness.
* **Import pycolmap before numpy.** The other order binds an older libstdc++
  and pycolmap then fails to load with a `GLIBCXX` error that looks like a bad
  install.
* **One sqlite database, several processes** gives "database is locked" and the
  run dies without a result. The scripts copy per run; keep it that way.

## In RDA, `n` is an averaging parameter

(RDA = radial distortion averaging, Solonets et al., WACV 2026 — the second
paper this repository implements.)

`--num_coeffs` sets how many division coefficients **Eq. (14)** carries. The
per-pair stage is always the `n = 1` minimal solver, and there is no per-pair
solver for `n > 1` in this codebase. On real data a larger `n` recovers nothing
beyond the first coefficient at any prior weight; the README has the detail.

## Where this gets stuck

Written down because each of these costs an hour to rediscover.

### Build

* **`colmap_DIR` and `Ceres_DIR` must agree.** Ceres types cross the COLMAP
  ABI boundary, so a different Ceres links cleanly and then misbehaves at
  runtime. Find the one COLMAP was built against -- check its
  `CMakeCache.txt` for `Ceres_DIR` rather than guessing at a system install.
* **PoseLib is fetched at the revision COLMAP pins**, which needs network. To
  reuse an existing checkout set
  `FETCHCONTENT_SOURCE_DIR_POSELIB=<colmap-build>/_deps/poselib-src`.
* `-DGA_BUILD_PYTHON=ON` is needed for `pygravity_averaging`; it is off by
  default, so `import pygravity_averaging` failing usually means it was never
  built.

### Data

* **No dataset is included, and none is downloaded.** `scripts/05_prepare.sh`
  starts from `<dataset>/<scene>/images/` and getting a dataset into that
  shape is the user's job.
* **`gt_sparse/` is not produced by anything here.** It is the dataset's own
  ground truth and is read only when scoring. Without it the method still
  runs; nothing can be evaluated.
* `geocalib.npz` needs `torch` and the `geocalib` package, which nothing else
  here needs. Give `benchmark/run_geocalib.py` its own interpreter through
  `GEOCALIB_PYTHON` rather than installing torch beside everything else.
* `colmap` and `glomap` must be on `PATH` for preparation and the arms. The
  libraries being installed does not put the binaries there.
* **`MATCHER` and `CAMERA_MODEL` in preparation are real choices.**
  Sequential matching for video, exhaustive for unordered collections; the
  camera model is the one two-view verification runs under, so a wildly wrong
  one costs inliers before the refiner ever sees the pairs.

### Evaluation

* **`benchmark/ate_tables.py` carries the published cells for six named
  datasets only.** On any other dataset it still aggregates, but the
  "published" column has nothing to compare against.
* **`scripts/20_baselines.sh` is hours per dataset** -- a mapper per arm per
  scene. Do not launch it across everything to answer a question that one
  scene would settle.
* **`benchmark/internal/` does not run on a clone.** It needs the research
  tree the method was developed in. It is the record of the equivalence
  claim, not a tool.
* **Do not "improve" `benchmark/calib_metric_lib.py`.** It is vendored
  verbatim because it is the code that produced the published cells. A better
  implementation exists and disagrees by roughly 2x; that is fine as a
  cross-check and wrong to mix into one table.

### Questions already settled -- do not re-open without new evidence

* **`n > 1` in RDA recovers nothing.** At every prior weight that keeps the
  first coefficient sane the higher ones are exactly zero; where they are
  non-zero the first has collapsed. It is not a tuning problem, and it is not
  fixed by writing a per-pair solver for `n > 1` -- RDA has no such solver
  and does not need one. The README has the result.
* **There is no reference implementation of RDA to compare against.** Settle
  questions about it by measurement against GT or by re-reading the paper,
  not by looking for the authors' code.
* **A single scene is not a dataset row.** `scannetpp/02a980c994` scores
  5.71px for RDA against a row median of 41.67 over 49 scenes. Conclusions
  drawn from one scene have been wrong here more than once.

## Tests

`ctest --test-dir build` runs four gates: `radial_model`, `averaging`,
`gravity_sampson`, `rda_estimator`. They are fast and are the first thing to
run after any change.
