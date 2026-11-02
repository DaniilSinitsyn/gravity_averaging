# gravity_averaging

Reference implementation of **Joint Global Camera Calibration and Gravity
Refinement from Learned Priors**, together with a complete implementation of
**Global Focal and Radial Distortion Averaging from Radial Fundamental
Matrices** (Solonets, Sinitsyn and Cremers, WACV 2026), referred to throughout
as **RDA** (radial distortion averaging).

Both are built against an installed COLMAP rather than as a fork of it, and
both run end to end on a COLMAP database.

## Status

This is a rewrite of the original research repository with
[Claude Code](https://claude.com/claude-code) to ensure reproducibility.
Results are identical to the paper's, up to floating-point error and RANSAC
randomness.

| | |
|---|---|
| front-end | complete; **bit-identical** to the implementation used for the paper |
| RDA | complete; pair stage and averaging, any number of division coefficients |
| evaluation arms | all eight the paper reports, plus GT-reference controls |
| tests | four `ctest` gates, all passing |

Equivalence was checked at the strongest standard available: the research
sources were built as a second module against the same COLMAP, Ceres and
PoseLib and run single-threaded on identical inputs. Over four input sets and
**8.9M real correspondences** — synthetic, ETH3D *courtyard*, FIORD
*Kitchen\_In*, ScanNet++ *02a980c994* — every output matched bit for bit:
per-image gravity and calibration, per-pair yaw and translation, inlier
fraction.

## What is here

| | |
|---|---|
| `include/gravity_averaging/`, `src/gravity/` | the method: staged gravity-aligned Sampson refinement (Stages I–III), global gravity averaging, the Bayesian variant |
| `src/rda/`, `include/gravity_averaging/rda/` | **RDA**: radial fundamental matrix estimation and Eq. (14) averaging |
| `src/exe/gravity_averaging_refine` | refine a COLMAP database in place, or into a copy |
| `src/exe/rda_calibrate` | run RDA end to end on a database |
| `python/` | `pygravity_averaging`, a drop-in for the patched pycolmap |
| `benchmark/` | the paper's arms, plus pose / calibration / runtime evaluation |
| `tests/` | four `ctest` gates |

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -Dcolmap_DIR=<colmap-install>/share/colmap \
  -DCeres_DIR=<ceres-install>/lib/cmake/Ceres
cmake --build build -j && ctest --test-dir build
```

```bash
# refine a matched database, then map with the result
build/gravity_averaging_refine \
  --database_path db.db --output_database_path refined.db \
  --gravity_path priors.gravity.txt --calib_init priors.calib.txt \
  --export_camera_model OPENCV_FISHEYE --reverify \
  --write_two_view_geometries --pipeline 2 --num_division_coeffs 4

colmap mapper --database_path refined.db --image_path images/ --output_path sparse/
```

See [docs/USAGE.md](docs/USAGE.md) for the rest, including RDA.

## Requirements and data layout

* COLMAP installed (the libraries, not a fork), and the **same** Ceres it was
  built against — its types cross the ABI boundary, so a different version
  links and then misbehaves.
* Eigen, PoseLib (fetched at the revision COLMAP pins), CMake, a C++17
  compiler.
* For the evaluation scripts: Python with `pycolmap`, `numpy` and `scipy`.
* `colmap` and `glomap` on `PATH` (preparation and the arms).
* For the GeoCalib priors only: `torch` and the `geocalib` package.

`scripts/05_prepare.sh` builds a scene directory from raw images: COLMAP
feature extraction and matching for `db.db`, then GeoCalib for `geocalib.npz`.
It needs `colmap` on `PATH`, and an interpreter with `torch` and the
`geocalib` package for the priors (`GEOCALIB_PYTHON`). `gt_sparse/` is the
dataset's own ground truth and is not produced here — it is only used for
scoring.

Each scene is a directory:

```
<dataset>/<scene>/
  db.db          COLMAP database, after feature extraction and matching
  images/        the images
  geocalib.npz   per-image gravity and calibration priors
  gt_sparse/     ground-truth COLMAP model, for scoring only
```

`DATA` points at the root holding `<dataset>/<scene>/`. Only `gt_sparse/` is
evaluation-only — the method itself needs the database and the priors.

## Reproducing everything

`scripts/` runs the whole evaluation end to end. Each script reads its
configuration from the environment, skips work already done, and writes under
`$OUT` (default `./out`), so a run can be interrupted and resumed.

```bash
export DATA=/path/to/prepared          # holds <dataset>/<scene>/
export colmap_DIR=<colmap-install>/share/colmap

scripts/00_build.sh        # configure, build, run the gates
RAW=/path/to/raw \
  scripts/05_prepare.sh    # raw images -> db.db + geocalib.npz
scripts/10_refine.sh       # front-end over every scene
scripts/20_baselines.sh    # every evaluation arm, scored against GT
scripts/30_rda.sh         # RDA over every scene
scripts/40_tables.sh       # emit the paper tables from what is present
```

A scene directory holds `db.db`, `images/`, `geocalib.npz` and `gt_sparse/`.
Useful knobs: `DATASETS=tumvi,fiord` for a subset, `JOBS` for concurrency,
`ARMS` to select arms, `N_COEFFS` for RDA's averaging order.

Only `20_baselines.sh` is expensive — it runs a mapper per arm per scene, so
hours per dataset. The rest are minutes per scene.

## Baselines

`benchmark/run_arms.py` runs every arm the paper reports. An arm is a choice
of camera, pose priors and two-view edges; getting any of the three wrong
measures the plumbing rather than the method.

| arm | camera | priors | edges | mapper |
|-----|--------|--------|-------|--------|
| `colmap` | database | — | database | `mapper` |
| `colmap_ours` | ours | — | database † | `mapper` |
| `colmap_gt` | GT | — | database † | `mapper` |
| `glomap` | database | — | database | `global_mapper` |
| `glomap_ours` | ours | — | ours | `global_mapper` |
| `pan_geocalib` | database | GeoCalib | database | `global_mapper` + gravity RA |
| `pan_ours` | ours | ours | ours | `global_mapper` + gravity RA |
| `pan_reference` | GT | GT | database † | `global_mapper` + gravity RA |

† re-verified: swapping the camera invalidates the stored inlier sets, which
were computed under the camera present during matching.

## RDA: radial distortion averaging

The second paper is implemented in full, not as a stub: the per-pair radial
fundamental matrix stage and the Eq. (14) global averaging, callable from the
CLI, from Python, or by linking the library.

```bash
build/rda_calibrate --database_path db.db --num_coeffs 1 --output_json rda.json
```

```python
import pygravity_averaging as ga
est = ga.rda.estimate_radial_fundamental(x1, x2, scale, 1, opts)
res = ga.rda.calibrate(pairs, num_cameras, n, opts, focal_init, coeff_init)
```

`ga_rda` is the averaging math (Eigen and Ceres only); `ga_rda_estimator`
adds the PoseLib pair stage.

**`--num_coeffs` sets `n` for the averaging only.** The per-pair stage is
always RDA's `n = 1` minimal solver: a larger `n` changes Eq. (14), not the
initialisation, and there is no per-pair solver for `n > 1` here.

Measured across all six dataset rows — 92 scenes, scored with the paper's own
calibration metric — `e_cal / e_dist` in pixels, median over scenes:

| dataset | ours | RDA |
|---------|------|------|
| ScanNet++ | **1.32 / 1.20** | 41.7 / 4.93 |
| TUM-VI | **0.64 / 0.63** | 7.66 / 1.55 |
| EuRoC | **1.84 / 1.84** | 14.9 / 12.2 |
| KITTI-360 | **6.47 / 5.29** | 73.4 / 18.0 |
| FIORD | **10.1 / 8.78** | 189 / 44.4 |
| ETH3D | **22.7 / 1.91** | 92.4 / 15.5 |

On real data `n > 1` recovers nothing beyond the first coefficient, at any
prior weight. Swept over `--lambda` on two scenes the behaviour falls into two
disjoint regimes: wherever the first coefficient is sane the higher ones are
exactly zero and `n = 2` reproduces `n = 1` to the digit; wherever the higher
ones are non-zero the first has already collapsed to about 5% of its value.
There is no window in between. It is not a tuning problem — with the prior off
Eq. (14)'s data term *prefers* the collapsed calibration (cost 159 against 265
on TUM-VI), which is the `(n+3)^2 - 1` free parameters against `7 + n` degrees
of freedom.

## Where to start

* **[AGENTS.md](AGENTS.md)** — the repository map: what lives where, which
  library depends on what, which scorer produced which number, and the
  conventions that fail silently rather than erroring.
* **[docs/USAGE.md](docs/USAGE.md)** — build it, refine a scene, run the arms,
  run RDA, and what each evaluation script measures.
* **[docs/INTEGRATION.md](docs/INTEGRATION.md)** — what to lift into your own
  codebase: which files, which COLMAP headers they need, the one function call
  you probably want, and the conventions that fail silently if you get them
  wrong.

## The short version of the pitfalls

Each of these silently produces a plausible wrong answer rather than an error:

* The gravity field has a global 2-DoF **gauge** that the geometry cannot see.
  Judge pose, or judge gravity's *shape* with the gauge removed in the **world**
  frame.
* COLMAP has **no division camera model**, so our calibration must be fitted
  onto one of its models. Into `SIMPLE_RADIAL` that fit costs 48 px.
* Replacing a camera invalidates the stored **inlier sets** — they were verified
  under the camera present during matching. Re-verify.
* Eq. (14)'s distortion prior belongs **inside** the sum over pairs. Once per
  camera instead is ~8000x weaker on a 4000-pair scene.
* Distortion coefficients that Eq. (14) starts at **exactly zero** sit on a
  stationary point and never move. Start them at `--init_xi` (default `1e-6`).
* A scene may carry **more than one camera** — ETH3D reaches 76 — so scoring
  must map image to camera rather than taking the first.
* Ceres is **nondeterministic** above one thread, and the worst affected pair
  can move tens of degrees.

## License

MIT — see [LICENSE](LICENSE). Use it for anything, including commercially; the
only condition is that the copyright notice travels with it.

This does not relicense the dependencies: COLMAP, Ceres and PoseLib are
BSD-licensed and Eigen is MPL2, all of which are compatible, but they keep
their own terms.

## Citing

This repository implements two papers. If you use the radial distortion
averaging part, please cite RDA as well.

```bibtex
@inproceedings{sinitsyn2027joint,
  author    = {Sinitsyn, Daniil and Solonets, Sergei and Cremers, Daniel},
  title     = {Joint Global Camera Calibration and Gravity Refinement from
               Learned Priors},
  booktitle = {Fourteenth International Conference on 3D Vision},
  year      = {2027}
}

@inproceedings{solonets2026global,
  author    = {Solonets, Sergei and Sinitsyn, Daniil and Cremers, Daniel},
  title     = {Global Focal and Radial Distortion Averaging from Radial
               Fundamental Matrices for Robust Self-Calibration},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision
               (WACV)},
  pages     = {4777--4786},
  year      = {2026}
}
```
