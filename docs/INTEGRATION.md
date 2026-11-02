# Taking this into your own codebase

Two ways in, depending on how much you want.

## 1. Keep your pipeline, call ours as a library

Our estimator does **not** depend on COLMAP's camera models. It works in
normalised bearing rays with its own polynomial-division model, so the only
COLMAP it needs is utility code (logging, threading, a robust fundamental
matrix, a manifold). The files, in dependency order:

```
include/gravity_averaging/cost_functions/polynomial_division_model.h   58 lines
include/gravity_averaging/cost_functions/gravity_aligned_sampson.h    747
include/gravity_averaging/cost_functions/analytic_gravity_sampson.h   246
include/gravity_averaging/sampson.h            + src/gravity/sampson.cc
include/gravity_averaging/averaging_global.h   + src/gravity/averaging_global.cc
```

They need, from COLMAP: `math/math.h`, `util/logging.h`, `util/threading.h`,
`estimators/cost_functions/{manifold,sampson_error,utils}.h`,
`estimators/fundamental_matrix_degensac.h`, and — only for
`averaging_global` — `scene/{pose_graph,reconstruction}.h` and
`geometry/pose_prior.h`. Plus Eigen, Ceres and PoseLib.

Everything lives in `namespace gravity_averaging` with a `using namespace
colmap` inside, so it drops into a COLMAP-based project without colliding.

### The one call you probably want

```cpp
#include "gravity_averaging/sampson.h"

gravity_averaging::GravitySampsonOptions options;
options.pipeline = 1;          // 2 = projective middle + Hartley focal
options.shared_calib = true;   // one physical camera
options.num_threads = 1;       // 1 = bit-reproducible

auto [gravity, calib, inlier_frac, pair_nodes, pair_yaw, pair_t] =
    gravity_averaging::RunGravityCalibSampsonPipeline(
        node_i, node_j,      // pair endpoints, indices into the node list
        pix1, pix2,          // (M_p x 2) PIXEL correspondences per pair
        calib0,              // (N x K) [focal/scale, cx, cy, poly_1..]
        center_scale,        // (N x 3) (cx, cy, scale = max(w, h))
        gravity_prior,       // (N x 3) COLMAP-down
        options,
        prior_sigmas);       // (N) radians; EMPTY to use options.prior_weight
```

`calib` comes back in the same layout as `calib0`; the per-pair pose is
gravity-aligned, so `R_ij = U(g_j)^T Ry(yaw) U(g_i)` and `t_ij = U(g_j)^T t`
with `U = AlignVectorToY`.

Gravity-only (`RunGravitySampsonPipeline`) takes rays instead of pixels. They
must be **unnormalised** `[x, y, 1]`, and each Jacobian row the row-major 3x2
`d(ray)/d(pixel)` of that same map — so its third row is zero for a pinhole.
Mismatching the two is silent: the solve converges and the gravity simply does
not improve.

## 2. Use the CLI and keep everything in the database

`gravity_averaging_refine` reads a COLMAP database and writes back the refined
camera, gravity and relative poses, so any COLMAP/GLOMAP command downstream
consumes them. See `docs/USAGE.md`. Three flags matter more than they look:

* `--export_camera_model` — COLMAP has no division model, so our calibration
  has to be fitted onto one of its models. The fit's RMS is logged: on a
  1752x1168 fisheye it is 48 px into `SIMPLE_RADIAL`, 22 px into `OPENCV` and
  0.0003 px into `OPENCV_FISHEYE`. Pick the wrong model and the calibration is
  destroyed before the mapper starts.
* `--reverify` — the stored inlier sets and E/F were computed under whatever
  camera was in the database during *matching*. Replace the camera without
  re-verifying and the mapper consumes geometry for a camera that is no longer
  there.
* `--output_database_path` — refine a copy, keep the input for other arms.

## Things that will bite you

* **The gauge.** The global 2-DoF tilt of the gravity field is invisible to the
  geometry and is pinned only by the prior. Judge gravity by its *shape* (gauge
  removed) or judge pose instead. Removing the gauge needs the **world** frame:
  it acts as `g_i -> R_wc[i] S R_wc[i]^T g_i`, so one camera-frame rotation
  does not remove it once the cameras span much orientation.
* **Prior weight.** Per-image GeoCalib sigmas (often 5-10 degrees) are too weak
  to hold that gauge against millions of Sampson residuals; the solve trades
  gauge for shape. A tighter shared sigma (around 0.5 degrees) holds it, while
  0.05 over-binds.
* **Threads.** Ceres reduces residuals in completion order, so a run differs
  from itself unless `num_threads = 1`.
* **Pipeline choice is per scene.** Pipeline 1 trusts the prior focal.
  Where that focal is far off (fiord: GeoCalib 1781 px against a GT of 996),
  pipeline 1 cannot recover and pipeline 2 must be used.
