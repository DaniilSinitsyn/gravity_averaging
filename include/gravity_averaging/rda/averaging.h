#pragma once
// Global focal and radial distortion averaging, Eq. (14) of RDA.
//
//   min_{f, xi}  sum_pairs D_E( E_ij )  +  lambda * sum_cams ||xi - xi*||^2
//
// with E_ij = K(f_i)^T Delta^dag(xi_i) Fr_ij Delta^dag(xi_j)^T K(f_j).
//
// PRIOR TARGET.  The literal reading penalises each pair toward its OWN xi*,
// whose L2 optimum is the ARITHMETIC MEAN of the per-pair estimates.  On real
// data those estimates have heavy tails, so the mean sits well off the median
// and the solution follows it: measured on one ScanNet++ scene, per-pair
// estimates had median -3.199 but mean -2.977, and that 0.22 difference cost
// 26 px (30.84 -> 4.61).  PriorTarget::kMedian (the default) penalises toward
// the per-camera MEDIAN instead, which is also what RDA specifies for the xi
// initialisation.  kPerPair reproduces the literal reading.
#include "gravity_averaging/rda/radial_model.h"

#include <vector>

namespace gravity_averaging::rda {

struct Pair {
  int cam_i = 0;
  int cam_j = 0;
  Mat Fr;        // (n+3) x (n+3)
  Vec xi_i;      // per-pair estimate feeding the prior
  Vec xi_j;
};

// Where Eq. (14)'s distortion penalty pulls. Both targets are applied ONCE PER
// PAIR-SIDE, which is how Eq. (14) is written -- the penalty sits inside the
// sum over pairs:
//
//     sum_pairs [ D_E(E_ij) + lambda ( (xi_i - xi*)^2 + (xi_j - xi*)^2 ) ]
//
// Applying it once per CAMERA instead looks like the same regulariser and is
// not: it divides the prior's weight by twice the number of pairs, which on a
// 4000-pair scene is a factor of 8000. The data term then wins and drags the
// coefficient off the per-pair estimates -- measured on a fisheye scene as
// xi collapsing from the per-pair median -2.17 to -0.065.
enum class PriorTarget { kMedian, kPerPair };

struct AveragingOptions {
  double lambda = 0.1;         // prior weight
  PriorTarget prior = PriorTarget::kMedian;
  double focal_lower = 1e-3;   // in normalised units (image diagonal = 1)
  double focal_upper = 4.0;
  double xi_bound = 12.0;      // a hard +-3 silently clamps strong fisheyes
  int max_iterations = 200;
  bool verbose = false;
};

struct AveragingResult {
  Vec focals;                  // one per camera, normalised units
  Mat coeffs;                  // num_cameras x n
  double final_cost = 0.0;
  bool converged = false;
  // A parameter sitting on its box constraint is a diverged fit that Ceres
  // still calls converged, which is how a meaningless focal (the bound times
  // the image scale) can look like a result. Callers should surface this.
  int num_at_bound = 0;
  std::vector<int> cameras_at_bound;
};

// num_coeffs is n. coeff_init empty uses the paper's xi initialisation, the
// per-camera median of the per-pair estimates.
//
// FOCAL INIT. RDA starts the focal at HALF THE IMAGE DIAGONAL. This function
// only ever sees normalised quantities, so it cannot compute that -- the
// diagonal depends on the aspect ratio, and the normalisation here is
// max(width, height). An empty focal_init therefore falls back to 0.5, which
// is half the normalisation unit, NOT half the diagonal: on a 1752x1168 image
// that is 876 px where the paper wants 1053 px. Eq. (14) is non-convex and
// does follow its initialisation, so callers should pass
//   focal_init[c] = 0.5 * hypot(width, height) / scale
// to get the published behaviour. rda_calibrate does.
AveragingResult Calibrate(const std::vector<Pair>& pairs, int num_cameras,
                          int num_coeffs,
                          const AveragingOptions& options = {},
                          const Vec& focal_init = Vec(),
                          const Mat& coeff_init = Mat());

}  // namespace gravity_averaging::rda
