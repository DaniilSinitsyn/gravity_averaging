#pragma once
// Per-pair radial fundamental matrix estimation -- the input to Eq. (14).
//
// RDA estimates Fr with the 9-point algorithm (Fitzgibbon, CVPR 2001) under a
// shared division coefficient, inside LO-RANSAC, followed by non-linear
// refinement. PoseLib implements exactly that
// (poselib::estimate_shared_rd_fundamental), and COLMAP already vendors
// PoseLib, so we call it instead of re-deriving the solver: on one ScanNet++
// scene a hand-rolled MSAC left 30% of the pairs with a biased coefficient,
// while this estimator returns xi to +-0.02 from a single pair.
//
// UNITS.  PoseLib works in centred pixels and returns the division parameter k
// of the model u = [x, y, 1 + k r_px^2]. Our normalised coefficient (image
// scale = 1) is xi = k * scale^2. Conversion is done here so that callers only
// ever see normalised units; `scale` is the same max(w, h) used everywhere
// else in this project.
//
// ONE ESTIMATOR, ALWAYS n = 1. RDA's minimal solver estimates a single shared
// division coefficient, and that is the whole per-pair stage: the AVERAGING is
// what carries n coefficients. There is no per-pair solver for n > 1 in this
// codebase and none is wanted -- a larger n changes Eq. (14), not the
// initialisation.
//
#include "gravity_averaging/rda/radial_model.h"

#include <vector>

namespace gravity_averaging::rda {

struct EstimatorOptions {
  double max_epipolar_error_px = 3.0;  // RANSAC threshold, pixels
  int max_iterations = 10000;
  int min_iterations = 100;
  double success_prob = 0.9999;
  int seed = 0;

};

struct PairEstimate {
  Mat Fr;                // (n+3) x (n+3), normalised units
  Mat3 F;                // the 3x3 block, normalised units
  double xi = 0.0;       // coeffs[0], kept for the n = 1 callers
  Vec coeffs;            // all n coefficients, normalised units
  int num_inliers = 0;
  double inlier_ratio = 0.0;
  bool success = false;
  std::vector<char> inlier_mask;
};

// x1 / x2 are [N,2] in CENTRED pixels (principal point already subtracted --
// RDA assumes the principal point at the image centre). `scale` is the
// normalisation used by the rest of the pipeline, typically max(width, height).
PairEstimate EstimateRadialFundamental(const Eigen::Ref<const Mat>& x1,
                                       const Eigen::Ref<const Mat>& x2,
                                       double scale, int num_coeffs,
                                       const EstimatorOptions& options = {});



}  // namespace gravity_averaging::rda
