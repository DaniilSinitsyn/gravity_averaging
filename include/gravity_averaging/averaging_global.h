// Gravity averaging: denoise per-image gravity by robustly aggregating the
// neighbor-implied gravities through the pose-graph relative rotations.
//
// This is an alternative to GravityRefiner (Pan et al.): instead of a
// majority-vote outlier heuristic, every image's gravity is re-estimated as a
// robust (IRLS Geman-McClure) mean of {R_{i<-j} g_j} over its neighbours plus
// its own (uncertainty-weighted) prior, iterated to consensus. On accurate
// two-view geometry this drives gravity to a geometry-set floor well below the
// single-image / IMU input noise.

#pragma once

#include "colmap/geometry/pose_prior.h"
#include "colmap/scene/pose_graph.h"
#include "colmap/scene/reconstruction.h"

#include <vector>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


struct GravityAveragingOptions {
  // Number of outer consensus sweeps over all images.
  int num_outer_iterations = 5;
  // IRLS reweighting iterations inside each robust mean.
  int num_irls_iterations = 10;
  // Geman-McClure scale on the angular residual (degrees).
  double robust_scale_deg = 3.0;
  // Weight of each image's own prior gravity relative to a neighbour estimate.
  // With per-image GeoCalib uncertainty this should scale as 1/sigma^2.
  double prior_weight = 1.0;
  // Skip images with fewer than this many gravity-equipped neighbours.
  int min_num_neighbors = 1;
  // Aggregate with the robust SVD direction (dominant eigenvector of the
  // reweighted scatter matrix, sign-agnostic) instead of the robust mean.
  bool use_svd = true;
};

// Robust SVD mean direction: dominant eigenvector of the (IRLS Geman-McClure
// reweighted) scatter matrix Sum w_i v_i v_i^T. Sign-agnostic; the returned
// vector is oriented to agree with `sign_ref`.
Eigen::Vector3d RobustSVDDirection(const std::vector<Eigen::Vector3d>& vecs,
                                   const std::vector<double>& weights,
                                   const Eigen::Vector3d& sign_ref,
                                   int num_iters,
                                   double scale_rad);

// Refine (denoise) the gravity stored in pose_priors using relative rotations
// from the pose graph. Modifies pose_priors in place.
void RunGravityAveraging(const GravityAveragingOptions& options,
                         const PoseGraph& pose_graph,
                         const Reconstruction& reconstruction,
                         std::vector<PosePrior>& pose_priors);

}  // namespace gravity_averaging
