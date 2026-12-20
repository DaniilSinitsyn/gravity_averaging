// Gravity-aligned two-view Sampson pipeline (Stages 1 & 3 of gravity averaging).
//
//  Stage 1: per-pair gravity-aligned relative pose. Bearing rays are pre-aligned
//    by the prior gravity so the relative rotation is a single yaw about +Y;
//    estimated by upright-3pt LO-RANSAC (PoseLib) and refined by Sampson error.
//  Stage 3: one global joint system. Shared per-image gravity (as a singularity-
//    free 2-DoF correction) and per-pair (yaw, t) are optimized against the
//    Sampson error over all inlier correspondences, plus an uncertainty-weighted
//    prior anchoring gravity to its single-image (e.g. GeoCalib) estimate.

#pragma once

#include <Eigen/Core>

#include <tuple>
#include <utility>
#include <vector>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


struct GravitySampsonOptions {
  // THREE separate Sampson thresholds (pixels), per the identifiability of the
  // stage using them (RANSAC needs slack to gather enough support on low-parallax
  // pairs; the global refinement then tightens to reject the loose matches):
  //   ransac_thresh        - RANSAC hypothesis scoring + pairwise inlier set
  //                          (HIGHEST; PRaDA uses ~6-7 px)
  //   inlier_thresh_first  - global-stage FIRST inlier reselection (loose)
  //   inlier_thresh_final  - global-stage LATER inlier reselections (tight);
  //                          annealed geometrically first->final across steps.
  double ransac_thresh = 6.0;
  double inlier_thresh_first = 4.0;
  double inlier_thresh_final = 1.5;
  int ransac_min_iters = 200;
  int ransac_max_iters = 2000;
  double ransac_confidence = 0.9999;
  int min_inliers = 20;
  // LO-RANSAC iterations: refit (yaw,t) on the consensus set, re-select the
  // consensus set under the refined model, repeat. 1 = the old behaviour
  // (single polish, inliers never re-selected).
  int lo_iters = 3;
  // Skip stage 7 (componentwise essential averaging). OLD had no such stage;
  // this makes it ablatable without deleting code.
  bool skip_stage7 = false;
  // Gravity-free 7/8pt fundamental pre-filter for outlier rejection before
  // the gravity-conditioned upright-3pt RANSAC (see gravity_sampson.cc).
  bool prefilter_fundamental = false;
  // Pre-filter inlier threshold in PIXELS (converted per pair with the current
  // focal). COLMAP's own two-view verification uses ~4px on raw pixels; ours
  // runs on correctly undistorted rays, so it should tolerate a STRICTER
  // value, not a looser one.
  double prefilter_thresh_px = 2.0;
  // Robust Cauchy scale (pixels).
  double cauchy_scale = 1.0;
  int max_solver_iters = 100;
  // Prior anchoring weight (per image) = 1 / sigma_prior^2 with sigma in
  // RADIANS (the prior residual is chordal ~ angle). This is not a tuning
  // knob: the global 2-DoF tilt gauge of the joint Sampson system is
  // unobservable from geometry and is pinned ONLY by this term, so it must
  // carry the true prior information. Default corresponds to sigma = 1 deg.
  double prior_weight = 3283.0;
  int random_seed = 0;
  // Threads for Ceres and for the per-pair stages.
  //
  // Ceres reduces residuals in thread-completion order, so with more than one
  // thread a run differs from itself in the last bits, and a RANSAC decision
  // can tip on that: measured by running this pipeline twice on one 544-image
  // scene, 0.034 deg median gravity and up to 12 deg on the worst single
  // pair's translation direction. num_threads = 1 is bit-reproducible
  // (verified: two runs identical to the last bit in focal, principal point,
  // gravity, coefficients and inlier fraction).
  //
  // -1 uses every hardware thread, both in Ceres and in the per-pair pools
  // (Ceres used to be pinned at 8). Anything positive sets both.
  int num_threads = -1;
  // Global stage rounds with geometrically annealed (threshold, Cauchy scale):
  // round r uses factor loose_factor^((R-1-r)/(R-1)), ending at 1. Early
  // rounds must admit residuals inflated by prior-gravity error
  // (~ focal * tan(prior error)); the final round re-selects tight.
  // With the SVD stage weighted correctly the Stage-3 init is near-truth, so
  // only mild annealing is needed; large factors re-admit coherent
  // per-correspondence outliers (periodic structures) that Stage-1/general-E
  // RANSAC correctly rejected.
  int global_rounds = 3;
  double loose_factor = 5.0;
  // Rotation noise of the general-E estimates (degrees); sets the neighbor
  // weight in the SVD stage: w_neighbor = 1/(sigma_prior^2 + sigma_gen^2).
  double general_rot_sigma_deg = 1.0;
  // Pair-level outlier gates (run after Stage 1):
  //  A) drop pairs with Stage-1 inlier ratio below this;
  double min_inlier_ratio = 0.3;
  //  B) drop pairs whose gravity-independent (general 5pt E) relative rotation
  //     violates gravity transport: angle(R_gen g_i, g_j) >
  //     max(pair_gate_factor * sqrt(2) / sqrt(prior_weight), 3 deg).
  //     Catches coherent wrong pairs (e.g. symmetric facades) that are
  //     self-consistent but geometrically wrong. The general-E rotations also
  //     feed the SVD aggregation (upright rotations carry no gravity signal).
  double pair_gate_factor = 3.0;
  int general_ransac_iters = 300;
  // Cap on correspondences used per pair (deterministic stride subsample at
  // pipeline input; 0 = no cap). ~200-300 is plenty for pose/gravity/calib and
  // cuts preprocessing several-fold on dense matches.
  // Compute the Laplace posterior (per-image gravity uncertainty, radians) via
  // ceres::Covariance on the final global problem. Adds cost (dense SVD) — only
  // enable when the output sigma is needed.
  bool compute_covariance = false;
  // Joint calibration (PRaDA-style polynomial division model) priors:
  // relative sigma on the focal parameter and absolute sigma on the
  // distortion coefficients (scale-normalized units).
  double focal_prior_rel_sigma = 0.2;
  double dist_prior_sigma = 0.05;
  // Progressive identifiability by image count (distortion < focal < center):
  // with few images focal/PP are not identifiable from epipolar geometry, so the
  // caller disables them below per-parameter min-image thresholds. focal off ->
  // keep the GeoCalib focal; center off -> keep the image center.
  bool optimize_focal = true;
  bool optimize_center = true;
  // ONE calibration shared by all images (PRaDA same_camera). Use when the DB
  // has a single physical camera: per-image calibs leave weakly-connected
  // images' focal/PP unconstrained (runaway PP outliers).
  // LEGACY: only consulted when camera_group is empty. Prefer camera_group,
  // which expresses both modes and the per-physical-camera one in between.
  bool shared_calib = false;
  // Per-image calibration grouping: camera_group[n] is the index of the
  // calibration BLOCK that image n uses. Images from the same physical camera
  // must share a group. Empty = legacy behaviour (shared_calib ? one block for
  // all : one block per image), kept bit-identical for reproducibility.
  //   one physical camera : {0,0,0,...}       == shared_calib=true
  //   one camera per image: {0,1,2,...}       == shared_calib=false
  //   a 2-camera rig      : {0,1,0,1,...}     <- NEW, previously unrepresentable
  // Rationale (#22): a rig such as fiord was being fitted with ONE model across
  // two physically different lenses, while lamar/phototourism fell back to one
  // model per image. Neither is "one model per physical camera".
  std::vector<int> camera_group;
  // Pipeline variant for the joint gravity+calib solve:
  //  1 = metric pipeline A (gravity-aligned E throughout, staged descent)
  //  2 = pipeline B (projective middle: per-pair FREE F + distortion with
  //      focal as gauge, global F+distortion, Hartley median focal, metric
  //      restore, staged refinement). Requires shared_calib.
  int pipeline = 1;
  // Use the analytic gravity-Sampson path (EvaluationCallback + per-pair cache +
  // analytic SizedCostFunction) instead of the per-correspondence autodiff
  // functor. Bit-identical residual/Jacobian, but E and dE/d(g,yaw,t) are
  // computed ONCE per pair per iteration instead of per correspondence. Set
  // false to fall back to the (verified-equivalent) autodiff path.
  bool use_analytic_sampson = true;
  // Linear solver for the global solves (projective step 5 and the staged
  // Sampson): 0=SPARSE_NORMAL_CHOLESKY, 1=ITERATIVE_SCHUR, 2=CGNR,
  // 3=SPARSE_SCHUR. Both problems have many small per-pair blocks (F, or the
  // merged (yaw, t)) and few shared ones (gravity, calib), so Schur eliminates
  // the per-pair blocks and factors only the shared system. Schur in the
  // staged Sampson needs use_analytic_sampson (merged pose block); otherwise
  // it falls back to SPARSE_NORMAL_CHOLESKY. Step 5 honours 0 and 3 only.
  // Measured on a 544-image ScanNet++ scene, Schur costs 0.23-0.37 s per
  // iteration against 0.08-0.19 s for the normal Cholesky, so 0 stays default.
  int linear_solver = 0;
  // Run the pairwise Hartley focal init (degensac F + Hartley extraction).
  // Disable when the caller supplies a full external calibration init (e.g.
  // PRaDA's pairwise result via the driver) that must not be overwritten.
  // Minimum number of successful per-pair Hartley focal extractions before the
  // step-6 median is trusted. Below this we keep the GeoCalib focal, which is
  // N-independent. Guards the low-N regime (see gravity_sampson.cc step 6).
  int min_focal_extractions = 50;
  bool use_hartley_init = true;
  // Principal-point prior sigma as a fraction of the camera scale (max(w,h)).
  // Real PP offsets are ~1-2% of the image; 0.03 (~23 px at 752) reins in the
  // weak-geometry PP runaway (outlier draws) without blocking genuine offsets.
  double center_prior_rel = 0.03;
  // Stage 2 (SVD aggregation) between Stage 1 and Stage 3.
  int svd_outer_iters = 5;
  int svd_irls_iters = 8;
  double svd_scale_deg = 2.0;
  // Bayesian priors (docs/bayesian_gravity.md). When prior_W (per-node 2x2
  // whitening = chol(Sigma^{-1})) is supplied, the anisotropic tangent-space
  // prior replaces the isotropic one. model_shared_bias adds a single global
  // 2-DoF world-tilt bias beta (needs per-node bias maps bias_A); bias_sigma_rad
  // is its weak Gaussian prior std (radians).
  bool model_shared_bias = false;
  double bias_sigma_rad = 0.2618;  // 15 deg
  // Pipeline B steps 6-7 "F<->E consistency" focal rescale. On scenes where the
  // gravity prior is meaningless (class C: mip360, phototourism), the
  // gravity-aligned essential E is garbage, so the derived scale s corrupts a
  // near-perfect GeoCalib focal init. The driver runs a gravity-FREE acceptance
  // test (tools/validate_focal_rescale.py) and sets this false to skip the
  // rescale when it would degrade the essential consistency of the db F.
  bool apply_focal_consistency = true;
};

// Calibrated bearing-ray correspondences for one image pair, with the camera
// unprojection Jacobians J = d(ray)/d(pixel) (3x2) for the Sampson denominator.
struct PairObservation {
  int node_i = -1;
  int node_j = -1;
  std::vector<Eigen::Vector3d> rays1;                  // camera i frame (unit)
  std::vector<Eigen::Vector3d> rays2;                  // camera j frame (unit)
  std::vector<Eigen::Matrix<double, 3, 2>> J1, J2;     // d(ray)/d(pixel)
};

struct PairPose {
  double yaw = 0.0;
  Eigen::Vector3d t = Eigen::Vector3d::UnitX();
  std::vector<int> inliers;
  bool success = false;
};

// Stage 1: gravity-aligned relative pose for a single pair. U0_i / U0_j align
// the prior gravities to +Y (see AlignVectorToY).
PairPose EstimateGravityAlignedRelativePose(const PairObservation& obs,
                                            const Eigen::Matrix3d& U0_i,
                                            const Eigen::Matrix3d& U0_j,
                                            const GravitySampsonOptions& options);

// Per-node prior uncertainties `prior_sigmas` (RADIANS, e.g. GeoCalib
// gravity_uncertainty) drive per-image prior weights (w_i = 1/sigma_i^2), the
// adaptive pair gate, and the SVD weights; pass an EMPTY vector to fall back
// to the global options.prior_weight.

// Stage 3: global joint Sampson optimization. `gravity` holds the per-node prior
// gravity on input and the refined gravity on output. `poses` are the Stage-1
// initial per-pair poses (must align with `pairs`).
// `sigma_out` (if non-null and options.compute_covariance) receives the
// per-node posterior gravity sigma in radians (-1 where unavailable).
void RunGlobalGravitySampson(const std::vector<PairObservation>& pairs,
                             const std::vector<PairPose>& poses,
                             std::vector<Eigen::Vector3d>& gravity,
                             const GravitySampsonOptions& options,
                             const Eigen::VectorXd& prior_sigmas,
                             Eigen::VectorXd* sigma_out = nullptr,
                             const std::vector<Eigen::Matrix2d>& prior_W = {},
                             const std::vector<Eigen::Matrix2d>& bias_A = {},
                             const std::vector<int>& anchor_nodes = {},
                             Eigen::Vector2d* beta_out = nullptr,
                             Eigen::MatrixX3d* cov_out = nullptr);

// Bayesian variant of RunGravitySampsonPipeline. prior_W (N x 4, row-major 2x2
// whitening chol(Sigma^{-1})) replaces the scalar prior; if options
// .model_shared_bias, bias_A (N x 4, row-major 2x2) gives the per-image bias
// maps and anchor_nodes lists images whose gravity_prior is trusted GT (held
// fixed to pin the gauge). Returns (gravity N x 3, sigma N, beta 2, cov N x 3
// [c11,c22,c12] tangent posterior; -1 rows if compute_covariance is off).
std::tuple<Eigen::MatrixX3d, Eigen::VectorXd, Eigen::Vector2d, Eigen::MatrixX3d>
RunBayesianGravitySampsonPipeline(
    const std::vector<int>& node_i,
    const std::vector<int>& node_j,
    const std::vector<Eigen::MatrixX3d>& rays1,
    const std::vector<Eigen::MatrixX3d>& rays2,
    const std::vector<Eigen::MatrixXd>& jac1,
    const std::vector<Eigen::MatrixXd>& jac2,
    const Eigen::MatrixX3d& gravity_prior,
    const Eigen::MatrixX4d& prior_W,
    const Eigen::MatrixX4d& bias_A,
    const std::vector<int>& anchor_nodes,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas);

// Stages 1+2 shared by both pipelines: upright Stage-1 poses (parallel),
// pair gates (inlier ratio + general-E gravity transport), SVD aggregation
// (updates `gravity` in place), and re-expression of the poses under the
// updated gravity alignments.
void RunPairwiseGravityStages(const std::vector<PairObservation>& pairs,
                              std::vector<Eigen::Vector3d>& gravity,
                              const GravitySampsonOptions& options,
                              std::vector<PairPose>* poses,
                              const Eigen::VectorXd& prior_sigmas);

// Joint gravity + calibration pipeline (the PRaDA combination): per-image
// polynomial-division calibration calib0 (N x K rows = [focal, c1..c_{K-1}],
// scale-normalized; K in {2..5}) is optimized in the global stage together
// with gravity and the pairwise poses. pix{1,2}[p] are (M_p x 2) PIXEL
// correspondences; center_scale is (N x 3) rows = (cx, cy, scale). Returns
// (refined gravity N x 3, refined calib N x K, final Sampson-inlier fraction —
// a no-GT calibration-quality score for the driver's focal-init sweep).
// Also returns the final per-pair optimized relative poses (successful pairs
// only): pair_nodes (P x 2 = node_i,node_j), pair_yaw (P), pair_t (P x 3), all
// in the gravity-ALIGNED frame -> R_ij = Uj^T Ry(yaw) Ui, t_ij = Uj^T t.
std::tuple<Eigen::MatrixX3d, Eigen::MatrixXd, double, Eigen::MatrixXi,
           Eigen::VectorXd, Eigen::MatrixX3d>
RunGravityCalibSampsonPipeline(
    const std::vector<int>& node_i,
    const std::vector<int>& node_j,
    const std::vector<Eigen::MatrixX2d>& pix1,
    const std::vector<Eigen::MatrixX2d>& pix2,
    const Eigen::MatrixXd& calib0,
    const Eigen::MatrixX3d& center_scale,
    const Eigen::MatrixX3d& gravity_prior,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas);

// Convenience wrapper (Stage 1 -> SVD -> Stage 3). Each rays{1,2}[p] is (M_p x 3)
// calibrated bearing rays; jac{1,2}[p] is (M_p x 6), each row the row-major 3x2
// camera Jacobian d(ray)/d(pixel). gravity_prior is (N x 3). Returns refined
// per-node gravity (N x 3).
// Returns (refined gravity N x 3, per-node posterior sigma N [radians, -1 if
// options.compute_covariance is false]).
std::pair<Eigen::MatrixX3d, Eigen::VectorXd> RunGravitySampsonPipeline(
    const std::vector<int>& node_i,
    const std::vector<int>& node_j,
    const std::vector<Eigen::MatrixX3d>& rays1,
    const std::vector<Eigen::MatrixX3d>& rays2,
    const std::vector<Eigen::MatrixXd>& jac1,
    const std::vector<Eigen::MatrixXd>& jac2,
    const Eigen::MatrixX3d& gravity_prior,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas);

}  // namespace gravity_averaging
