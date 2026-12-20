#include "gravity_averaging/sampson.h"

#include "gravity_averaging/cost_functions/analytic_gravity_sampson.h"
#include "gravity_averaging/cost_functions/gravity_aligned_sampson.h"
#include "colmap/estimators/fundamental_matrix_degensac.h"
#include "colmap/estimators/cost_functions/manifold.h"
#include "gravity_averaging/averaging_global.h"
#include "colmap/math/math.h"
#include "colmap/util/logging.h"
#include "colmap/util/threading.h"

#include <cstdlib>
#include <thread>
#include <algorithm>
#include <limits>
#include <sstream>
#include <cmath>
#include <memory>
#include <random>

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCore>
#include <PoseLib/solvers/relpose_5pt.h>
#include <ceres/covariance.h>
#include <PoseLib/robust.h>
#include <PoseLib/solvers/relpose_upright_3pt.h>
#include <ceres/ceres.h>

#include <optional>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// Ceres cannot take -1, so -1 maps to every hardware thread, the same as the
// per-pair ThreadPool's own kMaxNumThreads (which it is passed straight to).
namespace {
inline int CeresThreads(int num_threads) {
  if (num_threads > 0) return num_threads;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  return hw > 0 ? hw : 1;
}
}  // namespace

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)

namespace {

using Mat32 = Eigen::Matrix<double, 3, 2>;

Eigen::Matrix3d CrossMatrix(const Eigen::Vector3d& t) {
  Eigen::Matrix3d tx;
  tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
  return tx;
}

// Hartley 1993 focal extraction from a fundamental matrix — verbatim port of
// PRaDA's solvers/FocalEstimator.{hpp,cpp} (Sinitsyn 2024). Convention: F acts
// on CENTERED, scale-normalized pixels, pixelA^T F pixelB = 0, with the
// per-camera calibration diag(1,1,f) (focal in the ray z — identical to the
// polynomial-division ray [x, y, f + poly]). Returns (focalA, focalB) in the
// same normalized units, or nullopt (principal rays intersecting / negative
// focal^2 — expected on forward-motion pairs; callers aggregate the survivors).
std::optional<std::pair<double, double>> HartleyFocalFromF(
    const Eigen::Matrix3d& FBtoA) {
  if (std::fabs(FBtoA(2, 2) / FBtoA.norm()) < 1e-10) {
    return std::nullopt;  // principal rays intersect
  }
  auto epipole = [](const Eigen::Matrix3d& F) -> Eigen::Vector3d {
    return F.jacobiSvd(Eigen::ComputeFullV).matrixV().col(2);
  };
  auto epipole_rotation = [](const Eigen::Vector3d& e) -> Eigen::Matrix3d {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    if (std::fabs(e(1)) < 1e-10) return R;
    const double a = e.head<2>().norm();
    const double ca = e(0) / a;
    const double sa = -e(1) / a;
    R << ca, -sa, 0, sa, ca, 0, 0, 0, 1;
    return R;
  };
  auto evaluate_k = [](const Eigen::Matrix3d& F, const Eigen::Vector3d& e,
                       double* k) -> bool {
    double v = -F(0, 0) * F(1, 0) * e(0) * e(0);
    v /= (F(0, 0) * F(1, 0) * e(2) * e(2) + F(0, 1) * F(1, 1));
    if (v < 0) return false;
    *k = std::sqrt(v);
    return true;
  };
  Eigen::Vector3d eB = epipole(FBtoA);
  Eigen::Vector3d eA = epipole(FBtoA.transpose());
  const Eigen::Matrix3d RB = epipole_rotation(eB);
  const Eigen::Matrix3d RA = epipole_rotation(eA);
  eA = RA * eA;
  eB = RB * eB;
  Eigen::Matrix3d F = RA * FBtoA * RB.transpose();
  Eigen::Matrix3d E_B = Eigen::Matrix3d::Identity();
  E_B(0, 0) = 1 / eB(2);
  E_B(2, 2) = -1 / eB(0);
  Eigen::Matrix3d E_A = Eigen::Matrix3d::Identity();
  E_A(0, 0) = 1 / eA(2);
  E_A(2, 2) = -1 / eA(0);
  F = E_A * F * E_B;
  double focalA = -1, focalB = -1;
  if (!evaluate_k(F, eB, &focalB)) return std::nullopt;
  if (!evaluate_k(F.transpose(), eA, &focalA)) return std::nullopt;
  return std::make_pair(focalA, focalB);
}

// Per-node prior sigma (radians): the calibrated per-image uncertainty when
// provided (clamped to a sane range), else the global fallback.
double NodePriorSigma(const Eigen::VectorXd& sigmas,
                      int n,
                      const GravitySampsonOptions& options) {
  if (sigmas.size() == 0) return 1.0 / std::sqrt(options.prior_weight);
  return std::clamp(sigmas[n], 1e-4, 0.5);
}

// Gravity-independent relative rotation (cam_j from cam_i) via general 5pt
// essential-matrix RANSAC, scored with the camera-aware Sampson error. Used
// for the pair-level gravity-transport gate and for the SVD aggregation.
std::optional<Eigen::Matrix3d> EstimateGeneralRotation(
    const PairObservation& obs, const GravitySampsonOptions& options) {
  const int num = static_cast<int>(obs.rays1.size());
  if (num < 5) return std::nullopt;
  std::vector<Eigen::Vector3d> u1(num), u2(num);
  for (int k = 0; k < num; ++k) {
    u1[k] = obs.rays1[k].normalized();
    u2[k] = obs.rays2[k].normalized();
  }
  std::mt19937 rng(options.random_seed + 1);
  std::uniform_int_distribution<int> uni(0, num - 1);
  int best_num = 0;
  Eigen::Matrix3d best_R;
  for (int it = 0; it < options.general_ransac_iters; ++it) {
    int idx[5];
    bool distinct = true;
    for (int s = 0; s < 5; ++s) {
      idx[s] = uni(rng);
      for (int r = 0; r < s; ++r) distinct &= (idx[s] != idx[r]);
    }
    if (!distinct) continue;
    std::vector<Eigen::Vector3d> x1(5), x2(5);
    for (int s = 0; s < 5; ++s) {
      x1[s] = u1[idx[s]];
      x2[s] = u2[idx[s]];
    }
    poselib::CameraPoseVector poses;
    poselib::relpose_5pt(x1, x2, &poses);
    for (const auto& pose : poses) {
      const Eigen::Matrix3d R = pose.R();
      const Eigen::Matrix3d E = CrossMatrix(pose.t.normalized()) * R;
      int inl = 0;
      for (int k = 0; k < num; ++k) {
        if (std::abs(SampsonErrorJac<double>(E, obs.rays1[k], obs.rays2[k],
                                             obs.J1[k], obs.J2[k])) <
            options.ransac_thresh)
          ++inl;
      }
      if (inl > best_num) {
        best_num = inl;
        best_R = R;
      }
    }
  }
  if (best_num < options.min_inliers) return std::nullopt;
  return best_R;
}

// Anchors a full gravity vector to the prior with weight w (residual on S^2).
struct GravityPriorCostFunctor {
  GravityPriorCostFunctor(const Eigen::Vector3d& prior, double weight)
      : prior_(prior), sqrt_w_(std::sqrt(weight)) {}
  template <typename T>
  bool operator()(const T* const g, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gn =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g).normalized();
    residuals[0] = T(sqrt_w_) * (gn[0] - T(prior_[0]));
    residuals[1] = T(sqrt_w_) * (gn[1] - T(prior_[1]));
    residuals[2] = T(sqrt_w_) * (gn[2] - T(prior_[2]));
    return true;
  }
  const Eigen::Vector3d prior_;
  const double sqrt_w_;
};

}  // namespace

PairPose EstimateGravityAlignedRelativePose(
    const PairObservation& obs,
    const Eigen::Matrix3d& U0_i,
    const Eigen::Matrix3d& U0_j,
    const GravitySampsonOptions& options) {
  PairPose result;
  const int num = static_cast<int>(obs.rays1.size());
  if (num < 3) return result;

  THROW_CHECK_EQ(obs.J1.size(), obs.rays1.size());
  THROW_CHECK_EQ(obs.J2.size(), obs.rays2.size());

  // Pre-align rays and their pixel Jacobians so the relative rotation is a yaw.
  // Rays stay UNNORMALIZED so they match the Jacobians (the Sampson numerator
  // and denominator must come from the same map); unit copies are made only for
  // the minimal solver, which expects unit bearing vectors.
  std::vector<Eigen::Vector3d> a1(num), a2(num);  // unnormalized, match JA/JB
  std::vector<Eigen::Vector3d> u1(num), u2(num);  // unit copies for PoseLib
  std::vector<Mat32> JA(num), JB(num);
  for (int k = 0; k < num; ++k) {
    a1[k] = U0_i * obs.rays1[k];
    a2[k] = U0_j * obs.rays2[k];
    u1[k] = a1[k].normalized();
    u2[k] = a2[k].normalized();
    JA[k] = U0_i * obs.J1[k];
    JB[k] = U0_j * obs.J2[k];
  }

    // ---- GRAVITY-FREE PRE-FILTER (7/8pt fundamental, PoseLib LO-RANSAC) ----
    // Our upright-3pt hypotheses are CONDITIONED on the GeoCalib gravity; with
    // ~2deg gravity error they are systematically biased, so true
    // correspondences score poorly and outliers become competitive. That is why
    // RAW matches cost us 14x at N=5 (28.6px vs 2.0px on COLMAP-verified) while
    // PRaDA -- whose F10 front-end is gravity-free -- tolerates them. Fixing the
    // scoring did not help (MSAC+LO: 28.6->19.8), nor did making the rays
    // consistent (camera aggregation: no change at low N). So reject outliers
    // with a model that does NOT depend on gravity, then let upright-3pt fit the
    // gravity-aligned model on the survivors. The rays are already
    // distortion-corrected by our camera model, so a plain fundamental (7/8pt)
    // is the right object -- no 9/10pt distortion solver needed.
    std::vector<int> keep_idx;
    if (options.prefilter_fundamental && num >= 16) {
      std::vector<Eigen::Vector2d> p1(num), p2(num);
      for (int k = 0; k < num; ++k) {
        p1[k] = obs.rays1[k].hnormalized();
        p2[k] = obs.rays2[k].hnormalized();
      }
      poselib::RelativePoseOptions fopt;
      // Threshold must be SCENE-INDEPENDENT. hnormalized() is x/z, so one pixel
      // is ~1/f_px: a fixed constant here means a DIFFERENT pixel tolerance per
      // scene (0.01 was ~2.9px on tumvi f=285 but ~5.1px on euroc f=512, i.e.
      // LOOSER than COLMAP's 4px on the scene where the pre-filter failed).
      // Specify it in PIXELS and convert with the current focal.
      // f_px from the ray geometry (this function does not see `calib`):
      // PolynomialDivisionMap gives ray=[x,y,z] with x=(u-cx)/scale and
      // J(0,0)=1/scale, so scale=1/J(0,0) and f_px ~ median(z)*scale.
      double sc_i = (obs.J1[0](0, 0) > 0.0) ? 1.0 / obs.J1[0](0, 0) : 1.0;
      std::vector<double> zs;
      zs.reserve(num);
      for (int k = 0; k < num; ++k) zs.push_back(std::abs(obs.rays1[k](2)));
      std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
      const double f_px = std::max(zs[zs.size() / 2] * sc_i, 1.0);
      fopt.max_error = options.prefilter_thresh_px / f_px;
      fopt.ransac.max_iterations = 1000;
      fopt.ransac.min_iterations = 100;
      Eigen::Matrix3d Fpre;
      std::vector<char> finl;
      poselib::estimate_fundamental(p1, p2, fopt, &Fpre, &finl);
      int nk = 0;
      for (int k = 0; k < num; ++k) if (finl[k]) ++nk;
      VLOG(1) << "prefilter: " << nk << "/" << num << " kept ("
              << (100.0 * nk / std::max(num, 1)) << "%), thresh "
              << options.prefilter_thresh_px << "px = " << fopt.max_error
              << " normalized, f_px=" << f_px;
      if (nk >= options.min_inliers && nk >= num / 10) {
        keep_idx.reserve(nk);
        for (int k = 0; k < num; ++k) if (finl[k]) keep_idx.push_back(k);
      }
    }

  std::mt19937 rng(options.random_seed);
  std::uniform_int_distribution<int> uni(0, num - 1);
  const double thr = options.ransac_thresh;

  int best_num = 0;
    double best_msac = std::numeric_limits<double>::max();
  Eigen::Matrix3d best_R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d best_t = Eigen::Vector3d::UnitX();
    const int nsamp = keep_idx.empty() ? num : static_cast<int>(keep_idx.size());
    auto pick = [&](int r) { return keep_idx.empty() ? r : keep_idx[r]; };
    std::uniform_int_distribution<int> uni_s(0, nsamp - 1);
  int iters = options.ransac_max_iters;
  for (int it = 0; it < iters; ++it) {
      const int r0 = uni_s(rng), r1 = uni_s(rng), r2 = uni_s(rng);
      if (r0 == r1 || r0 == r2 || r1 == r2) continue;
      const int s0 = pick(r0), s1 = pick(r1), s2 = pick(r2);
    const std::vector<Eigen::Vector3d> x1 = {u1[s0], u1[s1], u1[s2]};
      const std::vector<Eigen::Vector3d> x2 = {u2[s0], u2[s1], u2[s2]};
    poselib::CameraPoseVector poses;
    poselib::relpose_upright_3pt(x1, x2, &poses);
    for (const auto& pose : poses) {
      const Eigen::Matrix3d R = pose.R();
      const Eigen::Matrix3d E = CrossMatrix(pose.t.normalized()) * R;
        // MSAC (truncated quadratic) instead of binary inlier counting: with
        // many outliers, counting ties constantly and then picks arbitrarily,
        // while MSAC also prefers hypotheses whose inliers fit TIGHTLY.
        int inl = 0;
        double msac = 0.0;
        const double thr2 = thr * thr;
        for (int k = 0; k < num; ++k) {
          const double e = SampsonErrorJac<double>(E, a1[k], a2[k], JA[k], JB[k]);
          const double e2 = e * e;
          if (e2 < thr2) { msac += e2; ++inl; } else { msac += thr2; }
        }
        if (msac < best_msac) {
          best_msac = msac;
          best_num = inl;
        best_R = R;
        best_t = pose.t.normalized();
        const double ratio = static_cast<double>(inl) / num;
        const double denom = std::log(1.0 - std::pow(ratio, 3));
        if (denom < 0.0) {
          const int need =
              static_cast<int>(std::log(1.0 - options.ransac_confidence) /
                               denom) + 1;
          iters = std::min(options.ransac_max_iters,
                           std::max(options.ransac_min_iters, need));
        }
      }
    }
  }
  if (best_num < options.min_inliers) return result;

  const Eigen::Matrix3d bestE = CrossMatrix(best_t) * best_R;
  std::vector<int> inliers;
  inliers.reserve(best_num);
  for (int k = 0; k < num; ++k) {
    if (std::abs(SampsonErrorJac<double>(bestE, a1[k], a2[k], JA[k], JB[k])) <
        thr) {
      inliers.push_back(k);
    }
  }

    double yaw = std::atan2(best_R(0, 2), best_R(0, 0));
    Eigen::Vector3d t = best_t;
    // LOCAL OPTIMISATION (the LO in LO-RANSAC). This refit previously ran ONCE
    // on the inliers of the RAW minimal hypothesis, and the inlier set was never
    // re-selected afterwards -- so result.inliers came from the UNREFINED model
    // and the refit was fitted to that contaminated set. Harmless on
    // COLMAP-verified matches (outliers already gone), fatal on RAW matches with
    // a small pair graph: tumvi N=5 gives 28.6px raw vs 2.0px verified.
    for (int lo = 0; lo < options.lo_iters; ++lo) {
    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problem_options);
    auto loss = std::make_unique<ceres::CauchyLoss>(options.cauchy_scale);
    for (const int k : inliers) {
      problem.AddResidualBlock(
          UprightSampsonJacCostFunctor::Create(a1[k], a2[k], JA[k], JB[k]),
          loss.get(), &yaw, t.data());
    }
    SetManifold(&problem, t.data(), CreateSphereManifold<3>());
    ceres::Solver::Options solver_options;
    solver_options.max_num_iterations = options.max_solver_iters;
    solver_options.linear_solver_type = ceres::DENSE_QR;
    solver_options.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);
      if (!summary.IsSolutionUsable()) break;
      if (lo + 1 >= options.lo_iters) break;
      const Eigen::Matrix3d Eref =
          CrossMatrix(t.normalized()) * RotationAboutY<double>(yaw);
      std::vector<int> re;
      re.reserve(num);
      for (int k = 0; k < num; ++k) {
        if (std::abs(SampsonErrorJac<double>(Eref, a1[k], a2[k], JA[k], JB[k])) <
            thr) {
          re.push_back(k);
        }
      }
      if (static_cast<int>(re.size()) < options.min_inliers) break;
      const bool same = (re.size() == inliers.size());
      inliers = std::move(re);
      if (same) break;
    }

  result.yaw = yaw;
  result.t = t.normalized();
  result.inliers = std::move(inliers);
  result.success = true;
  return result;
}

namespace {

// Per-image gravity posterior (tangent 2x2) at the MAP by Schur-marginalizing
// the per-pair pose nuisances (yaw, t) and the optional shared bias beta from
// the Gauss-Newton information J^T J. Keeps everything at gravity scale (~2N x
// 2N) instead of densely factoring the full pose-augmented system.
// Returns per-node 2x2 (Zero() where the node is absent / covariance failed).
std::vector<Eigen::Matrix2d> ComputeGravityPosteriorSchur(
    ceres::Problem& problem,
    const std::vector<PairObservation>& pairs,
    const std::vector<Eigen::Vector3d>& gravity,
    std::vector<double>& yaw,
    std::vector<Eigen::Vector3d>& tvec,
    double* beta_ptr,
    int num_nodes,
    int num_threads) {
  std::vector<Eigen::Matrix2d> cov(num_nodes, Eigen::Matrix2d::Zero());
  // Ordered parameter blocks: gravity (present) -> per-pair (yaw,t) -> beta.
  std::vector<double*> blocks;
  std::vector<int> gnode;
  std::vector<int> gcol(num_nodes, -1);
  for (int n = 0; n < num_nodes; ++n) {
    if (problem.HasParameterBlock(gravity[n].data())) {
      gcol[n] = 2 * static_cast<int>(gnode.size());
      gnode.push_back(n);
      blocks.push_back(const_cast<double*>(gravity[n].data()));
    }
  }
  const int Ng = static_cast<int>(gnode.size());
  const int ng = 2 * Ng;
  if (Ng == 0) return cov;
  // present pairs (those with pose blocks in the problem), keep (i,j, pose col).
  std::vector<std::array<int, 3>> ppair;  // {node_i, node_j, pose_col_base}
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!problem.HasParameterBlock(&yaw[p])) continue;
    const int base = ng + 3 * static_cast<int>(ppair.size());
    ppair.push_back({pairs[p].node_i, pairs[p].node_j, base});
    blocks.push_back(&yaw[p]);
    blocks.push_back(tvec[p].data());
  }
  const int bcol = ng + 3 * static_cast<int>(ppair.size());
  const bool has_beta = beta_ptr && problem.HasParameterBlock(beta_ptr);
  if (has_beta) blocks.push_back(beta_ptr);

  ceres::Problem::EvaluateOptions eo;
  eo.parameter_blocks = blocks;
  eo.apply_loss_function = true;
  eo.num_threads = CeresThreads(num_threads);
  ceres::CRSMatrix crs;
  double cost = 0.0;
  if (!problem.Evaluate(eo, &cost, nullptr, nullptr, &crs)) return cov;
  // Reduced chi-square: the Sampson residuals are in pixel units (noise sigma
  // != 1), so the unit-variance Laplace covariance must be scaled by the
  // residual variance s^2 = 2*cost/dof to be absolutely calibrated.
  const int dof = std::max(1, crs.num_rows - crs.num_cols);
  const double s2 = 2.0 * cost / static_cast<double>(dof);

  std::vector<Eigen::Triplet<double>> trip;
  trip.reserve(crs.values.size());
  for (int r = 0; r < crs.num_rows; ++r) {
    for (int k = crs.rows[r]; k < crs.rows[r + 1]; ++k) {
      trip.emplace_back(r, crs.cols[k], crs.values[k]);
    }
  }
  Eigen::SparseMatrix<double> J(crs.num_rows, crs.num_cols);
  J.setFromTriplets(trip.begin(), trip.end());

  const Eigen::SparseMatrix<double> Jg = J.leftCols(ng);
  Eigen::MatrixXd S = Eigen::MatrixXd(Jg.transpose() * Jg);  // Lambda_gg (dense)

  // Marginalize each pair's (yaw,t): S -= Lpg^T Lpp^{-1} Lpg on {i,j} blocks.
  for (const auto& pr : ppair) {
    const int ci = gcol[pr[0]], cj = gcol[pr[1]], pc = pr[2];
    if (ci < 0 || cj < 0) continue;
    const Eigen::SparseMatrix<double> Jp = J.middleCols(pc, 3);
    Eigen::Matrix3d Lpp = Eigen::MatrixXd(Jp.transpose() * Jp);
    Eigen::Matrix3d Lpp_inv =
        Lpp.ldlt().solve(Eigen::Matrix3d::Identity());
    Eigen::Matrix<double, 3, 2> Lpi =
        Eigen::MatrixXd(Jp.transpose() * J.middleCols(ci, 2));
    Eigen::Matrix<double, 3, 2> Lpj =
        Eigen::MatrixXd(Jp.transpose() * J.middleCols(cj, 2));
    S.block(ci, ci, 2, 2) -= Lpi.transpose() * Lpp_inv * Lpi;
    S.block(cj, cj, 2, 2) -= Lpj.transpose() * Lpp_inv * Lpj;
    const Eigen::Matrix2d ij = Lpi.transpose() * Lpp_inv * Lpj;
    S.block(ci, cj, 2, 2) -= ij;
    S.block(cj, ci, 2, 2) -= ij.transpose();
  }
  // Marginalize beta (couples to all gravity nodes): rank-2 update.
  if (has_beta) {
    const Eigen::SparseMatrix<double> Jb = J.middleCols(bcol, 2);
    Eigen::Matrix2d Lbb = Eigen::MatrixXd(Jb.transpose() * Jb);
    Eigen::MatrixXd Lgb = Eigen::MatrixXd(Jg.transpose() * Jb);  // ng x 2
    S -= Lgb * Lbb.ldlt().solve(Lgb.transpose());
  }

  // Pseudo-inverse handling the (<=2-DoF) gauge nullspace when unanchored.
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
  const Eigen::VectorXd ev = es.eigenvalues();
  const double tol = 1e-9 * std::max(1.0, ev(ev.size() - 1));
  Eigen::VectorXd inv_ev(ev.size());
  for (int i = 0; i < ev.size(); ++i) {
    inv_ev(i) = (ev(i) > tol) ? 1.0 / ev(i) : 0.0;
  }
  const Eigen::MatrixXd Sigma =
      s2 * es.eigenvectors() * inv_ev.asDiagonal() * es.eigenvectors().transpose();
  // Rotate each 2x2 from the ceres SphereManifold tangent basis into the
  // deterministic TangentBasisD basis (== tools/lib_s2.tangent_basis) so the
  // Python consumer can interpret it without knowing ceres' internal basis.
  for (int q = 0; q < Ng; ++q) {
    const int n = gnode[q];
    Eigen::Matrix2d Sc = Sigma.block(2 * q, 2 * q, 2, 2);
    // Rotate from the ceres tangent basis (Plus/Compute-Jacobian at the point)
    // to the deterministic TangentBasisD basis.
    double Jm[6];  // row-major 3x2 d(Plus)/d(delta)
    bool have_basis = false;
#if CERES_VERSION_MAJOR >= 3 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
    if (const ceres::Manifold* mfd = problem.GetManifold(gravity[n].data())) {
      mfd->PlusJacobian(gravity[n].data(), Jm);
      have_basis = true;
    }
#else
    if (const ceres::LocalParameterization* lp =
            problem.GetParameterization(gravity[n].data())) {
      lp->ComputeJacobian(gravity[n].data(), Jm);
      have_basis = true;
    }
#endif
    if (have_basis) {
      const Eigen::Map<const Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> Bc(
          Jm);
      const Eigen::Matrix<double, 3, 2> Bm = TangentBasisD(gravity[n]);
      const Eigen::Matrix2d R = Bm.transpose() * Bc;
      Sc = R * Sc * R.transpose();
    }
    cov[n] = Sc;
  }
  return cov;
}

}  // namespace

void RunGlobalGravitySampson(const std::vector<PairObservation>& pairs,
                             const std::vector<PairPose>& poses,
                             std::vector<Eigen::Vector3d>& gravity,
                             const GravitySampsonOptions& options,
                             const Eigen::VectorXd& prior_sigmas,
                             Eigen::VectorXd* sigma_out,
                             const std::vector<Eigen::Matrix2d>& prior_W,
                             const std::vector<Eigen::Matrix2d>& bias_A,
                             const std::vector<int>& anchor_nodes,
                             Eigen::Vector2d* beta_out,
                             Eigen::MatrixX3d* cov_out) {
  THROW_CHECK_EQ(pairs.size(), poses.size());
  const int num_nodes = static_cast<int>(gravity.size());
  const std::vector<Eigen::Vector3d> g_prior = gravity;  // anchor target
  const bool use_aniso = !prior_W.empty();
  const bool use_bias = options.model_shared_bias && !bias_A.empty();
  std::set<int> anchors(anchor_nodes.begin(), anchor_nodes.end());
  Eigen::Vector2d beta = Eigen::Vector2d::Zero();  // shared world-tilt bias

  std::vector<double> yaw(pairs.size(), 0.0);
  std::vector<Eigen::Vector3d> tvec(pairs.size(), Eigen::Vector3d::UnitX());
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (poses[p].success) {
      yaw[p] = poses[p].yaw;
      tvec[p] = poses[p].t;
    }
  }

  // Multi-round IRLS-style solve: earlier rounds admit residuals inflated by
  // prior-gravity error (loose threshold + loose Cauchy scale); the final
  // round re-selects at the refined model with the tight threshold. Selection
  // runs over ALL correspondences of a pair (not only the Stage-1 inliers,
  // which were gated at a possibly-wrong prior-gravity model).
  for (int round = 0; round < options.global_rounds; ++round) {
    const bool last = (round + 1 == options.global_rounds);
    // Geometric annealing loose_factor -> 1 across rounds.
    const double factor =
        (last || options.global_rounds <= 1)
            ? 1.0
            : std::pow(options.loose_factor,
                       static_cast<double>(options.global_rounds - 1 - round) /
                           static_cast<double>(options.global_rounds - 1));

    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problem_options);
    auto loss =
        std::make_unique<ceres::CauchyLoss>(options.cauchy_scale * factor);

    size_t num_residuals = 0;
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!poses[p].success) continue;
      const PairObservation& obs = pairs[p];
      const int i = obs.node_i;
      const int j = obs.node_j;
      // E consistent with the CURRENT gravity + pose values (init round: the
      // re-expressed Stage-1 poses; later rounds: the refined values).
      const Eigen::Matrix3d Ui = AlignVectorToY(gravity[i]);
      const Eigen::Matrix3d Uj = AlignVectorToY(gravity[j]);
      const Eigen::Matrix3d E = Uj.transpose() * CrossMatrix(tvec[p]) *
                                RotationAboutY<double>(yaw[p]) * Ui;
      int added = 0;
      const int num = static_cast<int>(obs.rays1.size());
      for (int k = 0; k < num; ++k) {
        if (std::abs(SampsonErrorJac<double>(E, obs.rays1[k], obs.rays2[k],
                                             obs.J1[k], obs.J2[k])) >
            options.ransac_thresh * factor) {
          continue;  // outlier under the current model -> skip
        }
        problem.AddResidualBlock(
            GravityAlignedSampsonJacCostFunctor::Create(
                obs.rays1[k], obs.rays2[k], obs.J1[k], obs.J2[k]),
            loss.get(), gravity[i].data(), gravity[j].data(), &yaw[p],
            tvec[p].data());
        ++added;
      }
      if (added > 0) {
        SetManifold(&problem, tvec[p].data(), CreateSphereManifold<3>());
      }
      num_residuals += added;
    }

    for (int n = 0; n < num_nodes; ++n) {
      if (!problem.HasParameterBlock(gravity[n].data())) continue;
      SetManifold(&problem, gravity[n].data(), CreateSphereManifold<3>());
      // Anchor images (trusted GT) pin the gauge: hold gravity fixed, no prior.
      if (anchors.count(n)) {
        problem.SetParameterBlockConstant(gravity[n].data());
        continue;
      }
      if (use_bias) {
        problem.AddResidualBlock(
            BiasedGravityPriorCostFunctor::Create(g_prior[n], prior_W[n],
                                                  bias_A[n]),
            nullptr, gravity[n].data(), beta.data());
      } else if (use_aniso) {
        problem.AddResidualBlock(
            AnisotropicGravityPriorCostFunctor::Create(g_prior[n], prior_W[n]),
            nullptr, gravity[n].data());
      } else {
        const double sigma_n = NodePriorSigma(prior_sigmas, n, options);
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<GravityPriorCostFunctor, 3, 3>(
                new GravityPriorCostFunctor(g_prior[n],
                                            1.0 / (sigma_n * sigma_n))),
            nullptr, gravity[n].data());
      }
    }
    if (use_bias) {
      problem.AddResidualBlock(
          BetaPriorCostFunctor::Create(options.bias_sigma_rad), nullptr,
          beta.data());
    }

    ceres::Solver::Options solver_options;
    solver_options.max_num_iterations = options.max_solver_iters;
    solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solver_options.num_threads = CeresThreads(options.num_threads);
    solver_options.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);
    LOG(INFO) << "Global gravity Sampson round " << round + 1 << "/"
              << options.global_rounds << " (factor " << factor << ", "
              << num_residuals << " residuals): " << (std::getenv("GA_FULL_REPORT") ? summary.FullReport() : summary.BriefReport());

    // Laplace posterior on the gravity blocks via Schur marginalization of the
    // per-pair pose (and beta) nuisances — scales to large graphs where
    // ceres::Covariance (dense factor of the full pose-augmented system) OOMs.
    // Runs on the final, tight-threshold problem.
    if (last && (sigma_out != nullptr || cov_out != nullptr)) {
      const std::vector<Eigen::Matrix2d> cov = ComputeGravityPosteriorSchur(
          problem, pairs, gravity, yaw, tvec,
          (use_bias ? beta.data() : nullptr), num_nodes,
          options.num_threads);
      if (sigma_out != nullptr) sigma_out->setConstant(num_nodes, -1.0);
      if (cov_out != nullptr) cov_out->setConstant(num_nodes, 3, -1.0);
      for (int n = 0; n < num_nodes; ++n) {
        if (!problem.HasParameterBlock(gravity[n].data())) continue;
        const Eigen::Matrix2d& C = cov[n];
        if (cov_out != nullptr) {
          (*cov_out)(n, 0) = C(0, 0);
          (*cov_out)(n, 1) = C(1, 1);
          (*cov_out)(n, 2) = C(0, 1);
        }
        if (sigma_out != nullptr) {
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(C);
          (*sigma_out)[n] = std::sqrt(std::max(0.0, es.eigenvalues()[1]));
        }
      }
    }
  }

  if (beta_out) *beta_out = beta;
  for (int n = 0; n < num_nodes; ++n) gravity[n].normalize();
}

std::pair<Eigen::MatrixX3d, Eigen::VectorXd> RunGravitySampsonPipeline(
    const std::vector<int>& node_i,
    const std::vector<int>& node_j,
    const std::vector<Eigen::MatrixX3d>& rays1,
    const std::vector<Eigen::MatrixX3d>& rays2,
    const std::vector<Eigen::MatrixXd>& jac1,
    const std::vector<Eigen::MatrixXd>& jac2,
    const Eigen::MatrixX3d& gravity_prior,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas) {
  const int num_nodes = static_cast<int>(gravity_prior.rows());
  if (prior_sigmas.size() > 0) THROW_CHECK_EQ(prior_sigmas.size(), num_nodes);
  std::vector<Eigen::Vector3d> gravity(num_nodes);
  for (int n = 0; n < num_nodes; ++n) {
    Eigen::Vector3d g = gravity_prior.row(n).transpose().normalized();
    if (g.y() < 0) g = -g;  // keep in +Y hemisphere (AlignVectorToYDiff safe)
    gravity[n] = g;
  }

  auto rowToJac = [](const Eigen::MatrixXd& m, int k) {
    Mat32 J;
    J << m(k, 0), m(k, 1), m(k, 2), m(k, 3), m(k, 4), m(k, 5);
    return J;
  };

  std::vector<PairObservation> pairs(node_i.size());
  for (size_t p = 0; p < node_i.size(); ++p) {
    PairObservation& obs = pairs[p];
    obs.node_i = node_i[p];
    obs.node_j = node_j[p];
    const int m = static_cast<int>(rays1[p].rows());  // ALL correspondences
    obs.rays1.resize(m);
    obs.rays2.resize(m);
    obs.J1.resize(m);
    obs.J2.resize(m);
    for (int k = 0; k < m; ++k) {
      // Do NOT normalize: rays must match the Jacobians (same camera map).
      obs.rays1[k] = rays1[p].row(k).transpose();
      obs.rays2[k] = rays2[p].row(k).transpose();
      obs.J1[k] = rowToJac(jac1[p], k);
      obs.J2[k] = rowToJac(jac2[p], k);
    }
  }

  std::vector<PairPose> poses;
  RunPairwiseGravityStages(pairs, gravity, options, &poses, prior_sigmas);

  // Stage 3: global joint system, initialized from the SVD gravity.
  Eigen::VectorXd sigma_out;
  RunGlobalGravitySampson(pairs, poses, gravity, options, prior_sigmas,
                          options.compute_covariance ? &sigma_out : nullptr);

  Eigen::MatrixX3d out(num_nodes, 3);
  for (int n = 0; n < num_nodes; ++n) out.row(n) = gravity[n].transpose();
  if (sigma_out.size() != num_nodes) {
    sigma_out = Eigen::VectorXd::Constant(num_nodes, -1.0);
  }
  return {out, sigma_out};
}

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
    const Eigen::VectorXd& prior_sigmas) {
  const int num_nodes = static_cast<int>(gravity_prior.rows());
  THROW_CHECK_EQ(prior_W.rows(), num_nodes);
  std::vector<Eigen::Vector3d> gravity(num_nodes), g_anchor(num_nodes);
  for (int n = 0; n < num_nodes; ++n) {
    Eigen::Vector3d g = gravity_prior.row(n).transpose().normalized();
    if (g.y() < 0) g = -g;
    gravity[n] = g;
    g_anchor[n] = g;
  }
  // per-node 2x2 whitening / bias maps (row-major 2x2 from the N x 4 rows).
  std::vector<Eigen::Matrix2d> W(num_nodes), A;
  for (int n = 0; n < num_nodes; ++n) {
    W[n] << prior_W(n, 0), prior_W(n, 1), prior_W(n, 2), prior_W(n, 3);
  }
  if (options.model_shared_bias) {
    THROW_CHECK_EQ(bias_A.rows(), num_nodes);
    A.resize(num_nodes);
    for (int n = 0; n < num_nodes; ++n) {
      A[n] << bias_A(n, 0), bias_A(n, 1), bias_A(n, 2), bias_A(n, 3);
    }
  }

  auto rowToJac = [](const Eigen::MatrixXd& m, int k) {
    Mat32 J;
    J << m(k, 0), m(k, 1), m(k, 2), m(k, 3), m(k, 4), m(k, 5);
    return J;
  };
  std::vector<PairObservation> pairs(node_i.size());
  for (size_t p = 0; p < node_i.size(); ++p) {
    PairObservation& obs = pairs[p];
    obs.node_i = node_i[p];
    obs.node_j = node_j[p];
    const int m = static_cast<int>(rays1[p].rows());  // ALL correspondences
    obs.rays1.resize(m);
    obs.rays2.resize(m);
    obs.J1.resize(m);
    obs.J2.resize(m);
    for (int k = 0; k < m; ++k) {
      obs.rays1[k] = rays1[p].row(k).transpose();
      obs.rays2[k] = rays2[p].row(k).transpose();
      obs.J1[k] = rowToJac(jac1[p], k);
      obs.J2[k] = rowToJac(jac2[p], k);
    }
  }

  std::vector<PairPose> poses;
  RunPairwiseGravityStages(pairs, gravity, options, &poses, prior_sigmas);
  // Restore anchor images to their trusted (GT) gravity; the SVD stage may have
  // moved them. The global stage holds them fixed to pin the gauge.
  for (int a : anchor_nodes) {
    if (a >= 0 && a < num_nodes) gravity[a] = g_anchor[a];
  }

  Eigen::VectorXd sigma_out;
  Eigen::MatrixX3d cov_out;
  Eigen::Vector2d beta = Eigen::Vector2d::Zero();
  RunGlobalGravitySampson(pairs, poses, gravity, options, prior_sigmas,
                          options.compute_covariance ? &sigma_out : nullptr, W,
                          A, anchor_nodes, &beta,
                          options.compute_covariance ? &cov_out : nullptr);

  Eigen::MatrixX3d out(num_nodes, 3);
  for (int n = 0; n < num_nodes; ++n) out.row(n) = gravity[n].transpose();
  if (sigma_out.size() != num_nodes) {
    sigma_out = Eigen::VectorXd::Constant(num_nodes, -1.0);
  }
  if (cov_out.rows() != num_nodes) {
    cov_out = Eigen::MatrixX3d::Constant(num_nodes, 3, -1.0);
  }
  return {out, sigma_out, beta, cov_out};
}

void RunPairwiseGravityStages(const std::vector<PairObservation>& pairs,
                              std::vector<Eigen::Vector3d>& gravity,
                              const GravitySampsonOptions& options,
                              std::vector<PairPose>* poses_out,
                              const Eigen::VectorXd& prior_sigmas) {
  const int num_nodes = static_cast<int>(gravity.size());
  // Stage 1: gravity-aligned relative pose per pair (parallel; tasks write
  // disjoint elements).
  std::vector<Eigen::Matrix3d> U0(num_nodes);
  for (int n = 0; n < num_nodes; ++n) U0[n] = AlignVectorToY(gravity[n]);
  std::vector<PairPose>& poses = *poses_out;
  poses.assign(pairs.size(), PairPose());
  {
    ThreadPool thread_pool(options.num_threads);
    for (size_t p = 0; p < pairs.size(); ++p) {
      thread_pool.AddTask([&, p]() {
        poses[p] = EstimateGravityAlignedRelativePose(
            pairs[p], U0[pairs[p].node_i], U0[pairs[p].node_j], options);
      });
    }
    thread_pool.Wait();
  }

  // Pair-level outlier gates. Gate A: Stage-1 inlier ratio. Gate B: the
  // gravity-independent (general 5pt E) relative rotation must transport the
  // prior gravities onto each other within the prior noise; coherent wrong
  // pairs (e.g. symmetric facades) violate this by the symmetry angle.
  // Adaptive per-pair gate: tolerance follows the two images' prior sigmas.
  auto pair_gate_rad = [&](int i, int j) {
    return std::max(options.pair_gate_factor *
                        std::hypot(NodePriorSigma(prior_sigmas, i, options),
                                   NodePriorSigma(prior_sigmas, j, options)),
                    DegToRad(3.0));
  };
  std::vector<std::optional<Eigen::Matrix3d>> R_gen(pairs.size());
  int num_gate_ratio = 0, num_gate_general = 0, num_gate_transport = 0;
  // Gate A (serial, cheap).
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!poses[p].success) continue;
    const double ratio = static_cast<double>(poses[p].inliers.size()) /
                         static_cast<double>(pairs[p].rays1.size());
    if (ratio < options.min_inlier_ratio) {
      poses[p].success = false;
      ++num_gate_ratio;
    }
  }
  // General-E estimation for survivors (parallel, disjoint writes).
  {
    ThreadPool thread_pool(options.num_threads);
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!poses[p].success) continue;
      thread_pool.AddTask(
          [&, p]() { R_gen[p] = EstimateGeneralRotation(pairs[p], options); });
    }
    thread_pool.Wait();
  }
  // Gate B (serial).
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!poses[p].success) continue;
    if (!R_gen[p]) {
      poses[p].success = false;
      ++num_gate_general;
      continue;
    }
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    const double transport_err = std::acos(std::clamp(
        (*R_gen[p] * gravity[i]).dot(gravity[j]), -1.0, 1.0));
    if (transport_err > pair_gate_rad(i, j)) {
      poses[p].success = false;
      ++num_gate_transport;
    }
  }
  LOG(INFO) << "Gravity Sampson pair gates: dropped " << num_gate_ratio
            << " (inlier ratio), " << num_gate_general << " (no general E), "
            << num_gate_transport << " (gravity transport, adaptive gate) of "
            << pairs.size();

  // Stage 2: SVD aggregation through the GENERAL-E rotations. (The upright
  // rotations carry no gravity information: they map prior gravity to prior
  // gravity by construction.)
  std::vector<std::vector<std::pair<int, Eigen::Matrix3d>>> adj(num_nodes);
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!poses[p].success || !R_gen[p]) continue;
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    adj[j].emplace_back(i, *R_gen[p]);          // g_j = R_gen g_i
    adj[i].emplace_back(j, R_gen[p]->transpose());
  }
  const std::vector<Eigen::Vector3d> g_prior = gravity;
  const double svd_scale_rad = DegToRad(options.svd_scale_deg);
  // Information-consistent weights (both in rad^-2): the prior carries
  // 1/sigma_prior^2 (= options.prior_weight); a neighbor-transported gravity
  // carries 1/(sigma_prior^2 + sigma_gen^2). With a weak prior the ~N
  // neighbors then correctly dominate.
  const double sigma_gen2 =
      DegToRad(options.general_rot_sigma_deg) * DegToRad(options.general_rot_sigma_deg);
  for (int outer = 0; outer < options.svd_outer_iters; ++outer) {
    std::vector<Eigen::Vector3d> g_new(num_nodes);
    for (int n = 0; n < num_nodes; ++n) {
      std::vector<Eigen::Vector3d> vecs;
      std::vector<double> weights;
      const double sn = NodePriorSigma(prior_sigmas, n, options);
      vecs.push_back(g_prior[n]);
      weights.push_back(1.0 / (sn * sn));
      for (const auto& [m, R_n_from_m] : adj[n]) {
        const double sm = NodePriorSigma(prior_sigmas, m, options);
        vecs.push_back((R_n_from_m * gravity[m]).normalized());
        weights.push_back(1.0 / (sm * sm + sigma_gen2));
      }
      g_new[n] = RobustSVDDirection(vecs, weights, g_prior[n],
                                    options.svd_irls_iters, svd_scale_rad);
    }
    gravity = std::move(g_new);
  }

  // Re-express the Stage-1 poses under the SVD-updated gravity alignments so
  // that the global stage's E (built from the current gravity) represents the
  // same relative pose:
  //   E_orig = U0_j^T [t]x RotY(yaw) U0_i = [U0_j^T t]x (U0_j^T RotY U0_i),
  // under new alignments (Ui, Uj):  t' = Uj (U0_j^T t),
  //   RotY(yaw') ~= Uj (U0_j^T RotY(yaw) U0_i) Ui^T  (projected to RotY).
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!poses[p].success) continue;
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    const Eigen::Matrix3d R_orig =
        U0[j].transpose() * RotationAboutY<double>(poses[p].yaw) * U0[i];
    const Eigen::Vector3d t_orig = U0[j].transpose() * poses[p].t;
    const Eigen::Matrix3d Ui = AlignVectorToY(gravity[i]);
    const Eigen::Matrix3d Uj = AlignVectorToY(gravity[j]);
    const Eigen::Matrix3d M = Uj * R_orig * Ui.transpose();
    poses[p].yaw = std::atan2(M(0, 2) - M(2, 0), M(0, 0) + M(2, 2));
    poses[p].t = (Uj * t_orig).normalized();
  }
}

namespace {

// Anchors a per-image calibration to its (e.g. GeoCalib-derived) init.
// Layout: calib = [focal, cx, cy, poly_1..poly_{K-3}]. focal gets a relative
// sigma, the principal point (cx, cy) a loose absolute-pixel sigma (kept near
// the image center but free to shift to the true PP), the poly coeffs the
// distortion sigma.
template <int K>
struct CalibPriorCostFunctor {
  CalibPriorCostFunctor(const Eigen::Matrix<double, K, 1>& calib0,
                        double focal_rel_sigma,
                        double dist_sigma,
                        double center_sigma)
      : calib0_(calib0),
        focal_sigma_(focal_rel_sigma * std::abs(calib0[0])),
        dist_sigma_(dist_sigma),
        center_sigma_(center_sigma) {}
  template <typename T>
  bool operator()(const T* const calib, T* residuals) const {
    residuals[0] = (calib[0] - T(calib0_[0])) / T(focal_sigma_);
    residuals[1] = (calib[1] - T(calib0_[1])) / T(center_sigma_);
    residuals[2] = (calib[2] - T(calib0_[2])) / T(center_sigma_);
    for (int m = 3; m < K; ++m) {
      residuals[m] = (calib[m] - T(calib0_[m])) / T(dist_sigma_);
    }
    return true;
  }
  const Eigen::Matrix<double, K, 1> calib0_;
  const double focal_sigma_;
  const double dist_sigma_;
  const double center_sigma_;
};

// ---- Calibration-block layout (#22) ---------------------------------------
// Which calib slot does image n optimize? Previously a boolean: slot 0 for
// everyone (shared_calib) or slot n (per image). Neither expresses "one model
// per PHYSICAL camera", so a 2-camera rig (fiord) was fitted with a single
// model across two lenses and lamar/phototourism fell back to one model per
// image.
//
// Group members ALIAS to their representative slot (the lowest image index in
// the group), so the container stays sized num_nodes and every existing
// node-indexed read `calib[n]` remains valid -- provided ScatterCalib() runs
// after each stage that mutates a block. That is exactly what the old
// `for (n=1..) calib[n] = calib[0];` broadcasts did, generalized from 1 group
// to G. Keeping the container per-image also keeps the (N x K) return contract
// and the c_out -> calib0 round-trip in optimize_gravity_calib.py unchanged.
struct CalibLayout {
  std::vector<int> block;  // image -> representative image index (its slot)
  std::vector<int> reps;   // the distinct representative indices, ascending
  int num_groups() const { return static_cast<int>(reps.size()); }
};

inline CalibLayout MakeCalibLayout(const GravitySampsonOptions& options,
                                   int num_nodes) {
  CalibLayout layout;
  layout.block.assign(num_nodes, 0);
  if (options.camera_group.empty()) {
    // LEGACY paths, bit-identical to the pre-#22 behaviour.
    if (options.shared_calib) {
      if (num_nodes > 0) layout.reps.push_back(0);
    } else {
      for (int n = 0; n < num_nodes; ++n) {
        layout.block[n] = n;
        layout.reps.push_back(n);
      }
    }
    return layout;
  }
  THROW_CHECK_EQ(static_cast<int>(options.camera_group.size()), num_nodes);
  std::unordered_map<int, int> rep_of_group;
  for (int n = 0; n < num_nodes; ++n) {
    const int g = options.camera_group[n];
    const auto it = rep_of_group.find(g);
    if (it == rep_of_group.end()) {
      rep_of_group.emplace(g, n);
      layout.reps.push_back(n);
      layout.block[n] = n;
    } else {
      layout.block[n] = it->second;
    }
  }
  return layout;
}

// Copy each representative's calibration onto every other member of its group.
// Generalizes the old `for (n = 1; n < num_nodes; ++n) calib[n] = calib[0];`.
template <int K>
inline void ScatterCalib(const CalibLayout& layout,
                         std::vector<Eigen::Matrix<double, K, 1>>* calib) {
  for (size_t n = 0; n < calib->size(); ++n) {
    const int r = layout.block[n];
    if (static_cast<int>(n) != r) (*calib)[n] = (*calib)[r];
  }
}

// Joint global stage: gravity (S^2) + per-pair (yaw, t) + per-image
// polynomial-division calibration, camera Jacobians in the Sampson
// denominator. Multi-round selection at the CURRENT model (incl. calib).
template <int K>
double RunGlobalGravityCalibSampsonImpl(
    const std::vector<PairObservation>& pairs,
    const std::vector<std::vector<Eigen::Vector2d>>& pix1,
    const std::vector<std::vector<Eigen::Vector2d>>& pix2,
    std::vector<PairPose>& poses,  // final optimized (yaw, t) written back
    const Eigen::MatrixX3d& center_scale,
    std::vector<Eigen::Vector3d>& gravity,
    std::vector<Eigen::Matrix<double, K, 1>>& calib,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas) {
  const int num_nodes = static_cast<int>(gravity.size());
  const CalibLayout layout = MakeCalibLayout(options, num_nodes);
  const std::vector<Eigen::Vector3d> g_prior = gravity;
  const std::vector<Eigen::Matrix<double, K, 1>> calib0 = calib;

  std::vector<double> yaw(pairs.size(), 0.0);
  std::vector<Eigen::Vector3d> tvec(pairs.size(), Eigen::Vector3d::UnitX());
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (poses[p].success) {
      yaw[p] = poses[p].yaw;
      tvec[p] = poses[p].t;
    }
  }

  // PRaDA-style staged global schedule (System::averageFundamentals): calib
  // sub-blocks (focal / center / distortion) are optimized in TURNS via ceres
  // SubsetManifold, NEVER all-free at once. Freeing focal + principal point +
  // high-order distortion simultaneously is ill-posed under pure epipolar
  // (Sampson) constraints and diverges (PP->100s px, distortion blows up).
  // Focal is estimated first (center+distortion fixed), then pinned; center and
  // distortion then alternate, ending with a joint (center+distortion) step;
  // gravity + relative pose are free throughout. Inliers are re-selected at the
  // current model before every step. Step flags: {focal, poly, center}.
  struct Step {
    bool focal, poly, center;
  };
  // PRaDA identifiability ordering (System::averageFundamentals): distortion is
  // observable first, focal only after distortion has absorbed the radial
  // profile, and the principal point LAST. Freeing focal before distortion has
  // settled lets focal inflate to absorb the unmodelled radial term; freeing the
  // center early makes it run off. So: pose+distortion x2, THEN +focal, THEN
  // +center. Sampson inliers are re-selected with the current calib each step
  // (reestimateInliers, below). optimize_focal/optimize_center gate whether
  // those blocks actually free (low-N guard); when false the step just re-refines
  // distortion, which is harmless.
  // Distortion-first coordinate descent. Empirically validated ordering when
  // the focal init is imperfect (GeoCalib can be ~50% off): distortion is the
  // identifiable parameter and must settle BEFORE focal moves, else focal
  // absorbs the unmodelled radial term (focal-first from a biased init drove
  // f 919->958). Center last. Inliers re-selected each step, thresholds
  // annealed inlier_thresh_first -> inlier_thresh_final.
  std::vector<Step> schedule;
  if (options.pipeline == 2) {
    // Pipeline B steps 8-10 (the 1-DoF family-scale step already handled
    // focal jointly with distortion): 8 gravity+pose+distortion ->
    // 9 all but center -> 10 with center. NO focal-only step: axis-wise moves
    // across the diagonal (lambda f, lambda c) valley diverge.
    schedule = {
        {false, true, false},                                     // 8
        {options.optimize_focal, true, false},                    // 9
        {options.optimize_focal, true, options.optimize_center},  // 10
    };
  } else {
    schedule = {
        {false, true, false},                                     // 1: dist
        {false, true, false},                                     // 2: dist
        {options.optimize_focal, true, false},                    // 3: + focal
        {options.optimize_focal, true, options.optimize_center},  // 4: all
    };
  }

  for (size_t s = 0; s < schedule.size(); ++s) {
    const Step st = schedule[s];
    // Annealed inlier threshold: loose on the FIRST reselection (gather support),
    // tightened geometrically toward inlier_thresh_final on LATER steps (reject
    // the loose matches once the model is close). Separate from ransac_thresh.
    const int nsteps = static_cast<int>(schedule.size());
    const double frac = nsteps > 1 ? static_cast<double>(s) / (nsteps - 1) : 0.0;
    const double step_thresh =
        options.inlier_thresh_first *
        std::pow(options.inlier_thresh_final / options.inlier_thresh_first, frac);
    // Build the per-pair caches with the CURRENT-model inlier set (reselected
    // at step_thresh). The analytic EvaluationCallback then fills residual +
    // Jacobian once per pair per evaluation point. gpairs must outlive the
    // solve (the callback + cost blocks hold pointers into it) -> reserve so it
    // never reallocates after cost blocks reference &gpairs[.].
    std::vector<GravityPair<K>> gpairs;
    gpairs.reserve(pairs.size());
    // Schur path: (yaw, t) live in one 4-vector per pair (see
    // GravityPairAnalyticPoseCost); copied back into yaw/tvec after the solve.
    const bool schur =
        options.use_analytic_sampson && options.linear_solver != 0 &&
        options.linear_solver != 2;
    std::vector<Eigen::Vector4d> pose4(pairs.size());
    std::vector<size_t> gpair_index;
    size_t num_residuals = 0;
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!poses[p].success) continue;
      const int i = pairs[p].node_i;
      const int j = pairs[p].node_j;
      const int ci = layout.block[i];
      const int cj = layout.block[j];
      const Eigen::Matrix3d Ui = AlignVectorToY(gravity[i]);
      const Eigen::Matrix3d Uj = AlignVectorToY(gravity[j]);
      const Eigen::Matrix3d E = Uj.transpose() * CrossMatrix(tvec[p]) *
                                RotationAboutY<double>(yaw[p]) * Ui;
      GravityPair<K> gp;
      gp.i = i;
      gp.j = j;
      gp.g_i = gravity[i].data();
      gp.g_j = gravity[j].data();
      if (schur) {
        pose4[p] << yaw[p], tvec[p];
        gp.yaw = &pose4[p][0];
        gp.t = &pose4[p][1];
      } else {
        gp.yaw = &yaw[p];
        gp.t = tvec[p].data();
      }
      gp.c_i = calib[ci].data();
      gp.c_j = calib[cj].data();
      // The condition the solver actually needs is POINTER ALIASING, not the
      // shared_calib flag: ceres forbids passing one parameter block twice to a
      // residual, so an aliased pair must use the single-block cost whose calib
      // Jacobian is Jc_i + Jc_j. Deriving it from the pointers makes the
      // invariant impossible to violate however ci/cj were computed -- with
      // groups, an INTRA-camera pair aliases and a CROSS-camera pair does not.
      gp.shared = (gp.c_i == gp.c_j);
      gp.scale_i = center_scale(i, 2);
      gp.scale_j = center_scale(j, 2);
      const int num = static_cast<int>(pix1[p].size());
      for (int k = 0; k < num; ++k) {
        Eigen::Vector3d ri, rj;
        Eigen::Matrix<double, 3, 2> Ji, Jj;
        const double pi_[2] = {pix1[p][k].x(), pix1[p][k].y()};
        const double pj_[2] = {pix2[p][k].x(), pix2[p][k].y()};
        PolynomialDivisionMap<double, K>(pi_, center_scale(i, 2),
                                         calib[ci].data(), &ri, &Ji);
        PolynomialDivisionMap<double, K>(pj_, center_scale(j, 2),
                                         calib[cj].data(), &rj, &Jj);
        if (std::abs(SampsonErrorJac<double>(E, ri, rj, Ji, Jj)) > step_thresh) {
          continue;
        }
        gp.px_i.push_back(pix1[p][k]);
        gp.px_j.push_back(pix2[p][k]);
      }
      if (!gp.px_i.empty()) {
        num_residuals += gp.px_i.size();
        gpairs.push_back(std::move(gp));
        gpair_index.push_back(p);
      }
    }

    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    problem_options.cost_function_ownership = ceres::TAKE_OWNERSHIP;
    GravitySampsonEvalCallback<K> eval_cb(&gpairs, options.num_threads);
    if (options.use_analytic_sampson) {
      problem_options.evaluation_callback = &eval_cb;
    }
    ceres::Problem problem(problem_options);
    auto loss = std::make_unique<ceres::CauchyLoss>(options.cauchy_scale);

    for (size_t g = 0; g < gpairs.size(); ++g) {
      GravityPair<K>& gp = gpairs[g];
      const int mk = static_cast<int>(gp.px_i.size());
      for (int k = 0; k < mk; ++k) {
        if (schur) {
          if (gp.shared) {
            problem.AddResidualBlock(
                new GravityPairAnalyticPoseSharedCost<K>(&gp, k), loss.get(),
                gp.g_i, gp.g_j, gp.yaw, gp.c_i);
          } else {
            problem.AddResidualBlock(
                new GravityPairAnalyticPoseCost<K>(&gp, k), loss.get(),
                gp.g_i, gp.g_j, gp.yaw, gp.c_i, gp.c_j);
          }
        } else if (options.use_analytic_sampson) {
          if (gp.shared) {
            problem.AddResidualBlock(
                new GravityPairAnalyticSharedCost<K>(&gp, k), loss.get(),
                gp.g_i, gp.g_j, gp.yaw, gp.t, gp.c_i);
          } else {
            problem.AddResidualBlock(new GravityPairAnalyticCost<K>(&gp, k),
                                     loss.get(), gp.g_i, gp.g_j, gp.yaw, gp.t,
                                     gp.c_i, gp.c_j);
          }
        } else if (gp.shared) {
          problem.AddResidualBlock(
              GravityCalibSampsonSharedCostFunctor<K>::Create(
                  gp.px_i[k], gp.px_j[k],
                  center_scale.row(gp.i).transpose(),
                  center_scale.row(gp.j).transpose()),
              loss.get(), gp.g_i, gp.g_j, gp.yaw, gp.t, gp.c_i);
        } else {
          problem.AddResidualBlock(
              GravityCalibSampsonCostFunctor<K>::Create(
                  gp.px_i[k], gp.px_j[k],
                  center_scale.row(gp.i).transpose(),
                  center_scale.row(gp.j).transpose()),
              loss.get(), gp.g_i, gp.g_j, gp.yaw, gp.t, gp.c_i, gp.c_j);
        }
      }
      if (schur) {
        problem.SetManifold(
            gp.yaw, new ceres::ProductManifold<ceres::EuclideanManifold<1>,
                                               ceres::SphereManifold<3>>());
      } else {
        SetManifold(&problem, gp.t, CreateSphereManifold<3>());
      }
    }

    // Fixed calib sub-indices for this step (focal=0, center=1,2, poly=3..K-1).
    std::vector<int> constant;
    if (!st.focal) constant.push_back(0);
    if (!st.center) {
      constant.push_back(1);
      constant.push_back(2);
    }
    if (!st.poly)
      for (int m = 3; m < K; ++m) constant.push_back(m);

    for (int n = 0; n < num_nodes; ++n) {
      if (!problem.HasParameterBlock(gravity[n].data())) continue;
      SetManifold(&problem, gravity[n].data(), CreateSphereManifold<3>());
      const double sigma_n = NodePriorSigma(prior_sigmas, n, options);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<GravityPriorCostFunctor, 3, 3>(
              new GravityPriorCostFunctor(g_prior[n],
                                          1.0 / (sigma_n * sigma_n))),
          nullptr, gravity[n].data());
    }
    // Calib priors/manifolds are applied ONCE PER BLOCK, iterating group
    // representatives -- CalibPriorCostFunctor is NOT idempotent, so touching a
    // block once per member image would multiply its prior weight by the group
    // size. Decoupled from the gravity loop above on purpose: that loop skips
    // images with no successful pair, and if such an image happened to own a
    // calib block its SubsetManifold/SetParameterBlockConstant was silently
    // never applied, leaving the whole block free during a staged step. With
    // one shared block that needed image 0 to be isolated (rare); with per-
    // camera groups an isolated representative is much more likely.
    for (const int r : layout.reps) {
      if (!problem.HasParameterBlock(calib[r].data())) continue;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<CalibPriorCostFunctor<K>, K, K>(
              new CalibPriorCostFunctor<K>(
                  calib0[r], options.focal_prior_rel_sigma,
                  options.dist_prior_sigma,
                  options.center_prior_rel * center_scale(r, 2))),
          nullptr, calib[r].data());
      if (static_cast<int>(constant.size()) == K) {
        problem.SetParameterBlockConstant(calib[r].data());
      } else if (!constant.empty()) {
        problem.SetManifold(calib[r].data(),
                            new ceres::SubsetManifold(K, constant));
      }
    }

    ceres::Solver::Options solver_options;
    solver_options.max_num_iterations = options.max_solver_iters;
    solver_options.num_threads = CeresThreads(options.num_threads);
    solver_options.logging_type = ceres::SILENT;
    switch (options.linear_solver) {
      case 1:
      case 3: {
        solver_options.linear_solver_type =
            options.linear_solver == 1 ? ceres::ITERATIVE_SCHUR
                                       : ceres::SPARSE_SCHUR;
        // Eliminate the per-pair (yaw, t) blocks first (group 0), leaving the
        // small shared gravity + calib system (group 1) — the BA Schur split.
        // Requires the merged (yaw, t) block: the eliminated group must be
        // an independent set.
        auto* ord = new ceres::ParameterBlockOrdering;
        for (size_t g = 0; g < gpairs.size(); ++g) {
          if (problem.HasParameterBlock(gpairs[g].yaw))
            ord->AddElementToGroup(gpairs[g].yaw, 0);
        }
        for (int n = 0; n < num_nodes; ++n) {
          if (problem.HasParameterBlock(gravity[n].data()))
            ord->AddElementToGroup(gravity[n].data(), 1);
          if (problem.HasParameterBlock(calib[n].data()))
            ord->AddElementToGroup(calib[n].data(), 1);
        }
        solver_options.linear_solver_ordering.reset(ord);
        break;
      }
      case 2:
        solver_options.linear_solver_type = ceres::CGNR;
        break;
      default:
        solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    }
    if (!schur && (options.linear_solver == 1 || options.linear_solver == 3)) {
      // Separate yaw/t blocks cannot be Schur-eliminated; fall back.
      solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
      solver_options.linear_solver_ordering.reset();
    }
    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);
    if (schur) {
      for (const size_t p : gpair_index) {
        yaw[p] = pose4[p][0];
        tvec[p] = pose4[p].tail<3>();
      }
    }
    // Calib snapshot after this step (shared mode: calib[0]) so the caller can
    // compare ours AFTER the first global Sampson (~PRaDA's single stage) vs
    // AFTER the full staged pipeline. focal in pixels = calib[0]*scale; the
    // distortion coeffs (calib[3..K-1]) are logged too — focal/distortion trade
    // off along the (lambda*f, lambda*c) valley, so both are needed to read it.
    const int c0 = 0;
    std::ostringstream dist;
    for (int m = 3; m < K; ++m) dist << (m > 3 ? "," : "") << calib[c0][m];
    LOG(INFO) << "Global staged step " << s + 1 << "/" << schedule.size()
              << " (focal=" << st.focal << " poly=" << st.poly
              << " center=" << st.center << ", thr=" << step_thresh << ", "
              << num_residuals << " res): f="
              << calib[c0][0] * center_scale(c0, 2) << "px pp=("
              << calib[c0][1] << "," << calib[c0][2] << ") dist=[" << dist.str()
              << "]; " << (std::getenv("GA_FULL_REPORT") ? summary.FullReport() : summary.BriefReport());
  }

  for (int n = 0; n < num_nodes; ++n) gravity[n].normalize();

  // Final MSAC score at the converged model - a calibration-quality score
  // usable WITHOUT ground truth (drives the driver-level focal-init sweep; the
  // GeoCalib focal can be ~50% off, outside the local basin at low N).
  // score = 1 - mean_k min(r_k^2, T^2)/T^2  (soft inlier fraction, in [0,1],
  // higher = better). Binary inlier COUNTING is nearly flat along the focal
  // valley and mis-picked ~5%-off candidates; the truncated quadratic
  // discriminates within the threshold (verified on outlier draws t39/t46).
  double msac = 0.0;
  size_t n_all = 0;
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!poses[p].success) continue;
    // Export the FINAL jointly-optimized per-pair pose (aligned-frame yaw + t).
    poses[p].yaw = yaw[p];
    poses[p].t = tvec[p];
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    const int ci = layout.block[i];
    const int cj = layout.block[j];
    const Eigen::Matrix3d Ui = AlignVectorToY(gravity[i]);
    const Eigen::Matrix3d Uj = AlignVectorToY(gravity[j]);
    const Eigen::Matrix3d E = Uj.transpose() * CrossMatrix(tvec[p]) *
                              RotationAboutY<double>(yaw[p]) * Ui;
    for (size_t k = 0; k < pix1[p].size(); ++k) {
      Eigen::Vector3d ri, rj;
      Eigen::Matrix<double, 3, 2> Ji, Jj;
      const double pi_[2] = {pix1[p][k].x(), pix1[p][k].y()};
      const double pj_[2] = {pix2[p][k].x(), pix2[p][k].y()};
      PolynomialDivisionMap<double, K>(pi_, center_scale(i, 2),
                                       calib[ci].data(), &ri, &Ji);
      PolynomialDivisionMap<double, K>(pj_, center_scale(j, 2),
                                       calib[cj].data(), &rj, &Jj);
      ++n_all;
      const double r = SampsonErrorJac<double>(E, ri, rj, Ji, Jj);
      // Score at the FINAL (tight) operating threshold — the sweep must rank
      // candidates by their fit at the resolution we actually report.
      const double t2 = options.inlier_thresh_final * options.inlier_thresh_final;
      msac += std::min(r * r, t2) / t2;
    }
  }
  return n_all > 0 ? 1.0 - msac / n_all : 0.0;
}

// ---------------------------------------------------------------------------
// PIPELINE B (user-specified 2026-07-21): projective middle, algebraic focal.
//  4. per-pair {FREE F, distortion} local optimization (focal+center = gauge;
//     F init from the upright pose + gravity: F0 = Uj^T [t]x Ry Ui)
//  4b. MEDIAN the per-pair distortions (per physical camera; shared here)
//  5. global {shared distortion + all F} joint optimization
//  6. median focal via Hartley on the clean Fs; metric upgrade along the
//     (lambda f, lambda c) family; restore (yaw, t) per pair from F + gravity
//  7-10. staged metric refinement (focal -> grav+pose+dist -> all-but-center
//     -> +center) via RunGlobalGravityCalibSampsonImpl with pipeline-2 schedule.
// Focal is never optimized in the flat projective regime - the valley that
// plagued pipeline A never appears.
template <int K>
double RunGravityCalibPipelineB(
    const std::vector<PairObservation>& pairs,
    const std::vector<std::vector<Eigen::Vector2d>>& px1,
    const std::vector<std::vector<Eigen::Vector2d>>& px2,
    std::vector<PairPose>& poses,
    const Eigen::MatrixX3d& center_scale,
    std::vector<Eigen::Vector3d>& gravity,
    const Eigen::MatrixX3d& gravity_prior,
    std::vector<Eigen::Matrix<double, K, 1>>& calib,
    const GravitySampsonOptions& options,
    const Eigen::VectorXd& prior_sigmas,
    const CalibLayout& layout) {
  const int num_nodes = static_cast<int>(gravity.size());
  // Node -> the calib block it shares (#22). One group => bk(n) == 0 for every
  // n, so every generalisation below collapses to the old calib[0] code.
  const auto bk = [&layout](int n) { return layout.block[n]; };
  const bool multi = layout.num_groups() > 1;

  // ---- Step 4: per-pair projective {F, distortion} ------------------------
  std::vector<Eigen::Matrix<double, 9, 1>> Fs(pairs.size());
  std::vector<Eigen::Matrix<double, K, 1>> pair_calib(pairs.size());
  std::vector<char> ok(pairs.size(), 0);
  {
    ThreadPool thread_pool(options.num_threads);
    for (size_t p = 0; p < pairs.size(); ++p) {
      thread_pool.AddTask([&, p]() {
        if (!poses[p].success ||
            static_cast<int>(poses[p].inliers.size()) < options.min_inliers) {
          return;
        }
        const int i = pairs[p].node_i;
        const int j = pairs[p].node_j;
        const Eigen::Matrix3d E0 =
            AlignVectorToY(gravity[j]).transpose() *
            CrossMatrix(poses[p].t) *
            RotationAboutY<double>(poses[p].yaw) * AlignVectorToY(gravity[i]);
        // The variable being optimized is the FUNDAMENTAL on distortion-only
        // rays, so the essential init must be conjugated into that space:
        // E = diag(f,f,1) F diag(f,f,1)  =>  F0 = diag(1/f,1/f,1) E0 diag(1/f,1/f,1).
        const double f0 = calib[i][0];
        const Eigen::Matrix3d Kinv =
            Eigen::Vector3d(1.0 / f0, 1.0 / f0, 1.0).asDiagonal();
        const Eigen::Matrix3d F0 = Kinv * E0 * Kinv;
        Eigen::Matrix<double, 9, 1> F9;
        Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(F9.data()) =
            F0 / F0.norm();
        Eigen::Matrix<double, K, 1> cp = calib[i];
        ceres::Problem problem;
        for (const int k : poses[p].inliers) {
          problem.AddResidualBlock(
              FundamentalCalibSampsonCostFunctor<K>::Create(
                  px1[p][k], px2[p][k], center_scale.row(i).transpose(),
                  center_scale.row(j).transpose()),
              new ceres::CauchyLoss(options.cauchy_scale), F9.data(),
              cp.data());
        }
        problem.SetManifold(F9.data(), new ceres::SphereManifold<9>());
        // PRaDA F10 structure: per pair only a SINGLE division coefficient
        // (c1) is free — higher orders are unidentifiable from one pair and
        // overfit (observed: medians of per-pair c2..c4 were garbage). The
        // full polynomial is fit globally in step 5.
        std::vector<int> fixed = {0, 1, 2};
        for (int m = 4; m < K; ++m) fixed.push_back(m);
        problem.SetManifold(cp.data(), new ceres::SubsetManifold(K, fixed));
        ceres::Solver::Options so;
        so.max_num_iterations = 40;
        so.linear_solver_type = ceres::DENSE_QR;
        so.num_threads = 1;
        so.logging_type = ceres::SILENT;
        ceres::Solver::Summary summary;
        ceres::Solve(so, &problem, &summary);
        if (!summary.IsSolutionUsable()) return;
        Fs[p] = F9;
        pair_calib[p] = cp;
        // RESTORE INLIERS with the model just estimated (PRaDA ImagePair.cpp:78,
        // estimateInliers(f_result.polyA, f_result.polyB)). The incoming
        // poses[p].inliers came from the upright-3pt RANSAC under the ORIGINAL
        // GeoCalib calibration; after this solve the per-pair {F, c1} explains
        // the data better, so the support set must be re-selected -- otherwise
        // every downstream stage is fitted to a stale inlier set.
        {
          const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>
              Fp(Fs[p].data());
          std::vector<int> keep;
          keep.reserve(poses[p].inliers.size());
          const int num = static_cast<int>(px1[p].size());
          const double inv_f = 1.0 / cp[0];  // distortion-only rays
          for (int k = 0; k < num; ++k) {
            Eigen::Vector3d ri, rj;
            Eigen::Matrix<double, 3, 2> Ji, Jj;
            const double pi[2] = {px1[p][k][0], px1[p][k][1]};
            const double pj[2] = {px2[p][k][0], px2[p][k][1]};
            PolynomialDivisionMap<double, K>(pi, center_scale(i, 2), cp.data(),
                                             &ri, &Ji);
            PolynomialDivisionMap<double, K>(pj, center_scale(j, 2), cp.data(),
                                             &rj, &Jj);
            ri[2] *= inv_f; rj[2] *= inv_f;
            Ji(2, 0) *= inv_f; Ji(2, 1) *= inv_f;
            Jj(2, 0) *= inv_f; Jj(2, 1) *= inv_f;
            if (std::abs(SampsonErrorJac<double>(Fp, ri, rj, Ji, Jj)) <=
                options.ransac_thresh) {
              keep.push_back(k);
            }
          }
          if (static_cast<int>(keep.size()) >= options.min_inliers) {
            poses[p].inliers = std::move(keep);
          }
        }
        ok[p] = 1;
      });
    }
    thread_pool.Wait();
  }

  // ---- Step 4b: MEDIAN per-pair distortions (shared camera) ---------------
  int num_ok = 0;
  for (size_t p = 0; p < pairs.size(); ++p) num_ok += ok[p];
  if (num_ok < 3) {
    LOG(WARNING) << "Pipeline B: only " << num_ok
                 << " usable pairs; falling back to metric pipeline.";
    return RunGlobalGravityCalibSampsonImpl<K>(
        pairs, px1, px2, poses, center_scale, gravity, calib, options,
        prior_sigmas);
  }
  {
    // Only c1 was estimated per pair (PRaDA single-lambda); median it.
    // MULTI-CAMERA (#22): step 4 fits ONE lambda per pair for BOTH views, so a
    // cross-camera pair's lambda describes neither lens. Each group's distortion
    // is therefore medianed over its OWN same-camera pairs; a group with too few
    // (a camera that only ever co-observes with other cameras) keeps the global
    // median rather than an unconstrained value. One group => `per[0]` is every
    // pair and this reduces exactly to the old global median.
    std::vector<double> all;
    all.reserve(num_ok);
    std::vector<std::vector<double>> per(num_nodes);
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!ok[p]) continue;
      all.push_back(pair_calib[p][3]);
      const int bi = bk(pairs[p].node_i);
      if (bi == bk(pairs[p].node_j)) per[bi].push_back(pair_calib[p][3]);
    }
    std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
    const double med_all = all[all.size() / 2];
    for (const int r : layout.reps) {
      double med = med_all;
      if (per[r].size() >= 3) {
        std::nth_element(per[r].begin(), per[r].begin() + per[r].size() / 2,
                         per[r].end());
        med = per[r][per[r].size() / 2];
      } else if (multi) {
        LOG(WARNING) << "Pipeline B step 4b: calib group " << r << " has only "
                     << per[r].size()
                     << " same-camera pairs; using the global median";
      }
      calib[r][3] = med;
    }
  }
  {
    std::ostringstream d;
    for (int m = 3; m < K; ++m) d << (m > 3 ? "," : "") << calib[0][m];
    LOG(INFO) << "Pipeline B step 4: " << num_ok << "/" << pairs.size()
              << " pairs; median distortion [" << d.str() << "]";
  }

  // ---- Step 5: global {shared distortion + all F} -------------------------
  for (int round = 0; round < 2; ++round) {
    const double thresh =
        round == 0 ? options.inlier_thresh_first
                   : std::sqrt(options.inlier_thresh_first *
                               options.inlier_thresh_final);
    // Analytic path: per-pair caches filled once per evaluation point by the
    // callback, residual blocks only copy (FundamentalPairAnalytic*Cost).
    const bool analytic = options.use_analytic_sampson;
    std::vector<FundamentalPair<K>> fpairs;
    fpairs.reserve(pairs.size());
    PairCacheEvalCallback<FundamentalPair<K>> fcb(&fpairs, options.num_threads);
    ceres::Problem::Options popt;
    popt.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    if (analytic) popt.evaluation_callback = &fcb;
    ceres::Problem problem(popt);
    auto loss = std::make_unique<ceres::CauchyLoss>(options.cauchy_scale);
    size_t num_res = 0;
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!ok[p]) continue;
      if (analytic) {
        FundamentalPair<K> fp;
        fp.F = Fs[p].data();
        fp.c_i = calib[bk(pairs[p].node_i)].data();
        fp.c_j = calib[bk(pairs[p].node_j)].data();
        fp.shared = (fp.c_i == fp.c_j);
        fp.scale_i = center_scale(pairs[p].node_i, 2);
        fp.scale_j = center_scale(pairs[p].node_j, 2);
        fpairs.push_back(std::move(fp));
      }
      const int i = pairs[p].node_i;
      const int j = pairs[p].node_j;
      const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> F(
          Fs[p].data());
      int added = 0;
      const int num = static_cast<int>(px1[p].size());
      for (int k = 0; k < num; ++k) {
        Eigen::Vector3d ri, rj;
        Eigen::Matrix<double, 3, 2> Ji, Jj;
        const double pi_[2] = {px1[p][k].x(), px1[p][k].y()};
        const double pj_[2] = {px2[p][k].x(), px2[p][k].y()};
        PolynomialDivisionMap<double, K>(pi_, center_scale(i, 2),
                                         calib[bk(i)].data(), &ri, &Ji);
        PolynomialDivisionMap<double, K>(pj_, center_scale(j, 2),
                                         calib[bk(j)].data(), &rj, &Jj);
        // Distortion-only rays: MUST match the space the ceres functor
        // optimizes F in (it scales z and the Jacobian's third row by 1/f).
        // Without this, the support set is thresholded on rᵀFr with
        // r = diag(1,1,f)·r̃ — i.e. on F conjugated by diag(1,1,f), a
        // DIFFERENT bilinear form than the one being optimized.
        {
          // Each view is normalised by ITS OWN focal (#22); one group => both
          // are calib[0][0] and this is the old single inv_f.
          const double inv_fi = 1.0 / calib[bk(i)][0];
          const double inv_fj = 1.0 / calib[bk(j)][0];
          ri[2] *= inv_fi; rj[2] *= inv_fj;
          Ji(2, 0) *= inv_fi; Ji(2, 1) *= inv_fi;
          Jj(2, 0) *= inv_fj; Jj(2, 1) *= inv_fj;
        }
        if (std::abs(SampsonErrorJac<double>(F, ri, rj, Ji, Jj)) > thresh) {
          continue;
        }
        if (analytic) {
          FundamentalPair<K>& fp = fpairs.back();
          fp.px_i.push_back(px1[p][k]);
          fp.px_j.push_back(px2[p][k]);
          ++added;
          continue;
        }
        // Ceres forbids the same parameter block twice in one residual, so
        // same-camera pairs MUST use the single-block functor.
        if (bk(i) == bk(j)) {
          problem.AddResidualBlock(
              FundamentalCalibSampsonCostFunctor<K>::Create(
                  px1[p][k], px2[p][k], center_scale.row(i).transpose(),
                  center_scale.row(j).transpose()),
              loss.get(), Fs[p].data(), calib[bk(i)].data());
        } else {
          problem.AddResidualBlock(
              FundamentalCalibSampsonCostFunctor2<K>::Create(
                  px1[p][k], px2[p][k], center_scale.row(i).transpose(),
                  center_scale.row(j).transpose()),
              loss.get(), Fs[p].data(), calib[bk(i)].data(),
              calib[bk(j)].data());
        }
        ++added;
      }
      if (analytic) {
        if (added == 0) {
          fpairs.pop_back();
        } else {
          // Cost blocks hold &fpairs[.]; reserve() above keeps it stable.
          const FundamentalPair<K>& fp = fpairs.back();
          for (int k = 0; k < added; ++k) {
            if (fp.shared) {
              problem.AddResidualBlock(
                  new FundamentalPairAnalyticSharedCost<K>(&fp, k), loss.get(),
                  fp.F, fp.c_i);
            } else {
              problem.AddResidualBlock(
                  new FundamentalPairAnalyticCost<K>(&fp, k), loss.get(), fp.F,
                  fp.c_i, fp.c_j);
            }
          }
        }
      }
      if (added > 0) {
        problem.SetManifold(Fs[p].data(), new ceres::SphereManifold<9>());
      }
      num_res += added;
    }
    for (const int r : layout.reps) {
      if (!problem.HasParameterBlock(calib[r].data())) continue;
      std::vector<int> fixed = {0, 1, 2};
      problem.SetManifold(calib[r].data(),
                          new ceres::SubsetManifold(K, fixed));
      // Distortion prior (as in the metric global stage): the free Fs absorb
      // a lot, leaving high-order coefficients weakly constrained — anchor
      // them to the step-4b median with the standard distortion sigma.
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<CalibPriorCostFunctor<K>, K, K>(
              new CalibPriorCostFunctor<K>(
                  calib[r], options.focal_prior_rel_sigma,
                  options.dist_prior_sigma,
                  options.center_prior_rel * center_scale(r, 2))),
          nullptr, calib[r].data());
    }
    ceres::Solver::Options so;
    so.max_num_iterations = options.max_solver_iters;
    so.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    if (options.linear_solver == 3) {
      // Every residual touches exactly one F: eliminate them, leaving the
      // calibration blocks.
      so.linear_solver_type = ceres::SPARSE_SCHUR;
      auto* ord = new ceres::ParameterBlockOrdering;
      for (size_t p = 0; p < pairs.size(); ++p)
        if (problem.HasParameterBlock(Fs[p].data()))
          ord->AddElementToGroup(Fs[p].data(), 0);
      for (auto& c : calib)
        if (problem.HasParameterBlock(c.data()))
          ord->AddElementToGroup(c.data(), 1);
      so.linear_solver_ordering.reset(ord);
    }
    so.num_threads = CeresThreads(options.num_threads);
    so.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(so, &problem, &summary);
    std::ostringstream d;
    for (int m = 3; m < K; ++m) d << (m > 3 ? "," : "") << calib[0][m];
    LOG(INFO) << "Pipeline B step 5 round " << round + 1 << " (thr=" << thresh
              << ", " << num_res << " res): dist=[" << d.str() << "]; "
              << (std::getenv("GA_FULL_REPORT") ? summary.FullReport() : summary.BriefReport());
  }
  // Members inherit their group's optimized calibration. One group => exactly
  // the old `for (n = 1..) calib[n] = calib[0];` broadcast.
  ScatterCalib<K>(layout, &calib);

  // ---- Step 6: EXTRACT the focal from the optimized Fs --------------------
  // PRaDA System::estimateCameras (System.cpp:149-176): the focal is DECOMPOSED
  // from each pair's fundamental matrix, then aggregated per physical camera as
  // a plain MEDIAN, then written back with setFocal -- which rescales the WHOLE
  // polynomial by f_new/f_old (PolynomialModel.hpp:325-328), preserving shape.
  //
  // This replaces "keep the GeoCalib focal and correct it with one global
  // scalar". That scalar was unidentifiable under forward motion (kitti360
  // calib error correlates -0.86 with total vehicle turning) and was vetoed by
  // a gate scoring focals with a pinhole K on COLMAP's DB fundamental matrices,
  // which is invalid on fisheye. Per-pair extraction + median has neither
  // problem. See docs/prada_alignment.md.
  //
  // Valid ONLY because step 4/5 estimate F on distortion-only rays, so F is a
  // true fundamental matrix and E = diag(f,f,1) F diag(f,f,1).
  {
    // PER-CAMERA focal pools (#22). Hartley already yields ONE FOCAL PER VIEW,
    // so this needs no new estimator -- only the correct attribution.
    // HartleyFocalFromF(FBtoA) returns (focalA, focalB) with B the RIGHT image.
    // Our F satisfies r_j^T F r_i = 0, so i is the right image and therefore
    //     f->first  = focal of node_j,   f->second = focal of node_i.
    // VERIFIED numerically before use (5 random essentials with distinct
    // f_i != f_j: first == f_j and second == f_i to 4 decimals). The pooled
    // shared-camera version threw both into one bucket and so never depended on
    // this ordering; the per-camera version does, and getting it backwards would
    // silently swap two lenses' focals on a rig.
    std::vector<std::vector<double>> fpool(num_nodes);
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!ok[p]) continue;
      const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> F(
          Fs[p].data());
      const auto f = HartleyFocalFromF(F);
      if (!f) continue;  // principal rays intersect / negative radicand
      // Normalized-coordinate focal; same sanity window as the old pairwise init.
      if (f->second > 0.2 && f->second < 3.0)
        fpool[bk(pairs[p].node_i)].push_back(f->second);
      if (f->first > 0.2 && f->first < 3.0)
        fpool[bk(pairs[p].node_j)].push_back(f->first);
    }
    // EVIDENCE GATE (2026-08-04). The focal is now DERIVED from per-pair Hartley
    // extraction; a median over a handful of pairs is noise, and at small N the
    // shared-calib path also unconditionally enables optimize_focal/center, so
    // there is no anchor left to fall back on -> low-N runaway (measured on the
    // subset sweep: tumvi N=5 gave 23.3px vs 5.1 for the pre-extraction
    // pipeline, while both agree at full scene). Below the threshold, KEEP the
    // GeoCalib focal: it is N-independent and was the old pipeline's anchor.
    // The gate is applied PER CAMERA: a rig where one lens is well covered and
    // another barely observed must keep the GeoCalib anchor for the sparse lens
    // only, not poison the whole rig or ride on the others' evidence.
    for (const int r : layout.reps) {
      std::vector<double>& fvals = fpool[r];
      if (static_cast<int>(fvals.size()) >= options.min_focal_extractions) {
        std::sort(fvals.begin(), fvals.end());
        const double f_new = fvals[fvals.size() / 2];
        const double f_old = calib[r][0];
        const double s = f_new / f_old;
        // PRaDA setFocal: scale focal AND every distortion coefficient together.
        calib[r][0] = f_old * s;
        for (int m = 3; m < K; ++m) calib[r][m] *= s;
        LOG(INFO) << "Pipeline B step 6" << (multi ? " [cam " + std::to_string(r) + "]" : "")
                  << ": focal from " << fvals.size()
                  << " per-pair Hartley extractions: " << f_old * center_scale(r, 2)
                  << "px -> " << calib[r][0] * center_scale(r, 2) << "px (s=" << s
                  << "); restoring (yaw, t) from the optimized Fs";
      } else {
        LOG(WARNING) << "Pipeline B step 6" << (multi ? " [cam " + std::to_string(r) + "]" : "")
                     << ": only " << fvals.size()
                     << " (< " << options.min_focal_extractions << ")"
                     << " usable per-pair focal extractions; keeping f="
                     << calib[r][0] * center_scale(r, 2) << "px";
      }
    }
    ScatterCalib<K>(layout, &calib);
  }


  // Restore (yaw, t) per pair under the gravity alignment. F is a FUNDAMENTAL
  // matrix on distortion-only rays, so first convert it to the essential with
  // the shared focal (PRaDA E_static = calibA F calibB), then
  // E ~ Uj^T [t']x Ry Ui  =>  M = Uj E Ui^T ~ [t']x Ry.
  // E = K_j F K_i (PRaDA E_static = calibA F calibB). One group => both K are
  // diag(calib[0][0], calib[0][0], 1) and this is the old `Kf * F * Kf`.
  const auto Kf_of = [&](int n) -> Eigen::Matrix3d {
    const double f = calib[bk(n)][0];
    return Eigen::Vector3d(f, f, 1.0).asDiagonal();
  };
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!ok[p]) continue;
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> F(
        Fs[p].data());
    Eigen::Matrix3d E = Kf_of(j) * F * Kf_of(i);
    E *= M_SQRT2 / E.norm();  // canonical essential scale: sigma = 1
    const Eigen::Matrix3d M = AlignVectorToY(gravity[j]) * E *
                              AlignVectorToY(gravity[i]).transpose();
    // Extract (yaw, t) from M ~ [t]x Ry(yaw). The previous formula
    //     yaw = atan2(M02 - M20, M00 + M22)
    // is WRONG BY +-90 DEGREES for EVERY input (verified numerically over
    // random poses): for M = [t]x Ry one has M02 - M20 = 2*ty*cos(yaw) and
    // M00 + M22 = -2*ty*sin(yaw), so the two arguments are swapped AND
    // sign-flipped, giving yaw + 90*sign(ty). The offset FLIPS with the sign of
    // ty, so it is not even a constant bias the downstream optimisation could
    // absorb, and the t recovered from A = M Ry^T is then garbage because A is
    // not skew-symmetric. Every pair's rotation entering stage 7 and the metric
    // stages was affected.
    // Correct extraction: atan2(-(M00 + M22), M02 - M20), plus the 180-degree
    // candidate to resolve the E/-E (equivalently t/-t) ambiguity; keep the one
    // whose A = M Ry^T is actually skew-symmetric.
    const double yaw0 = std::atan2(-(M(0, 0) + M(2, 2)), M(0, 2) - M(2, 0));
    double yaw = yaw0;
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    double best_skew = std::numeric_limits<double>::max();
    for (int cand = 0; cand < 2; ++cand) {
      const double y = yaw0 + cand * M_PI;
      const Eigen::Matrix3d A = M * RotationAboutY<double>(y).transpose();
      const double resid = (A + A.transpose()).norm();
      if (resid < best_skew) {
        best_skew = resid;
        yaw = y;
        t = Eigen::Vector3d(0.5 * (A(2, 1) - A(1, 2)),
                            0.5 * (A(0, 2) - A(2, 0)),
                            0.5 * (A(1, 0) - A(0, 1)));
      }
    }
    if (t.norm() < 1e-12) continue;
    t.normalize();
    // CHEIRALITY (task #14): E and -E satisfy the same epipolar constraint, so
    // the SIGN of t is not determined by the decomposition -- only by requiring
    // reconstructed points to lie IN FRONT of both cameras. Without this, ~8-15%
    // of exported translations pointed backwards. Triangulate the pair's inliers
    // for +t and -t (solve [R r1, -r2][d1;d2] = -t) and keep the sign with more
    // positive-depth pairs. Verified exact on 324/324 non-degenerate synthetic
    // poses.
    {
      const Eigen::Matrix3d Rz = RotationAboutY<double>(yaw);
      int votes = 0;
      const auto& inl = poses[p].inliers;
      const int step = std::max<int>(1, static_cast<int>(inl.size()) / 64);
      for (size_t q = 0; q < inl.size(); q += step) {
        const int k = inl[q];
        const Eigen::Vector3d r1 = AlignVectorToY(gravity[i]) * pairs[p].rays1[k];
        const Eigen::Vector3d r2 = AlignVectorToY(gravity[j]) * pairs[p].rays2[k];
        Eigen::Matrix<double, 3, 2> A;
        A.col(0) = Rz * r1;
        A.col(1) = -r2;
        const Eigen::Vector2d d =
            A.colPivHouseholderQr().solve(Eigen::Vector3d(-t));
        if (d(0) > 0 && d(1) > 0) ++votes; else --votes;
      }
      if (votes < 0) t = -t;
    }
    poses[p].yaw = yaw;
    poses[p].t = t.normalized();
  }

  // ---- Step 7 (STAGE 3): global componentwise essential averaging ---------
  // PRaDA System::optimizeEssentialMatricescwise, our gravity variant. The
  // per-pair fundamentals (FIXED) are fitted onto the essential built from
  // {shared gravity, per-pair (yaw, t)}, with the SHARED focal free. The median
  // Hartley focal from step 6 is only the INIT; this joint fit is what removes
  // its bias (PRaDA never ships the median raw). Gravity is anchored to the
  // GeoCalib priors exactly like the metric stages, so the world-yaw gauge and
  // the prior gauge stay pinned.
  if (!options.skip_stage7) {
    ceres::Problem::Options popt;
    popt.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(popt);
    // ONE FREE FOCAL PER CAMERA (#22), indexed by rep slot. One group => a
    // single scalar fg[0], exactly the old `f_shared`.
    std::vector<double> fg(num_nodes, 0.0), fg_init(num_nodes, 0.0);
    for (const int r : layout.reps) fg_init[r] = fg[r] = calib[r][0];
    std::vector<double> yaws(pairs.size());
    std::vector<Eigen::Vector3d> ts(pairs.size());
    int num_terms = 0;
    for (size_t p = 0; p < pairs.size(); ++p) {
      if (!ok[p]) continue;
      const int i = pairs[p].node_i;
      const int j = pairs[p].node_j;
      const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> F(
          Fs[p].data());
      yaws[p] = poses[p].yaw;
      ts[p] = poses[p].t;
      if (bk(i) == bk(j)) {
        problem.AddResidualBlock(
            GravityEssentialAveragingCost<K>::Create(F.eval()),
            nullptr,  // PRaDA optimizeEssentialMatricescwise: no robust loss
            gravity[i].data(), gravity[j].data(), &yaws[p], ts[p].data(),
            &fg[bk(i)]);
      } else {
        // Cross-camera: E = diag(f_j,f_j,1) F diag(f_i,f_i,1), two free focals.
        problem.AddResidualBlock(
            GravityEssentialAveragingCost2<K>::Create(F.eval()),
            nullptr,
            gravity[i].data(), gravity[j].data(), &yaws[p], ts[p].data(),
            &fg[bk(i)], &fg[bk(j)]);
      }
      SetManifold(&problem, ts[p].data(), CreateSphereManifold<3>());
      // GRAVITY IS FIXED HERE. This stage is the analogue of PRaDA's
      // optimizeEssentialMatricescwise, which optimizes ONLY the per-pair model
      // and the per-camera focal -- nothing shared across pairs except focal.
      // Our E is parametrised by gravity + yaw, so leaving gravity free makes a
      // FOCAL-fitting stage silently re-estimate a globally shared quantity from
      // pair residuals: one bad pair perturbs gravity for every pair, and at low
      // N there are too few pairs to pin it. Gravity is refined later, in the
      // metric stages, where the correspondence-level Sampson term constrains it.
      problem.SetParameterBlockConstant(gravity[i].data());
      problem.SetParameterBlockConstant(gravity[j].data());
      ++num_terms;
    }
    if (num_terms >= 3) {
      // (no gravity priors here: gravity is held constant in this stage)
      for (const int r : layout.reps) {
        if (!problem.HasParameterBlock(&fg[r])) continue;
        problem.SetParameterLowerBound(&fg[r], 0, 0.3 * fg_init[r]);
        problem.SetParameterUpperBound(&fg[r], 0, 3.0 * fg_init[r]);
      }
      ceres::Solver::Options so;
      so.max_num_iterations = 100;
      so.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
      so.num_threads = CeresThreads(options.num_threads);
      so.logging_type = ceres::SILENT;
      ceres::Solver::Summary summary;
      ceres::Solve(so, &problem, &summary);
      std::ostringstream fs;
      for (const int r : layout.reps) {
        const double s = fg[r] / fg_init[r];
        calib[r][0] *= s;
        for (int m = 3; m < K; ++m) calib[r][m] *= s;  // setFocal semantics
        fs << (r == layout.reps.front() ? "" : ", ")
           << (multi ? "cam" + std::to_string(r) + " " : "")
           << fg_init[r] * center_scale(r, 2) << "px -> "
           << fg[r] * center_scale(r, 2) << "px (s=" << s << ")";
      }
      ScatterCalib<K>(layout, &calib);
      for (size_t p = 0; p < pairs.size(); ++p) {
        if (!ok[p]) continue;
        poses[p].yaw = yaws[p];
        poses[p].t = ts[p].normalized();
      }
      LOG(INFO) << "Pipeline B step 7 (essential averaging): f " << fs.str()
                << ", " << num_terms << " pairs; " << (std::getenv("GA_FULL_REPORT") ? summary.FullReport() : summary.BriefReport());
    }
  }


  // RESTORE INLIERS after the focal change (PRaDA System::averageEssentials ->
  // reestimateInliers() between optimizations). Step 6 can move the focal by
  // tens of percent (measured: s=0.70 on tumvi/room1, s=0.78 on kitti360
  // drive0004), so the support set selected under the pre-extraction model is
  // stale. Loose threshold here: gather support first, the staged metric
  // schedule anneals it down afterwards.
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (!ok[p]) continue;
    const int i = pairs[p].node_i;
    const int j = pairs[p].node_j;
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Fp(
        Fs[p].data());
    std::vector<int> keep;
    const int num = static_cast<int>(px1[p].size());
    const double inv_fi = 1.0 / calib[bk(i)][0];
    const double inv_fj = 1.0 / calib[bk(j)][0];
    for (int k = 0; k < num; ++k) {
      Eigen::Vector3d ri, rj;
      Eigen::Matrix<double, 3, 2> Ji, Jj;
      const double pi[2] = {px1[p][k][0], px1[p][k][1]};
      const double pj[2] = {px2[p][k][0], px2[p][k][1]};
      PolynomialDivisionMap<double, K>(pi, center_scale(i, 2), calib[i].data(),
                                       &ri, &Ji);
      PolynomialDivisionMap<double, K>(pj, center_scale(j, 2), calib[j].data(),
                                       &rj, &Jj);
      ri[2] *= inv_fi; rj[2] *= inv_fj;
      Ji(2, 0) *= inv_fi; Ji(2, 1) *= inv_fi;
      Jj(2, 0) *= inv_fj; Jj(2, 1) *= inv_fj;
      if (std::abs(SampsonErrorJac<double>(Fp, ri, rj, Ji, Jj)) <=
          options.inlier_thresh_first) {
        keep.push_back(k);
      }
    }
    if (static_cast<int>(keep.size()) >= options.min_inliers) {
      poses[p].inliers = std::move(keep);
    }
  }

  // NOTE: the old steps 6-7 "F<->E consistency" block lived here: a single
  // global focal scale s fitted against the Fs and gated by
  // tools/validate_focal_rescale.py. DELETED 2026-08-02 -- step 6 now extracts
  // the focal per pair (PRaDA System.cpp:149-176) and there is nothing left to
  // rescale globally. s was unidentifiable under forward motion and its gate
  // scored focals with a pinhole K on COLMAP's DB fundamentals, invalid on
  // fisheye. See docs/prada_alignment.md.

  // ---- Steps 8-10: staged metric refinement (pipeline-2 schedule) --------
  return RunGlobalGravityCalibSampsonImpl<K>(pairs, px1, px2, poses,
                                             center_scale, gravity, calib,
                                             options, prior_sigmas);
}

}  // namespace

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
    const Eigen::VectorXd& prior_sigmas) {
  const int num_nodes = static_cast<int>(gravity_prior.rows());
  const int K = static_cast<int>(calib0.cols());
  THROW_CHECK_EQ(calib0.rows(), num_nodes);
  THROW_CHECK_EQ(center_scale.rows(), num_nodes);
  if (prior_sigmas.size() > 0) THROW_CHECK_EQ(prior_sigmas.size(), num_nodes);
  const CalibLayout layout = MakeCalibLayout(options, num_nodes);
  LOG(INFO) << "calib blocks: " << layout.num_groups() << " for " << num_nodes
            << " images"
            << (options.camera_group.empty()
                    ? (options.shared_calib ? " (legacy shared)"
                                            : " (legacy per-image)")
                    : " (per-camera grouping)");

  std::vector<Eigen::Vector3d> gravity(num_nodes);
  for (int n = 0; n < num_nodes; ++n) {
    Eigen::Vector3d g = gravity_prior.row(n).transpose().normalized();
    if (g.y() < 0) g = -g;  // keep in +Y hemisphere (AlignVectorToYDiff safe)
    gravity[n] = g;
  }

  Eigen::MatrixX3d gravity_out(num_nodes, 3);
  Eigen::MatrixXd calib_out = calib0;
  double final_score = 0.0;
  // Per-pair optimized relative poses (only successful pairs), for downstream
  // relative-pose / rotation-averaging evaluation. yaw + t are in the
  // gravity-ALIGNED frame: R_ij = Uj^T Ry(yaw) Ui, t_ij = Uj^T t (Ui =
  // AlignVectorToY(gravity[node_i])).
  Eigen::MatrixXi pair_nodes_out(0, 2);
  Eigen::VectorXd pair_yaw_out(0);
  Eigen::MatrixX3d pair_t_out(0, 3);
  auto emit_poses = [&](const std::vector<PairObservation>& pairs,
                        const std::vector<PairPose>& poses) {
    int cnt = 0;
    for (const auto& pp : poses)
      if (pp.success) ++cnt;
    pair_nodes_out.resize(cnt, 2);
    pair_yaw_out.resize(cnt);
    pair_t_out.resize(cnt, 3);
    int r = 0;
    for (size_t p = 0; p < poses.size(); ++p) {
      if (!poses[p].success) continue;
      pair_nodes_out(r, 0) = pairs[p].node_i;
      pair_nodes_out(r, 1) = pairs[p].node_j;
      pair_yaw_out(r) = poses[p].yaw;
      pair_t_out.row(r) = poses[p].t.transpose();
      ++r;
    }
  };

  auto run = [&](auto kconst) {
    constexpr int KK = decltype(kconst)::value;
    std::vector<Eigen::Matrix<double, KK, 1>> calib(num_nodes);
    for (int n = 0; n < num_nodes; ++n) {
      calib[n] = calib0.row(n).transpose();
    }
    // Build pixel storage + initial rays/Jacobians from calib0.
    std::vector<std::vector<Eigen::Vector2d>> px1(node_i.size());
    std::vector<std::vector<Eigen::Vector2d>> px2(node_i.size());
    std::vector<PairObservation> pairs(node_i.size());
    for (size_t p = 0; p < node_i.size(); ++p) {
      PairObservation& obs = pairs[p];
      obs.node_i = node_i[p];
      obs.node_j = node_j[p];
      const int m = static_cast<int>(pix1[p].rows());  // ALL correspondences
      obs.rays1.resize(m);
      obs.rays2.resize(m);
      obs.J1.resize(m);
      obs.J2.resize(m);
      px1[p].resize(m);
      px2[p].resize(m);
      for (int k = 0; k < m; ++k) {
        px1[p][k] = pix1[p].row(k).transpose();
        px2[p][k] = pix2[p].row(k).transpose();
        const double pi_[2] = {px1[p][k].x(), px1[p][k].y()};
        const double pj_[2] = {px2[p][k].x(), px2[p][k].y()};
        const int i = obs.node_i;
        const int j = obs.node_j;
        PolynomialDivisionMap<double, KK>(
            pi_, center_scale(i, 2), calib[i].data(), &obs.rays1[k], &obs.J1[k]);
        PolynomialDivisionMap<double, KK>(
            pj_, center_scale(j, 2), calib[j].data(), &obs.rays2[k], &obs.J2[k]);
      }
    }

    std::vector<PairPose> poses;
    RunPairwiseGravityStages(pairs, gravity, options, &poses, prior_sigmas);

    // Pipeline B is now MULTI-CAMERA (#22, 2026-08-09). Steps 4b/5/6/7 each key
    // off the calib layout: distortion is medianed per camera over same-camera
    // pairs, step 5 lifts each view by its own block (two-block functor for
    // cross-camera pairs), step 6 attributes Hartley's two focals to the two
    // views, and step 7 gives each camera a free focal. With one group every one
    // of those reduces to the previous calib[0] code, so single-camera scenes
    // are byte-for-byte unchanged -- that equivalence is the regression test.
    //
    // The gate still EXCLUDES legacy per-image mode (camera_group empty and
    // shared_calib false), where MakeCalibLayout puts every image in its own
    // group. Those scenes have always fallen through to pipeline A, and letting
    // them into B now would silently change published results for a case nobody
    // asked for -- multi-group B is opt-in via an explicit camera_group.
    const bool pipeline_b_ok =
        layout.num_groups() == 1 || !options.camera_group.empty();
    if (options.pipeline == 2 && !pipeline_b_ok) {
      LOG(INFO) << "Pipeline B skipped (per-image calibration, "
                << layout.num_groups() << " groups); using pipeline A";
    }
    if (options.pipeline == 2 && pipeline_b_ok) {
      // PIPELINE B: projective middle + Hartley focal + metric refinement.
      LOG(INFO) << "Pipeline B: " << layout.num_groups() << " camera group(s)";
      final_score = RunGravityCalibPipelineB<KK>(
          pairs, px1, px2, poses, center_scale, gravity, gravity_prior,
          calib, options, prior_sigmas, layout);
      {
        ScatterCalib<KK>(layout, &calib);
      }
      for (int n = 0; n < num_nodes; ++n) {
        calib_out.row(n) = calib[n].transpose();
      }
      emit_poses(pairs, poses);
      return;
    }

    // DISABLED per user guidance: the local pairwise stage must FIX the
    // calibration (pose is already refined by RunPairwiseGravityStages with the
    // calib held at its init). Estimating focal per-pair here (distortion pinned
    // at 0) injected a distortion-absorbing focal bias. Calibration is now solved
    // ONLY in the staged global schedule (distortion x2 -> focal -> center).
    if (options.optimize_focal && options.use_hartley_init) {
      // PRaDA focal init (System.cpp + solvers/FocalEstimator): per pair,
      // estimate a FUNDAMENTAL matrix on centered/scale-normalized pixels
      // (robust degensac RANSAC), extract both focals in closed form via
      // Hartley's method, aggregate the survivors' MEDIAN as the focal init.
      // Algebraic — unlike a per-pair Sampson refinement it cannot absorb the
      // (still-unmodelled) distortion into focal. Forward-motion pairs fail
      // Hartley's conditions and simply drop out.
      // Per-pair Sampson refinement of (yaw, t, FOCAL, C1): the first radial
      // coefficient is FREE alongside focal so focal cannot absorb the barrel
      // distortion (the bias that plagued both the focal-only Sampson variant,
      // ~2x high, and Hartley on a distortion-contaminated plain F, ~+15-37%).
      // Gravity fixed; per-pair estimates then aggregated by their MEAN.
      std::vector<std::array<double, 2>> pair_focal(pairs.size());
      std::vector<char> pair_ok(pairs.size(), 0);
      {
        ThreadPool thread_pool(options.num_threads);
        for (size_t p = 0; p < pairs.size(); ++p) {
          thread_pool.AddTask([&, p]() {
            if (!poses[p].success ||
                static_cast<int>(poses[p].inliers.size()) <
                    options.min_inliers) {
              return;
            }
            const int i = pairs[p].node_i;
            const int j = pairs[p].node_j;
            double yaw = poses[p].yaw;
            Eigen::Vector3d t = poses[p].t;
            Eigen::Vector3d gi = gravity[i];
            Eigen::Vector3d gj = gravity[j];
            Eigen::Matrix<double, KK, 1> ci = calib[i];
            Eigen::Matrix<double, KK, 1> cj = calib[j];
            ceres::Problem problem;
            for (const int k : poses[p].inliers) {
              problem.AddResidualBlock(
                  GravityCalibSampsonCostFunctor<KK>::Create(
                      px1[p][k], px2[p][k], center_scale.row(i).transpose(),
                      center_scale.row(j).transpose()),
                  new ceres::CauchyLoss(options.cauchy_scale), gi.data(),
                  gj.data(), &yaw, t.data(), ci.data(), cj.data());
            }
            problem.SetParameterBlockConstant(gi.data());
            problem.SetParameterBlockConstant(gj.data());
            SetManifold(&problem, t.data(), CreateSphereManifold<3>());
            // Free ONLY focal (0) and the first radial coeff (3); center and
            // higher-order coeffs are unidentifiable from a single pair.
            std::vector<int> fixed;
            for (int m = 1; m < KK; ++m)
              if (m != 3) fixed.push_back(m);
            problem.SetManifold(ci.data(),
                                new ceres::SubsetManifold(KK, fixed));
            problem.SetManifold(cj.data(),
                                new ceres::SubsetManifold(KK, fixed));
            ceres::Solver::Options so;
            so.max_num_iterations = 50;
            so.linear_solver_type = ceres::DENSE_QR;
            so.num_threads = 1;  // parallelism comes from the pool
            so.logging_type = ceres::SILENT;
            ceres::Solver::Summary summary;
            ceres::Solve(so, &problem, &summary);
            if (!summary.IsSolutionUsable()) return;
            const double fi_ = ci[0], fj_ = cj[0];
            // Sanity range in normalized units (f/scale): FOV ~ 25..170 deg.
            if (fi_ < 0.2 || fi_ > 3.0 || fj_ < 0.2 || fj_ > 3.0) return;
            pair_focal[p] = {fi_, fj_};
            pair_ok[p] = 1;
          });
        }
        thread_pool.Wait();
      }

      int num_ok = 0;
      int num_applied = 0;
      double med_f = 0.0, mean_f = 0.0;
      if (!options.camera_group.empty()) {
        // PER-CAMERA grouping (#22): one focal pool per physical camera. A
        // group IS a shared camera, so it uses the SHARED aggregator (mean,
        // >=6 estimates), applied to that group's images only -- not one pool
        // for the whole rig (which mixes two lenses) and not one pool per image
        // (which throws away the sharing). The two legacy branches below are
        // left byte-for-byte intact so camera_group="" reproduces old runs.
        std::vector<std::vector<double>> est(num_nodes);  // indexed by rep slot
        for (size_t p = 0; p < pairs.size(); ++p) {
          if (!pair_ok[p]) continue;
          est[layout.block[pairs[p].node_i]].push_back(pair_focal[p][0]);
          est[layout.block[pairs[p].node_j]].push_back(pair_focal[p][1]);
          ++num_ok;
        }
        std::vector<double> all;
        for (const int r : layout.reps) {
          all.insert(all.end(), est[r].begin(), est[r].end());
          if (est[r].size() < 6) continue;  // too few: keep this camera's init
          double m = 0.0;
          for (const double f : est[r]) m += f;
          m /= est[r].size();
          calib[r][0] = m;
        }
        // Members must see their representative's focal: the pipeline-A entry
        // below reads calib[i]/calib[j] by NODE index to build the initial rays.
        ScatterCalib<KK>(layout, &calib);
        for (int n = 0; n < num_nodes; ++n) {
          if (est[layout.block[n]].size() >= 6) ++num_applied;
        }
        if (!all.empty()) {
          for (const double f : all) mean_f += f;
          mean_f /= all.size();
          std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
          med_f = all[all.size() / 2];
        }
      } else if (options.shared_calib) {
        std::vector<double> all;
        for (size_t p = 0; p < pairs.size(); ++p) {
          if (!pair_ok[p]) continue;
          all.push_back(pair_focal[p][0]);
          all.push_back(pair_focal[p][1]);
          ++num_ok;
        }
        if (all.size() >= 6) {
          for (const double f : all) mean_f += f;
          mean_f /= all.size();
          std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
          med_f = all[all.size() / 2];
          // MEAN focal (user-specified aggregation) as the shared init.
          for (int n = 0; n < num_nodes; ++n) calib[n][0] = mean_f;
          num_applied = num_nodes;
        }
      } else {
        std::vector<std::vector<double>> est(num_nodes);
        for (size_t p = 0; p < pairs.size(); ++p) {
          if (!pair_ok[p]) continue;
          est[pairs[p].node_i].push_back(pair_focal[p][0]);
          est[pairs[p].node_j].push_back(pair_focal[p][1]);
          ++num_ok;
        }
        for (int n = 0; n < num_nodes; ++n) {
          if (est[n].size() < 3) continue;  // too few estimates: keep init
          std::nth_element(est[n].begin(), est[n].begin() + est[n].size() / 2,
                           est[n].end());
          calib[n][0] = est[n][est[n].size() / 2];
          ++num_applied;
        }
      }
      LOG(INFO) << "Hartley pairwise focal: " << num_ok << "/" << pairs.size()
                << " pairs usable, applied to " << num_applied << "/"
                << num_nodes << " images"
                << (num_applied > 0 && options.shared_calib
                        ? " (median f=" +
                              std::to_string(med_f * center_scale(0, 2)) +
                              "px, mean f=" +
                              std::to_string(mean_f * center_scale(0, 2)) + "px)"
                        : "");
    }

    final_score = RunGlobalGravityCalibSampsonImpl<KK>(
        pairs, px1, px2, poses, center_scale, gravity, calib, options,
        prior_sigmas);
    // Scatter each group's optimized block onto its members. Reduces exactly to
    // the old `calib[n] = calib[0]` broadcast when there is one group, and to a
    // no-op when every image is its own group.
    ScatterCalib<KK>(layout, &calib);
    for (int n = 0; n < num_nodes; ++n) {
      calib_out.row(n) = calib[n].transpose();
    }
    emit_poses(pairs, poses);
  };

  // K = 3 (focal + cx + cy) + P distortion coeffs. K=7 is the standard
  // even-power model (P=4, up to r^8). K>=4 required (>=1 distortion coeff).
  switch (K) {
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    default: LOG(FATAL) << "Unsupported calibration size K=" << K
                        << " (need K>=4: focal + cx + cy + >=1 coeff)";
  }

  for (int n = 0; n < num_nodes; ++n) {
    gravity_out.row(n) = gravity[n].transpose();
  }
  return {gravity_out, calib_out, final_score,
          pair_nodes_out, pair_yaw_out, pair_t_out};
}

}  // namespace gravity_averaging
