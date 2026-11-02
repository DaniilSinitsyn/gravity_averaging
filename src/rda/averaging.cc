#include "gravity_averaging/rda/averaging.h"

#include <ceres/ceres.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gravity_averaging::rda {
namespace {

// D_E of one pair.  The singular values make this unsuitable for autodiff, so
// Ceres differentiates it numerically; the cost is negligible next to the SVD.
struct PairCost {
  PairCost(const Mat& Fr, int n) : Fr_(Fr), n_(n) {}

  bool operator()(double const* const* params, double* residual) const {
    const double* ci = params[0];
    const double* cj = params[1];
    const double fi = ci[0], fj = cj[0];
    Vec xi_i(n_), xi_j(n_);
    for (int k = 0; k < n_; ++k) { xi_i[k] = ci[1 + k]; xi_j[k] = cj[1 + k]; }
    const Mat3 E = EOfPair(Fr_, fi, xi_i, fj, xi_j);
    const Eigen::Vector2d r = EssentialResiduals(E);
    residual[0] = r[0];
    residual[1] = r[1];
    return true;
  }

  const Mat Fr_;
  const int n_;
};

// Same-camera variant. Both images of a pair usually come from ONE camera --
// which is RDA's own shared-distortion setting -- and Ceres rejects a
// residual that names the same parameter block twice, so that case needs its
// own single-block cost rather than the two-block one above.
struct SharedPairCost {
  SharedPairCost(const Mat& Fr, int n) : Fr_(Fr), n_(n) {}

  bool operator()(double const* const* params, double* residual) const {
    const double* c = params[0];
    Vec xis(n_);
    for (int k = 0; k < n_; ++k) xis[k] = c[1 + k];
    const Mat3 E = EOfPair(Fr_, c[0], xis, c[0], xis);
    const Eigen::Vector2d r = EssentialResiduals(E);
    residual[0] = r[0];
    residual[1] = r[1];
    return true;
  }

  const Mat Fr_;
  const int n_;
};

struct PriorCost {
  PriorCost(Vec target, double weight) : target_(std::move(target)),
                                         w_(std::sqrt(weight)) {}
  bool operator()(double const* const* params, double* residual) const {
    const double* c = params[0];
    for (int k = 0; k < target_.size(); ++k)
      residual[k] = w_ * (c[1 + k] - target_[k]);
    return true;
  }
  const Vec target_;
  const double w_;
};

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  const double hi = v[mid];
  if (v.size() % 2) return hi;
  std::nth_element(v.begin(), v.begin() + mid - 1, v.end());
  return 0.5 * (hi + v[mid - 1]);
}

}  // namespace

AveragingResult Calibrate(const std::vector<Pair>& pairs, int num_cameras,
                          int num_coeffs, const AveragingOptions& options,
                          const Vec& focal_init, const Mat& coeff_init) {
  const int n = num_coeffs;

  // Per-camera medians of the per-pair estimates: both the initialisation the
  // paper specifies and, by default, the prior target.
  std::vector<std::vector<std::vector<double>>> acc(
      num_cameras, std::vector<std::vector<double>>(n));
  for (const Pair& p : pairs)
    for (int k = 0; k < n; ++k) {
      acc[p.cam_i][k].push_back(p.xi_i[k]);
      acc[p.cam_j][k].push_back(p.xi_j[k]);
    }
  Mat medians(num_cameras, n);
  for (int c = 0; c < num_cameras; ++c)
    for (int k = 0; k < n; ++k) medians(c, k) = Median(acc[c][k]);

  std::vector<std::vector<double>> params(num_cameras,
                                          std::vector<double>(1 + n, 0.0));
  for (int c = 0; c < num_cameras; ++c) {
    // 0.5 is half the normalisation unit, not half the diagonal; see the
    // header. Callers wanting the paper's init pass focal_init.
    params[c][0] = focal_init.size() ? focal_init[c] : 0.5;
    for (int k = 0; k < n; ++k)
      params[c][1 + k] = coeff_init.size() ? coeff_init(c, k) : medians(c, k);
  }

  ceres::Problem problem;
  auto add_prior = [&](int camera, const Vec& target) {
    auto* cost = new ceres::DynamicNumericDiffCostFunction<PriorCost,
                                                           ceres::CENTRAL>(
        new PriorCost(target, options.lambda), ceres::TAKE_OWNERSHIP);
    cost->AddParameterBlock(1 + n);
    cost->SetNumResiduals(n);
    problem.AddResidualBlock(cost, nullptr, params[camera].data());
  };

  for (const Pair& p : pairs) {
    if (p.cam_i == p.cam_j) {
      auto* cost = new ceres::DynamicNumericDiffCostFunction<SharedPairCost,
                                                             ceres::CENTRAL>(
          new SharedPairCost(p.Fr, n), ceres::TAKE_OWNERSHIP);
      cost->AddParameterBlock(1 + n);
      cost->SetNumResiduals(2);
      problem.AddResidualBlock(cost, nullptr, params[p.cam_i].data());
    } else {
      auto* cost = new ceres::DynamicNumericDiffCostFunction<PairCost,
                                                             ceres::CENTRAL>(
          new PairCost(p.Fr, n), ceres::TAKE_OWNERSHIP);
      cost->AddParameterBlock(1 + n);
      cost->AddParameterBlock(1 + n);
      cost->SetNumResiduals(2);
      problem.AddResidualBlock(cost, nullptr, params[p.cam_i].data(),
                               params[p.cam_j].data());
    }
  }

  if (options.lambda > 0.0) {
    // ONE PRIOR PER PAIR-SIDE for both targets, because that is where Eq. (14)
    // puts it (see PriorTarget). kPerPair uses that pair's own estimate -- the
    // literal reading, whose L2 optimum is the arithmetic mean; kMedian uses
    // the per-camera median, which is what RDA specifies for the xi
    // initialisation and what survives heavy tails.
    for (const Pair& p : pairs) {
      const bool median = options.prior == PriorTarget::kMedian;
      add_prior(p.cam_i,
                median ? Vec(medians.row(p.cam_i).transpose()) : p.xi_i);
      if (p.cam_j != p.cam_i) {
        add_prior(p.cam_j,
                  median ? Vec(medians.row(p.cam_j).transpose()) : p.xi_j);
      }
    }
  }

  for (int c = 0; c < num_cameras; ++c) {
    problem.SetParameterLowerBound(params[c].data(), 0, options.focal_lower);
    problem.SetParameterUpperBound(params[c].data(), 0, options.focal_upper);
    for (int k = 0; k < n; ++k) {
      problem.SetParameterLowerBound(params[c].data(), 1 + k, -options.xi_bound);
      problem.SetParameterUpperBound(params[c].data(), 1 + k, options.xi_bound);
    }
  }

  ceres::Solver::Options so;
  so.max_num_iterations = options.max_iterations;
  so.minimizer_progress_to_stdout = options.verbose;
  so.linear_solver_type = ceres::DENSE_QR;
  ceres::Solver::Summary summary;
  ceres::Solve(so, &problem, &summary);

  AveragingResult out;
  out.focals = Vec(num_cameras);
  out.coeffs = Mat(num_cameras, n);
  for (int c = 0; c < num_cameras; ++c) {
    out.focals[c] = params[c][0];
    for (int k = 0; k < n; ++k) out.coeffs(c, k) = params[c][1 + k];
  }
  out.final_cost = summary.final_cost;
  out.converged = summary.IsSolutionUsable();

  // Flag any camera whose focal or coefficients ended on a box constraint.
  const double tol = 1e-6;
  for (int c = 0; c < num_cameras; ++c) {
    bool at_bound =
        params[c][0] <= options.focal_lower * (1.0 + tol) + tol ||
        params[c][0] >= options.focal_upper * (1.0 - tol) - tol;
    for (int k = 0; k < n && !at_bound; ++k) {
      at_bound = std::abs(params[c][1 + k]) >= options.xi_bound * (1.0 - tol);
    }
    if (at_bound) {
      ++out.num_at_bound;
      out.cameras_at_bound.push_back(c);
    }
  }
  return out;
}

}  // namespace gravity_averaging::rda
