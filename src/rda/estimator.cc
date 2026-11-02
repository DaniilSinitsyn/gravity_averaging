#include "gravity_averaging/rda/estimator.h"

#include <PoseLib/robust.h>

#include <Eigen/SVD>
#include <algorithm>
#include <limits>
#include <numeric>
#include <random>

namespace gravity_averaging::rda {

PairEstimate EstimateRadialFundamental(const Eigen::Ref<const Mat>& x1,
                                       const Eigen::Ref<const Mat>& x2,
                                       double scale, int num_coeffs,
                                       const EstimatorOptions& options) {
  PairEstimate out;
  out.Fr = Mat::Zero(num_coeffs + 3, num_coeffs + 3);
  out.F = Mat3::Zero();
  if (x1.rows() != x2.rows() || x1.rows() < 9 || scale <= 0.0) return out;

  std::vector<Eigen::Vector2d> p1(x1.rows()), p2(x2.rows());
  for (Eigen::Index i = 0; i < x1.rows(); ++i) {
    p1[i] = Eigen::Vector2d(x1(i, 0), x1(i, 1));
    p2[i] = Eigen::Vector2d(x2(i, 0), x2(i, 1));
  }

  poselib::RelativePoseOptions opt;
  opt.max_error = options.max_epipolar_error_px;
  opt.ransac.max_iterations = options.max_iterations;
  opt.ransac.min_iterations = options.min_iterations;
  opt.ransac.success_prob = options.success_prob;
  opt.ransac.seed = options.seed;

  poselib::ProjectiveImagePair result;
  std::vector<char> inliers;
  const poselib::RansacStats stats = poselib::estimate_shared_rd_fundamental(
      p1, p2, /*ks=*/{}, opt, &result, &inliers);

  out.num_inliers = stats.num_inliers;
  out.inlier_ratio = stats.inlier_ratio;
  out.inlier_mask = inliers;
  if (stats.num_inliers < 9) return out;

  // PoseLib returns the model in centred pixels; renormalise to scale = 1.
  //   x_norm = x_px / scale  =>  F_norm = S^T F_px S,  S = diag(s, s, 1)
  //   r_norm = r_px / scale  =>  xi_norm = k_px * scale^2
  Mat3 S = Mat3::Identity();
  S(0, 0) = scale;
  S(1, 1) = scale;
  out.F = S.transpose() * result.F * S;
  out.F /= out.F.norm();

  // The 1-parameter division coefficient PoseLib shares between both cameras.
  const std::vector<double>& params1 = result.camera1.params;
  const double k_px = params1.empty() ? 0.0 : params1.back();
  out.xi = k_px * scale * scale;

  Vec xis = Vec::Zero(num_coeffs);
  xis[0] = out.xi;  // xis[0] is xi_1, the coefficient of r^2 (see Delta)
  out.coeffs = xis;
  out.Fr = RadialF(out.F, xis, xis);
  out.success = true;
  return out;
}

}  // namespace gravity_averaging::rda
