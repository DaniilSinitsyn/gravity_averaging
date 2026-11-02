// Gate for the per-pair radial fundamental matrix estimator: synthesise a
// distorted pair with the division model, add pixel noise and outliers, and
// check that Fr round-trips to the true division coefficient and that the
// recovered 3x3 block is the true F up to scale.
#include "gravity_averaging/rda/estimator.h"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

using namespace gravity_averaging::rda;

namespace {

// Division model forward map: undistorted normalised point -> distorted pixel.
// u = [x, y, 1 + xi r^2] with r in NORMALISED units, so the distorted point is
// x_d solving x_u = x_d / (1 + xi |x_d|^2). Solve the scalar radial equation.
bool Distort(const Eigen::Vector2d& xu, double xi, Eigen::Vector2d* xd) {
  const double ru = xu.norm();
  if (ru < 1e-12) {
    *xd = xu;
    return true;
  }
  // ru = rd / (1 + xi rd^2)  =>  xi*ru*rd^2 - rd + ru = 0
  const double a = xi * ru, b = -1.0, c = ru;
  double rd;
  if (std::abs(a) < 1e-12) {
    rd = ru;
  } else {
    const double disc = b * b - 4 * a * c;
    if (disc < 0) return false;
    const double r1 = (-b - std::sqrt(disc)) / (2 * a);
    const double r2 = (-b + std::sqrt(disc)) / (2 * a);
    rd = (r1 > 0 && (r2 <= 0 || r1 < r2)) ? r1 : r2;
    if (rd <= 0) return false;
  }
  *xd = xu * (rd / ru);
  return true;
}

}  // namespace

int main() {
  std::mt19937 rng(11);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(-1.0, 1.0);

  const double scale = 960.0;        // max(w, h)
  const double f_true = 0.6 * scale;  // pixels
  const double xi_true = -0.25;       // normalised units
  const double noise_px = 0.5;
  int failures = 0;

  for (double outlier_frac : {0.0, 0.3}) {
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.25, Eigen::Vector3d(0.2, 1.0, 0.1).normalized())
            .toRotationMatrix();
    const Eigen::Vector3d t(0.9, 0.1, 0.2);
    Eigen::Matrix3d tx;
    tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
    const Eigen::Matrix3d E = tx * R;
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    K(0, 0) = K(1, 1) = f_true;
    const Eigen::Matrix3d Kinv = K.inverse();
    Eigen::Matrix3d F_px = Kinv.transpose() * E * Kinv;
    F_px /= F_px.norm();

    const int num_points = 500;
    Mat x1(num_points, 2), x2(num_points, 2);
    int m = 0;
    for (int p = 0; p < num_points && m < num_points; ++p) {
      const Eigen::Vector3d X(2.0 * U(rng), 2.0 * U(rng), 4.0 + 2.0 * U(rng));
      const Eigen::Vector3d Y = R * X + t;
      if (Y.z() < 0.5) continue;
      // Pinhole pixels, then distort in normalised units.
      Eigen::Vector2d u1(f_true * X.x() / X.z(), f_true * X.y() / X.z());
      Eigen::Vector2d u2(f_true * Y.x() / Y.z(), f_true * Y.y() / Y.z());
      Eigen::Vector2d d1, d2;
      if (!Distort(u1 / scale, xi_true, &d1)) continue;
      if (!Distort(u2 / scale, xi_true, &d2)) continue;
      d1 *= scale;
      d2 *= scale;
      if (d1.cwiseAbs().maxCoeff() > 0.5 * scale) continue;
      if (d2.cwiseAbs().maxCoeff() > 0.5 * scale) continue;
      d1 += noise_px * Eigen::Vector2d(N(rng), N(rng));
      d2 += noise_px * Eigen::Vector2d(N(rng), N(rng));
      x1.row(m) = d1.transpose();
      x2.row(m) = d2.transpose();
      ++m;
    }
    x1.conservativeResize(m, 2);
    x2.conservativeResize(m, 2);

    const int num_outliers = static_cast<int>(outlier_frac * m);
    for (int k = 0; k < num_outliers; ++k) {
      x2.row(k) << 0.45 * scale * U(rng), 0.45 * scale * U(rng);
    }

    const PairEstimate est = EstimateRadialFundamental(x1, x2, scale, 1);

    const double exi = std::abs(est.xi - xi_true);
    // Sign/scale-free comparison of the 3x3 block, in normalised units.
    Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
    S(0, 0) = S(1, 1) = scale;
    Eigen::Matrix3d F_ref = S.transpose() * F_px * S;
    F_ref /= F_ref.norm();
    Eigen::Matrix3d F_est = est.F / est.F.norm();
    const double eF = std::min((F_est - F_ref).norm(), (F_est + F_ref).norm());
    // Fr must reproduce the coefficient it was built from.
    const double rt =
        std::abs(CoeffsFromRadialF(est.Fr, 1, /*left=*/true)[0] - est.xi);

    // Tolerance per case. Clean data pins xi to ~4e-3. With 30% gross
    // outliers RANSAC still recovers the right support set (inlier ratio comes
    // back at 0.70) but the refinement on it leaves ~0.03 absolute, i.e. ~13%
    // of xi, from a SINGLE pair -- which is the point of Eq. (14): the
    // averaging over pairs is what tightens this, not the per-pair estimate.
    const double xi_tol = outlier_frac > 0.0 ? 0.05 : 0.01;
    const double F_tol = outlier_frac > 0.0 ? 0.05 : 0.02;
    const bool ok = est.success && exi < xi_tol && eF < F_tol && rt < 1e-6;
    if (!ok) ++failures;
    std::printf(
        "  outliers %3.0f%%  n=%d  inliers %d/%d (%.2f)  xi=%.4f (e=%.1e)  "
        "|dF|=%.1e  Fr round-trip=%.1e  %s\n",
        100 * outlier_frac, 1, est.num_inliers, m, est.inlier_ratio, est.xi,
        exi, eF, rt, ok ? "ok" : "FAIL");
  }

  // Linear estimator: exact at every n, and the degradation with noise is the
  // point of the extension, so the tolerances widen with n deliberately.
  // The per-pair stage is n = 1 only, so that is all this gate covers. The
  // n > 1 behaviour lives in the averaging and belongs in the averaging gate.

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall gates passed\n", failures);
  return failures ? 1 : 0;
}
