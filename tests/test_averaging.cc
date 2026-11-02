// Gate for Eq. (14): recover focal and division coefficients from exact Fr,
// starting from the paper's own initialisation (f = half the image diagonal).
#include "gravity_averaging/rda/averaging.h"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <random>

using namespace gravity_averaging::rda;

int main() {
  std::mt19937 rng(0);
  std::normal_distribution<double> N(0.0, 1.0);
  int failures = 0;

  for (int n = 1; n <= 2; ++n) {
    for (double f_true : {0.9, 2.5}) {
      Vec xis(n);
      for (int k = 0; k < n; ++k) xis[k] = (k == 0 ? -0.30 : 0.08);

      const int num_cams = 5;
      std::vector<Mat3> Rs(num_cams);
      std::vector<Eigen::Vector3d> ts(num_cams);
      for (int c = 0; c < num_cams; ++c) {
        Rs[c] = Eigen::AngleAxisd(0.4 * N(rng),
                                  Eigen::Vector3d(N(rng), N(rng), N(rng))
                                      .normalized()).toRotationMatrix();
        ts[c] = Eigen::Vector3d(N(rng), N(rng), N(rng));
      }

      std::vector<Pair> pairs;
      for (int i = 0; i < num_cams; ++i)
        for (int j = i + 1; j < num_cams; ++j) {
          const Mat3 R = Rs[j] * Rs[i].transpose();
          const Eigen::Vector3d t = ts[j] - R * ts[i];
          Mat3 tx;
          tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
          const Mat3 E = tx * R;
          const Mat3 K = KOf(f_true);
          const Mat3 F = K.inverse().transpose() * E * K.inverse();
          pairs.push_back({i, j, RadialF(F, xis, xis), xis, xis});
        }

      AveragingOptions opt;
      opt.lambda = 1e-6;   // exact Fr: let the data term carry it
      const AveragingResult r = Calibrate(pairs, num_cams, n, opt);

      const double ef = std::abs(r.focals[0] / f_true - 1.0);
      const double exi = (r.coeffs.row(0).transpose() - xis).cwiseAbs().maxCoeff();
      const bool ok = ef < 0.01 && exi < 0.01;
      if (!ok) ++failures;
      std::printf("  n=%d f_true=%.1f -> f=%.4f (e=%.1e)  xi=%.4f (e=%.1e)  %s\n",
                  n, f_true, r.focals[0], ef, r.coeffs(0, 0), exi,
                  ok ? "ok" : "FAIL");
    }
  }
  // Single camera: every pair names the SAME parameter block on both sides.
  // This is RDA's own shared-distortion setting and the common case on a real
  // database, and it needs its own cost -- Ceres rejects a residual that lists
  // one parameter block twice. Both prior targets are exercised.
  for (const PriorTarget target : {PriorTarget::kMedian, PriorTarget::kPerPair}) {
    const int n = 1;
    const double f_true = 1.1;
    Vec xis(n);
    xis[0] = -0.26;

    const int num_views = 6;
    std::vector<Mat3> Rs(num_views);
    std::vector<Eigen::Vector3d> ts(num_views);
    for (int c = 0; c < num_views; ++c) {
      Rs[c] = Eigen::AngleAxisd(0.4 * N(rng),
                                Eigen::Vector3d(N(rng), N(rng), N(rng))
                                    .normalized()).toRotationMatrix();
      ts[c] = Eigen::Vector3d(N(rng), N(rng), N(rng));
    }
    std::vector<Pair> pairs;
    for (int i = 0; i < num_views; ++i)
      for (int j = i + 1; j < num_views; ++j) {
        const Mat3 R = Rs[j] * Rs[i].transpose();
        const Eigen::Vector3d t = ts[j] - R * ts[i];
        Mat3 tx;
        tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
        const Mat3 K = KOf(f_true);
        const Mat3 F = K.inverse().transpose() * (tx * R) * K.inverse();
        // cam 0 on BOTH sides: one physical camera for every view.
        pairs.push_back({0, 0, RadialF(F, xis, xis), xis, xis});
      }

    AveragingOptions opt;
    opt.lambda = 1e-6;
    opt.prior = target;
    const AveragingResult r = Calibrate(pairs, /*num_cameras=*/1, n, opt);
    const double ef = std::abs(r.focals[0] / f_true - 1.0);
    const double exi = std::abs(r.coeffs(0, 0) - xis[0]);
    const bool ok = r.converged && ef < 0.01 && exi < 0.01;
    if (!ok) ++failures;
    std::printf("  shared camera, prior=%-7s -> f=%.4f (e=%.1e)  xi=%.4f "
                "(e=%.1e)  %s\n",
                target == PriorTarget::kMedian ? "median" : "per-pair",
                r.focals[0], ef, r.coeffs(0, 0), exi, ok ? "ok" : "FAIL");
  }

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall gates passed\n", failures);
  return failures ? 1 : 0;
}
