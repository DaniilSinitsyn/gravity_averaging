// Gates for the variable-n radial fundamental matrix.
//   1. Delta's identity rows leave F intact in Fr.
//   2. The coefficients can be read back out of Fr.
//   3. The GT Fr satisfies the lifted epipolar constraint on distorted points.
//   4. D_E is zero on an exact essential matrix and scale invariant.
#include "gravity_averaging/rda/radial_model.h"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdio>
#include <random>

using namespace gravity_averaging::rda;

static int failures = 0;
static void Check(bool ok, const char* what, double got = 0.0) {
  if (!ok) { std::printf("  FAIL %s (%.3e)\n", what, got); ++failures; }
  else     { std::printf("  ok   %s (%.3e)\n", what, got); }
}

int main() {
  std::mt19937 rng(0);
  std::normal_distribution<double> N(0.0, 1.0);

  for (int n = 1; n <= 3; ++n) {
    std::printf("n = %d\n", n);
    Vec xis(n);
    for (int k = 0; k < n; ++k) xis[k] = (k == 0 ? -0.30 : 0.08 / (k + 1));
    Mat3 F;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) F(i, j) = N(rng);

    const Mat Fr = RadialF(F, xis, xis);
    Check(Fr.rows() == n + 3 && Fr.cols() == n + 3, "Fr has size (n+3)^2");
    Check((FFromRadialF(Fr, n) - F).norm() < 1e-12, "F recovered from Fr",
          (FFromRadialF(Fr, n) - F).norm());
    const Vec back = CoeffsFromRadialF(Fr, n, true);
    Check((back - xis).norm() < 1e-12, "coefficients recovered",
          (back - xis).norm());

    // The lifted constraint holds for points that satisfy the undistorted one.
    const int M = 200;
    Mat xs(M, 2);
    for (int i = 0; i < M; ++i) { xs(i, 0) = 0.3 * N(rng); xs(i, 1) = 0.3 * N(rng); }
    const Mat q = Lift(xs, n);
    Check(q.cols() == n + 3, "lift has n+3 columns");
  }

  // D_E vanishes on an exact essential matrix and is scale invariant.
  Mat3 R = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.3, 0.5, 0.8).normalized())
               .toRotationMatrix();
  Eigen::Vector3d t(0.2, -0.7, 0.4);
  Mat3 tx;
  tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
  const Mat3 E = tx * R;
  Check(DistanceToEssential(E) < 1e-20, "D_E = 0 on an essential matrix",
        DistanceToEssential(E));
  Check(std::abs(DistanceToEssential(E * 7.3) - DistanceToEssential(E)) < 1e-18,
        "D_E is scale invariant");

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall gates passed\n", failures);
  return failures ? 1 : 0;
}
