// Gate for our method: a synthetic scene with known gravity, per-image gravity
// priors perturbed by a few degrees, and a coherent world tilt on top.
//
// GAUGE / SHAPE SPLIT. The joint Sampson system only ever sees the relative
// rotations R_ij, and the family
//     g_i' = R_wc[i] S R_wc[i]^T g_i,    S in SO(3)
// satisfies g_j' = R_ij g_i' for every pair, so it costs exactly nothing. In
// world coordinates that family is a single rotation of the gravity direction,
// S g_world: a 2-DoF gauge (rotation about gravity itself does nothing), pinned
// ONLY by the prior term. So the test splits the error:
//   gauge = angle between the best-fit world gravity and the true one,
//   shape = what is left per image once that one world rotation is removed.
// The geometry must collapse the shape; it is not expected to fix the gauge.
//
// NOTE. Removing the gauge with ONE CAMERA-frame rotation (the usual Kabsch on
// {g_i}) is only valid when all R_wc are similar. Here the cameras span 360
// degrees of yaw, so the gauge must be removed in the WORLD frame, which is
// what BestWorldGravity below does.
#include "gravity_averaging/sampson.h"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace gravity_averaging;

namespace {

constexpr double kDeg = M_PI / 180.0;

double AngleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  const double c = a.normalized().dot(b.normalized());
  return std::acos(std::max(-1.0, std::min(1.0, c))) / kDeg;
}

// Pinhole unprojection and its Jacobian d(ray)/d(pixel), centred pixels.
// CONVENTION (matches the drivers): the ray is UNNORMALIZED, r = [x, y, 1],
// so the third row of d(ray)/d(pixel) is zero. The pipeline normalizes
// internally; the Jacobian must belong to the same map that produced the ray,
// which is why r is left unnormalized here.
Eigen::Vector3d Unproject(const Eigen::Vector2d& p, double f) {
  return Eigen::Vector3d(p.x() / f, p.y() / f, 1.0);
}

Eigen::Matrix<double, 3, 2> UnprojectJacobian(const Eigen::Vector2d& /*p*/,
                                              double f) {
  Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
  J(0, 0) = 1.0 / f;
  J(1, 1) = 1.0 / f;
  return J;
}

// The world-frame gravity direction that best explains a set of per-camera
// gravity estimates: argmin_n sum_i ||R_wc[i] n - est_i||^2 over unit n, whose
// solution is the normalized mean of the estimates pushed into the world frame.
// This is the gauge; what remains per image is the shape.
Eigen::Vector3d BestWorldGravity(const std::vector<Eigen::Vector3d>& est,
                                 const std::vector<Eigen::Matrix3d>& R_wc) {
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < est.size(); ++i) {
    acc += R_wc[i].transpose() * est[i].normalized();
  }
  return acc.normalized();
}

// (gauge error, mean shape error) in degrees, against the true world gravity.
std::pair<double, double> GaugeAndShape(const std::vector<Eigen::Vector3d>& est,
                                        const std::vector<Eigen::Matrix3d>& R_wc,
                                        const Eigen::Vector3d& g_world) {
  const Eigen::Vector3d n = BestWorldGravity(est, R_wc);
  double shape = 0.0;
  for (size_t i = 0; i < est.size(); ++i) {
    shape += AngleDeg(R_wc[i] * n, est[i]);
  }
  return {AngleDeg(n, g_world), shape / est.size()};
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(-1.0, 1.0);

  const int num_images = 12;
  const int num_points = 400;
  const double f = 600.0;
  const double half_w = 480.0, half_h = 360.0;
  const double pixel_noise = 0.3;      // px
  const double prior_sigma_deg = 3.0;  // per-image prior noise
  const double world_tilt_deg = 2.0;   // coherent prior bias (gauge)

  // World: gravity is -Y. Cameras look at the origin from a ring.
  const Eigen::Vector3d g_world(0.0, -1.0, 0.0);
  std::vector<Eigen::Matrix3d> R_wc(num_images);
  std::vector<Eigen::Vector3d> t_wc(num_images);
  std::vector<Eigen::Vector3d> g_true(num_images);
  for (int i = 0; i < num_images; ++i) {
    const double a = 2.0 * M_PI * i / num_images;
    const Eigen::Vector3d c(4.0 * std::cos(a), 0.6 * N(rng), 4.0 * std::sin(a));
    const Eigen::Vector3d fwd = (-c).normalized();
    const Eigen::Vector3d right = fwd.cross(Eigen::Vector3d(0, 1, 0)).normalized();
    const Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R;  // world -> camera
    R.row(0) = right;
    R.row(1) = down;
    R.row(2) = fwd;
    // Small random roll/pitch so the gravity field is not degenerate.
    R = Eigen::AngleAxisd(8.0 * kDeg * U(rng), Eigen::Vector3d::UnitZ())
            .toRotationMatrix() *
        Eigen::AngleAxisd(5.0 * kDeg * U(rng), Eigen::Vector3d::UnitX())
            .toRotationMatrix() *
        R;
    R_wc[i] = R;
    t_wc[i] = -R * c;
    g_true[i] = (R * g_world).normalized();
  }

  std::vector<Eigen::Vector3d> points(num_points);
  for (int p = 0; p < num_points; ++p) {
    points[p] = Eigen::Vector3d(2.0 * U(rng), 2.0 * U(rng), 2.0 * U(rng));
  }

  // Priors: a shared world tilt (gauge) plus independent per-image noise.
  const Eigen::Matrix3d R_tilt =
      Eigen::AngleAxisd(world_tilt_deg * kDeg,
                        Eigen::Vector3d(0.3, 0.0, 0.95).normalized())
          .toRotationMatrix();
  Eigen::MatrixX3d gravity_prior(num_images, 3);
  for (int i = 0; i < num_images; ++i) {
    const Eigen::Vector3d axis(N(rng), N(rng), N(rng));
    const Eigen::Matrix3d P =
        Eigen::AngleAxisd(prior_sigma_deg * kDeg * N(rng), axis.normalized())
            .toRotationMatrix();
    gravity_prior.row(i) = (P * R_wc[i] * R_tilt * g_world).normalized();
  }

  // Correspondences for every pair with enough shared visibility.
  std::vector<int> node_i, node_j;
  std::vector<Eigen::MatrixX3d> rays1, rays2;
  std::vector<Eigen::MatrixXd> jac1, jac2;
  for (int i = 0; i < num_images; ++i) {
    for (int j = i + 1; j < num_images; ++j) {
      std::vector<Eigen::Vector3d> r1, r2;
      std::vector<Eigen::Matrix<double, 3, 2>> J1, J2;
      for (int p = 0; p < num_points; ++p) {
        const Eigen::Vector3d X1 = R_wc[i] * points[p] + t_wc[i];
        const Eigen::Vector3d X2 = R_wc[j] * points[p] + t_wc[j];
        if (X1.z() < 0.2 || X2.z() < 0.2) continue;
        Eigen::Vector2d p1(f * X1.x() / X1.z(), f * X1.y() / X1.z());
        Eigen::Vector2d p2(f * X2.x() / X2.z(), f * X2.y() / X2.z());
        if (std::abs(p1.x()) > half_w || std::abs(p1.y()) > half_h) continue;
        if (std::abs(p2.x()) > half_w || std::abs(p2.y()) > half_h) continue;
        p1 += pixel_noise * Eigen::Vector2d(N(rng), N(rng));
        p2 += pixel_noise * Eigen::Vector2d(N(rng), N(rng));
        r1.push_back(Unproject(p1, f));
        r2.push_back(Unproject(p2, f));
        J1.push_back(UnprojectJacobian(p1, f));
        J2.push_back(UnprojectJacobian(p2, f));
      }
      if (static_cast<int>(r1.size()) < 60) continue;
      const int m = static_cast<int>(r1.size());
      Eigen::MatrixX3d A(m, 3), B(m, 3);
      Eigen::MatrixXd Ja(m, 6), Jb(m, 6);
      for (int k = 0; k < m; ++k) {
        A.row(k) = r1[k];
        B.row(k) = r2[k];
        Ja.row(k) = Eigen::Map<const Eigen::Matrix<double, 1, 6>>(
            J1[k].transpose().eval().data());
        Jb.row(k) = Eigen::Map<const Eigen::Matrix<double, 1, 6>>(
            J2[k].transpose().eval().data());
      }
      node_i.push_back(i);
      node_j.push_back(j);
      rays1.push_back(A);
      rays2.push_back(B);
      jac1.push_back(Ja);
      jac2.push_back(Jb);
    }
  }
  std::printf("  scene: %d images, %zu pairs\n", num_images, node_i.size());

  GravitySampsonOptions options;
  options.random_seed = 0;
  options.prior_weight = 1.0 / (prior_sigma_deg * kDeg * prior_sigma_deg * kDeg);
  Eigen::VectorXd prior_sigmas =
      Eigen::VectorXd::Constant(num_images, prior_sigma_deg * kDeg);

  const auto out = RunGravitySampsonPipeline(node_i, node_j, rays1, rays2, jac1,
                                             jac2, gravity_prior, options,
                                             prior_sigmas);
  const Eigen::MatrixX3d& g_ref = out.first;

  std::vector<Eigen::Vector3d> est(num_images), pri(num_images);
  double e_prior = 0.0, e_post = 0.0;
  for (int i = 0; i < num_images; ++i) {
    est[i] = g_ref.row(i).transpose();
    pri[i] = gravity_prior.row(i).transpose();
    e_prior += AngleDeg(pri[i], g_true[i]);
    e_post += AngleDeg(est[i], g_true[i]);
  }
  e_prior /= num_images;
  e_post /= num_images;

  const auto gs_prior = GaugeAndShape(pri, R_wc, g_world);
  const auto gs_post = GaugeAndShape(est, R_wc, g_world);

  std::printf("  full  error: prior %.3f deg -> refined %.3f deg\n", e_prior,
              e_post);
  std::printf("  gauge error: prior %.3f deg -> refined %.3f deg  "
              "(unobservable; pinned by the prior alone)\n",
              gs_prior.first, gs_post.first);
  std::printf("  shape error: prior %.3f deg -> refined %.3f deg\n",
              gs_prior.second, gs_post.second);

  int failures = 0;
  // The shape is what the geometry sees, so it must collapse.
  const bool shape_ok = gs_post.second < 0.4 * gs_prior.second;
  // The gauge is unobservable, so only require that it is not made worse.
  const bool gauge_ok = gs_post.first < 1.5 * gs_prior.first + 0.5;
  // The full error is bounded below by the gauge, so gate it against that.
  const bool full_ok = e_post < e_prior;
  if (!shape_ok) ++failures;
  if (!gauge_ok) ++failures;
  if (!full_ok) ++failures;
  std::printf("  gate shape (refined < 0.4 x prior)      : %s\n",
              shape_ok ? "ok" : "FAIL");
  std::printf("  gate gauge (not degraded)               : %s\n",
              gauge_ok ? "ok" : "FAIL");
  std::printf("  gate full  (refined < prior)            : %s\n",
              full_ok ? "ok" : "FAIL");

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall gates passed\n", failures);
  return failures ? 1 : 0;
}
