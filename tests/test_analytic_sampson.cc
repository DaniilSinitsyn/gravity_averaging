// The analytic Sampson Jacobians (closed-form gradient, per-pair caches filled
// by an EvaluationCallback) must equal the autodiff cost functors they
// replace, on random but realistic inputs:
//   1. SampsonErrorGrad          vs a Jet over SampsonErrorJac,
//   2. FundamentalPair (step 5)  vs FundamentalCalibSampsonCostFunctor{,2},
//   3. GravityPair (staged)      vs GravityCalibSampson{Shared,}CostFunctor.

#include "gravity_averaging/cost_functions/analytic_gravity_sampson.h"
#include "gravity_averaging/cost_functions/gravity_aligned_sampson.h"

#include <ceres/jet.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

using namespace gravity_averaging;  // NOLINT

namespace {

constexpr int K = 7;
std::mt19937 rng(7);
double U(double a, double b) {
  return std::uniform_real_distribution<double>(a, b)(rng);
}

int failures = 0;
double worst = 0;
void Expect(double a, double b, const char* what) {
  const double err = std::abs(a - b) / std::max(1.0, std::abs(b));
  worst = std::max(worst, err);
  if (err > 1e-9) {
    std::printf("FAIL %s: analytic %.17g autodiff %.17g\n", what, a, b);
    ++failures;
  }
}

Eigen::Matrix<double, K, 1> RandomCalib(double scale) {
  Eigen::Matrix<double, K, 1> c;
  c << U(0.5, 1.2), scale * U(0.45, 0.55), scale * U(0.3, 0.4), U(-0.3, 0.1),
      U(-0.1, 0.1), U(-0.05, 0.05), U(-0.02, 0.02);
  return c;
}

Eigen::Vector2d RandomPixel(double scale) {
  return {U(0, scale), U(0, 0.7 * scale)};
}

void TestGradient() {
  using J = ceres::Jet<double, 19>;
  for (int trial = 0; trial < 200; ++trial) {
    Eigen::Matrix3d E = Eigen::Matrix3d::Random();
    Eigen::Vector3d ri = Eigen::Vector3d::Random(), rj = Eigen::Vector3d::Random();
    Eigen::Matrix<double, 3, 2> Ji = Eigen::Matrix<double, 3, 2>::Random(),
                                Jj = Eigen::Matrix<double, 3, 2>::Random();
    Ji.topRows<2>().setIdentity();
    Jj.topRows<2>().setIdentity();
    Eigen::Matrix<J, 3, 3> Em;
    for (int q = 0; q < 9; ++q) Em(q / 3, q % 3) = J(E(q / 3, q % 3), q);
    Eigen::Matrix<J, 3, 1> rim, rjm;
    for (int q = 0; q < 3; ++q) { rim(q) = J(ri(q), 9 + q); rjm(q) = J(rj(q), 12 + q); }
    Eigen::Matrix<J, 3, 2> Jim = Ji.cast<J>(), Jjm = Jj.cast<J>();
    Jim(2, 0) = J(Ji(2, 0), 15); Jim(2, 1) = J(Ji(2, 1), 16);
    Jjm(2, 0) = J(Jj(2, 0), 17); Jjm(2, 1) = J(Jj(2, 1), 18);
    const J s = SampsonErrorJac<J>(Em, rim, rjm, Jim, Jjm);
    SampsonGradient g;
    SampsonErrorGrad(E, ri, rj, Ji, Jj, &g);
    Expect(g.s, s.a, "sampson value");
    for (int q = 0; q < 9; ++q) Expect(g.dE(q), s.v[q], "dS/dE");
    for (int q = 0; q < 3; ++q) Expect(g.dri(q), s.v[9 + q], "dS/dri");
    for (int q = 0; q < 3; ++q) Expect(g.drj(q), s.v[12 + q], "dS/drj");
    for (int q = 0; q < 2; ++q) Expect(g.dJzi(q), s.v[15 + q], "dS/dJzi");
    for (int q = 0; q < 2; ++q) Expect(g.dJzj(q), s.v[17 + q], "dS/dJzj");
  }
}

// Evaluate an autodiff cost and an analytic cost on the same parameters and
// compare residual and every Jacobian entry.
void Compare(ceres::CostFunction* ad, ceres::CostFunction* an,
             const std::vector<double*>& params, const char* what) {
  const auto& sizes = ad->parameter_block_sizes();
  std::vector<std::vector<double>> ja(sizes.size()), jb(sizes.size());
  std::vector<double*> pa, pb;
  for (size_t b = 0; b < sizes.size(); ++b) {
    ja[b].assign(sizes[b], 0);
    jb[b].assign(sizes[b], 0);
    pa.push_back(ja[b].data());
    pb.push_back(jb[b].data());
  }
  double ra = 0, rb = 0;
  ad->Evaluate(params.data(), &ra, pa.data());
  an->Evaluate(params.data(), &rb, pb.data());
  Expect(rb, ra, what);
  for (size_t b = 0; b < sizes.size(); ++b)
    for (int q = 0; q < sizes[b]; ++q) Expect(jb[b][q], ja[b][q], what);
}

void TestFundamental(bool shared) {
  for (int trial = 0; trial < 50; ++trial) {
    const double si = U(800, 2000), sj = shared ? si : U(800, 2000);
    Eigen::Matrix<double, K, 1> ci = RandomCalib(si);
    Eigen::Matrix<double, K, 1> cj = shared ? ci : RandomCalib(sj);
    Eigen::Matrix<double, 9, 1> F = Eigen::Matrix<double, 9, 1>::Random();
    FundamentalPair<K> fp;
    fp.F = F.data();
    fp.c_i = ci.data();
    fp.c_j = shared ? ci.data() : cj.data();
    fp.shared = shared;
    fp.scale_i = si;
    fp.scale_j = sj;
    for (int k = 0; k < 20; ++k) {
      fp.px_i.push_back(RandomPixel(si));
      fp.px_j.push_back(RandomPixel(sj));
    }
    fp.Fill(true);
    const Eigen::Vector3d csi(ci[1], ci[2], si), csj(cj[1], cj[2], sj);
    for (int k = 0; k < 20; ++k) {
      if (shared) {
        std::unique_ptr<ceres::CostFunction> ad(
            FundamentalCalibSampsonCostFunctor<K>::Create(fp.px_i[k], fp.px_j[k],
                                                          csi, csj));
        FundamentalPairAnalyticSharedCost<K> an(&fp, k);
        Compare(ad.get(), &an, {F.data(), ci.data()}, "F shared");
      } else {
        std::unique_ptr<ceres::CostFunction> ad(
            FundamentalCalibSampsonCostFunctor2<K>::Create(
                fp.px_i[k], fp.px_j[k], csi, csj));
        FundamentalPairAnalyticCost<K> an(&fp, k);
        Compare(ad.get(), &an, {F.data(), ci.data(), cj.data()}, "F two-calib");
      }
    }
  }
}

void TestGravity(bool shared) {
  for (int trial = 0; trial < 50; ++trial) {
    const double si = U(800, 2000), sj = shared ? si : U(800, 2000);
    Eigen::Matrix<double, K, 1> ci = RandomCalib(si);
    Eigen::Matrix<double, K, 1> cj = shared ? ci : RandomCalib(sj);
    Eigen::Vector3d gi = Eigen::Vector3d(U(-.2, .2), 1, U(-.2, .2)).normalized();
    Eigen::Vector3d gj = Eigen::Vector3d(U(-.2, .2), 1, U(-.2, .2)).normalized();
    Eigen::Vector4d pose(U(-3, 3), U(-1, 1), U(-1, 1), U(-1, 1));
    pose.tail<3>().normalize();
    GravityPair<K> gp;
    gp.g_i = gi.data();
    gp.g_j = gj.data();
    gp.yaw = &pose[0];
    gp.t = &pose[1];
    gp.c_i = ci.data();
    gp.c_j = shared ? ci.data() : cj.data();
    gp.shared = shared;
    gp.scale_i = si;
    gp.scale_j = sj;
    for (int k = 0; k < 20; ++k) {
      gp.px_i.push_back(RandomPixel(si));
      gp.px_j.push_back(RandomPixel(sj));
    }
    gp.Fill(true);
    const Eigen::Vector3d csi(ci[1], ci[2], si), csj(cj[1], cj[2], sj);
    for (int k = 0; k < 20; ++k) {
      if (shared) {
        std::unique_ptr<ceres::CostFunction> ad(
            GravityCalibSampsonSharedCostFunctor<K>::Create(
                gp.px_i[k], gp.px_j[k], csi, csj));
        GravityPairAnalyticSharedCost<K> an(&gp, k);
        Compare(ad.get(), &an,
                {gi.data(), gj.data(), &pose[0], &pose[1], ci.data()},
                "gravity shared");
      } else {
        std::unique_ptr<ceres::CostFunction> ad(
            GravityCalibSampsonCostFunctor<K>::Create(gp.px_i[k], gp.px_j[k],
                                                      csi, csj));
        GravityPairAnalyticCost<K> an(&gp, k);
        Compare(ad.get(), &an,
                {gi.data(), gj.data(), &pose[0], &pose[1], ci.data(), cj.data()},
                "gravity two-calib");
      }
    }
    // The merged-pose cost is the same numbers laid out as one block.
    GravityPairAnalyticPoseCost<K> merged(&gp, 0);
    GravityPairAnalyticCost<K> split(&gp, 0);
    double jm[5][K] = {}, js[6][K] = {};
    double* pm[5] = {jm[0], jm[1], jm[2], jm[3], jm[4]};
    double* ps[6] = {js[0], js[1], js[2], js[3], js[4], js[5]};
    double rm, rs;
    double* params[6] = {gi.data(), gj.data(), &pose[0], &pose[1], ci.data(),
                         cj.data()};
    double* params_m[5] = {gi.data(), gj.data(), pose.data(), ci.data(),
                           cj.data()};
    merged.Evaluate(params_m, &rm, pm);
    split.Evaluate(params, &rs, ps);
    Expect(rm, rs, "merged residual");
    Expect(jm[2][0], js[2][0], "merged yaw");
    for (int q = 0; q < 3; ++q) Expect(jm[2][1 + q], js[3][q], "merged t");
  }
}

}  // namespace

int main() {
  TestGradient();
  TestFundamental(true);
  TestFundamental(false);
  TestGravity(true);
  TestGravity(false);
  std::printf("%s: worst relative difference %.3g\n",
              failures ? "FAILED" : "OK", worst);
  return failures ? 1 : 0;
}
