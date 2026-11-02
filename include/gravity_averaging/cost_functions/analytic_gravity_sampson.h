// Analytic gravity-Sampson via a ceres EvaluationCallback (PRaDA-style), so the
// shared per-pair essential matrix E and its derivative dE/d(g_i,g_j,yaw,t) are
// computed ONCE per pair per iteration instead of rebuilt+differentiated for
// every correspondence (the autodiff GravityCalibSampsonCostFunctor did the
// latter). Residual + Jacobian are BIT-IDENTICAL to that functor (verified to
// machine precision, pieces 1-3).
//
// Per pair, per evaluation point:
//   * E [3x3] and dE/dpose [9x10] via a single ceres::Jet<double,10>  (once)
//   * per correspondence:
//       ray/J via PolynomialDivisionMap (double), camera param derivatives
//       dray/dcalib + dJz/dcalib analytically, a small Jet<double,19> over
//       (E,ray_i,ray_j,Jz_i,Jz_j) for dS/d(geometry), then the chain rule.
// The per-correspondence ceres::SizedCostFunction just COPIES the cache.

#pragma once

#include "gravity_averaging/cost_functions/gravity_aligned_sampson.h"
#include "gravity_averaging/cost_functions/polynomial_division_model.h"
#include "colmap/util/threading.h"

#include <Eigen/Core>
#include <ceres/ceres.h>
#include <ceres/jet.h>

#include <vector>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


// Analytic camera parameter derivatives of the even-power division model:
//   dray_dcalib : 3 x K ,  dJz_dcalib : 2 x K   (Jz = J.row(2); top 2x2 = 1/s).
// Verified (scratch/cam_jac.cc) vs a Jet oracle of PolynomialDivisionMap = 1e-20.
template <int K>
void PolynomialDivisionParamJac(const double* px, double s, const double* c,
                                Eigen::Matrix<double, 3, K>* dray,
                                Eigen::Matrix<double, 2, K>* dJz) {
  const double inv = 1.0 / s;
  const double x = (px[0] - c[1]) * inv, y = (px[1] - c[2]) * inv;
  const double r2 = x * x + y * y;
  double a = 0, b = 0, r2pm1 = 1, r2pm2 = 0;  // a=sum cm 2m r2^{m-1}; b=da/dr2
  for (int m = 1; m <= K - 3; ++m) {
    const double cm = c[2 + m];
    a += cm * (2.0 * m) * r2pm1;
    if (m >= 2) b += cm * (2.0 * m * (m - 1)) * r2pm2;
    r2pm2 = r2pm1;
    r2pm1 *= r2;
  }
  dray->setZero();
  (*dray)(2, 0) = 1;
  (*dray)(0, 1) = -inv;
  (*dray)(2, 1) = -a * x * inv;
  (*dray)(1, 2) = -inv;
  (*dray)(2, 2) = -a * y * inv;
  double r2pm = r2;
  for (int m = 1; m <= K - 3; ++m) {
    (*dray)(2, 2 + m) = r2pm;
    r2pm *= r2;
  }
  dJz->setZero();
  const double inv2 = inv * inv;
  (*dJz)(0, 1) = -(2 * b * x * x + a) * inv2;
  (*dJz)(1, 1) = -2 * b * x * y * inv2;
  (*dJz)(0, 2) = -2 * b * x * y * inv2;
  (*dJz)(1, 2) = -(2 * b * y * y + a) * inv2;
  double r2p = 1;
  for (int m = 1; m <= K - 3; ++m) {
    (*dJz)(0, 2 + m) = (2.0 * m) * r2p * x * inv;
    (*dJz)(1, 2 + m) = (2.0 * m) * r2p * y * inv;
    r2p *= r2;
  }
}

// One pair's cache: fixed geometry (pixels/scale) + pointers to the live ceres
// parameter blocks + per-correspondence residual and Jacobian filled by the
// EvaluationCallback. shared==true -> a single calib block for both views.
template <int K>
struct GravityPair {
  int i = -1, j = -1;
  bool shared = false;
  double *g_i = nullptr, *g_j = nullptr, *yaw = nullptr, *t = nullptr;
  double *c_i = nullptr, *c_j = nullptr;
  double scale_i = 1, scale_j = 1;
  std::vector<Eigen::Vector2d> px_i, px_j;  // correspondences (pixels)

  // Filled per evaluation point:
  std::vector<double> res;                                // [m]
  std::vector<Eigen::Matrix<double, 1, 3>> Jg_i, Jg_j;    // d res / d g (ambient)
  std::vector<double> Jyaw;                               // d res / d yaw
  std::vector<Eigen::Matrix<double, 1, 3>> Jt;            // d res / d t
  std::vector<Eigen::Matrix<double, 1, K>> Jc_i, Jc_j;    // d res / d calib

  void Fill(bool jacobians) {
    const int m = static_cast<int>(px_i.size());
    res.resize(m);
    if (jacobians) {
      Jg_i.resize(m); Jg_j.resize(m); Jyaw.resize(m); Jt.resize(m);
      Jc_i.resize(m); Jc_j.resize(m);
    }
    // --- E + dE/dpose once (piece 1) --------------------------------------
    using J10 = ceres::Jet<double, 10>;
    J10 p[10];
    for (int k = 0; k < 3; ++k) p[k] = J10(g_i[k], k);
    for (int k = 0; k < 3; ++k) p[3 + k] = J10(g_j[k], 3 + k);
    p[6] = J10(*yaw, 6);
    for (int k = 0; k < 3; ++k) p[7 + k] = J10(t[k], 7 + k);
    Eigen::Matrix<J10, 3, 1> gi(p[0], p[1], p[2]);
    gi.normalize();
    Eigen::Matrix<J10, 3, 1> gj(p[3], p[4], p[5]);
    gj.normalize();
    const Eigen::Matrix<J10, 3, 3> Ui = AlignVectorToYDiff<J10>(gi);
    const Eigen::Matrix<J10, 3, 3> Uj = AlignVectorToYDiff<J10>(gj);
    Eigen::Matrix<J10, 3, 3> tx;
    tx << J10(0), -p[9], p[8], p[9], J10(0), -p[7], -p[8], p[7], J10(0);
    const Eigen::Matrix<J10, 3, 3> Ej =
        Uj.transpose() * tx * RotationAboutY(p[6]) * Ui;
    Eigen::Matrix3d E;
    Eigen::Matrix<double, 9, 10> dEdpose;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        E(r, c) = Ej(r, c).a;
        for (int q = 0; q < 10; ++q) dEdpose(r * 3 + c, q) = Ej(r, c).v[q];
      }
    // --- per correspondence ------------------------------------------------
    for (int k = 0; k < m; ++k) {
      Eigen::Vector3d ri, rj;
      Eigen::Matrix<double, 3, 2> Ji, Jj;
      const double pi_[2] = {px_i[k].x(), px_i[k].y()};
      const double pj_[2] = {px_j[k].x(), px_j[k].y()};
      PolynomialDivisionMap<double, K>(pi_, scale_i, c_i, &ri, &Ji);
      PolynomialDivisionMap<double, K>(pj_, scale_j, c_j, &rj, &Jj);
      if (!jacobians) {
        res[k] = SampsonErrorJac<double>(E, ri, rj, Ji, Jj);
        continue;
      }
      // small Sampson-Jet over (E[9], ri[3], rj[3], Jzi[2], Jzj[2]) = 19
      using J19 = ceres::Jet<double, 19>;
      Eigen::Matrix<J19, 3, 3> Em;
      for (int q = 0; q < 9; ++q) Em(q / 3, q % 3) = J19(E(q / 3, q % 3), q);
      Eigen::Matrix<J19, 3, 1> rim(J19(ri[0], 9), J19(ri[1], 10), J19(ri[2], 11));
      Eigen::Matrix<J19, 3, 1> rjm(J19(rj[0], 12), J19(rj[1], 13), J19(rj[2], 14));
      Eigen::Matrix<J19, 3, 2> Jim, Jjm;
      Jim << J19(Ji(0, 0)), J19(Ji(0, 1)), J19(Ji(1, 0)), J19(Ji(1, 1)),
          J19(Ji(2, 0), 15), J19(Ji(2, 1), 16);
      Jjm << J19(Jj(0, 0)), J19(Jj(0, 1)), J19(Jj(1, 0)), J19(Jj(1, 1)),
          J19(Jj(2, 0), 17), J19(Jj(2, 1), 18);
      const J19 s = SampsonErrorJac<J19>(Em, rim, rjm, Jim, Jjm);
      res[k] = s.a;
      Eigen::Matrix<double, 1, 9> dSdE;
      for (int q = 0; q < 9; ++q) dSdE(q) = s.v[q];
      Eigen::Matrix<double, 1, 3> dSdri, dSdrj;
      for (int q = 0; q < 3; ++q) { dSdri(q) = s.v[9 + q]; dSdrj(q) = s.v[12 + q]; }
      Eigen::Matrix<double, 1, 2> dSdJzi, dSdJzj;
      for (int q = 0; q < 2; ++q) { dSdJzi(q) = s.v[15 + q]; dSdJzj(q) = s.v[17 + q]; }
      // pose chain
      const Eigen::Matrix<double, 1, 10> dSdpose = dSdE * dEdpose;
      Jg_i[k] = dSdpose.template segment<3>(0);
      Jg_j[k] = dSdpose.template segment<3>(3);
      Jyaw[k] = dSdpose(6);
      Jt[k] = dSdpose.template segment<3>(7);
      // calib chain (piece 2)
      Eigen::Matrix<double, 3, K> drai, draj;
      Eigen::Matrix<double, 2, K> dJzi, dJzj;
      PolynomialDivisionParamJac<K>(pi_, scale_i, c_i, &drai, &dJzi);
      PolynomialDivisionParamJac<K>(pj_, scale_j, c_j, &draj, &dJzj);
      Jc_i[k] = dSdri * drai + dSdJzi * dJzi;
      Jc_j[k] = dSdrj * draj + dSdJzj * dJzj;
    }
  }
};

// EvaluationCallback: fill every pair's cache once per evaluation point
// (parallel over pairs). Mirrors PRaDA's SampsonErrorEvaluationCallback.
template <int K>
struct GravitySampsonEvalCallback : public ceres::EvaluationCallback {
  explicit GravitySampsonEvalCallback(std::vector<GravityPair<K>>* pairs)
      : pairs_(pairs) {}
  void PrepareForEvaluation(bool evaluate_jacobians,
                            bool new_evaluation_point) override {
    if (!evaluate_jacobians && !new_evaluation_point) return;
    ThreadPool pool(ThreadPool::kMaxNumThreads);
    for (size_t p = 0; p < pairs_->size(); ++p) {
      pool.AddTask([this, p, evaluate_jacobians]() {
        (*pairs_)[p].Fill(evaluate_jacobians);
      });
    }
    pool.Wait();
  }
  std::vector<GravityPair<K>>* pairs_;
};

// Per-correspondence analytic cost (per-image calib: two calib blocks).
// params: g_i[3], g_j[3], yaw[1], t[3], calib_i[K], calib_j[K].
template <int K>
class GravityPairAnalyticCost : public ceres::SizedCostFunction<1, 3, 3, 1, 3, K, K> {
 public:
  GravityPairAnalyticCost(const GravityPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[0]); m = pair_->Jg_i[idx_]; }
      if (jac[1]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[1]); m = pair_->Jg_j[idx_]; }
      if (jac[2]) jac[2][0] = pair_->Jyaw[idx_];
      if (jac[3]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[3]); m = pair_->Jt[idx_]; }
      if (jac[4]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[4]); m = pair_->Jc_i[idx_]; }
      if (jac[5]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[5]); m = pair_->Jc_j[idx_]; }
    }
    return true;
  }

 private:
  const GravityPair<K>* pair_;
  const int idx_;
};

// Shared-calib variant: ONE calib block; its Jacobian is Jc_i + Jc_j.
// params: g_i[3], g_j[3], yaw[1], t[3], calib[K].
template <int K>
class GravityPairAnalyticSharedCost
    : public ceres::SizedCostFunction<1, 3, 3, 1, 3, K> {
 public:
  GravityPairAnalyticSharedCost(const GravityPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[0]); m = pair_->Jg_i[idx_]; }
      if (jac[1]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[1]); m = pair_->Jg_j[idx_]; }
      if (jac[2]) jac[2][0] = pair_->Jyaw[idx_];
      if (jac[3]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[3]); m = pair_->Jt[idx_]; }
      if (jac[4]) {
        Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[4]);
        m = pair_->Jc_i[idx_] + pair_->Jc_j[idx_];
      }
    }
    return true;
  }

 private:
  const GravityPair<K>* pair_;
  const int idx_;
};

}  // namespace gravity_averaging
