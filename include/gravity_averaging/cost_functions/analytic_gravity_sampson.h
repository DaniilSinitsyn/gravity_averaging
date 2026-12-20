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

#include <cmath>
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

// Closed-form gradient of SampsonErrorJac (double), replacing a Jet<double,19>
// over (E, ray_i, ray_j, Jz_i, Jz_j). With u = E^T r_j, w = E r_i,
// a = u^T J_i, b = w^T J_j, d = |a|^2 + |b|^2, S = r_j^T E r_i / sqrt(d):
//   dS = (dnum - (num/d) * dd/2) / sqrt(d),
//   dnum/dE = r_j r_i^T, dnum/dr_i = u, dnum/dr_j = w,
//   dd/2 /dE = r_j (J_i a^T)^T + (J_j b^T) r_i^T, dd/2 /dr_i = E^T J_j b^T,
//   dd/2 /dr_j = E J_i a^T, dd/2 /dJz_i = a u_z, dd/2 /dJz_j = b w_z.
// Matches the Jet version to machine precision (tests/test_gravity_sampson.cc).
struct SampsonGradient {
  double s = 0;
  Eigen::Matrix<double, 1, 9> dE;  // row-major E
  Eigen::Matrix<double, 1, 3> dri, drj;
  Eigen::Matrix<double, 1, 2> dJzi, dJzj;
};

inline void SampsonErrorGrad(const Eigen::Matrix3d& E, const Eigen::Vector3d& ri,
                             const Eigen::Vector3d& rj,
                             const Eigen::Matrix<double, 3, 2>& Ji,
                             const Eigen::Matrix<double, 3, 2>& Jj,
                             SampsonGradient* g) {
  const Eigen::Vector3d u = E.transpose() * rj;
  const Eigen::Vector3d w = E * ri;
  const double num = rj.dot(w);
  const Eigen::Vector2d a = Ji.transpose() * u;
  const Eigen::Vector2d b = Jj.transpose() * w;
  const double d = a.squaredNorm() + b.squaredNorm();
  if (d <= 0) {
    g->s = 0;
    g->dE.setZero(); g->dri.setZero(); g->drj.setZero();
    g->dJzi.setZero(); g->dJzj.setZero();
    return;
  }
  const double inv_sd = 1.0 / std::sqrt(d);
  const double c = num / d;
  const Eigen::Vector3d A = Ji * a;  // J_i a^T
  const Eigen::Vector3d B = Jj * b;  // J_j b^T
  g->s = num * inv_sd;
  const Eigen::Matrix3d dE =
      (rj * ri.transpose() - c * (rj * A.transpose() + B * ri.transpose())) *
      inv_sd;
  for (int q = 0; q < 9; ++q) g->dE(q) = dE(q / 3, q % 3);
  g->dri = ((u - c * (E.transpose() * B)) * inv_sd).transpose();
  g->drj = ((w - c * (E * A)) * inv_sd).transpose();
  g->dJzi = (-c * u.z() * inv_sd) * a.transpose();
  g->dJzj = (-c * w.z() * inv_sd) * b.transpose();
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
      SampsonGradient sg;
      SampsonErrorGrad(E, ri, rj, Ji, Jj, &sg);
      res[k] = sg.s;
      const Eigen::Matrix<double, 1, 9>& dSdE = sg.dE;
      const Eigen::Matrix<double, 1, 3>& dSdri = sg.dri;
      const Eigen::Matrix<double, 1, 3>& dSdrj = sg.drj;
      const Eigen::Matrix<double, 1, 2>& dSdJzi = sg.dJzi;
      const Eigen::Matrix<double, 1, 2>& dSdJzj = sg.dJzj;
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
// Works for any pair cache with Fill(bool); the pool is created once, not per
// evaluation.
template <typename Pair>
struct PairCacheEvalCallback : public ceres::EvaluationCallback {
  PairCacheEvalCallback(std::vector<Pair>* pairs, int num_threads)
      : pairs_(pairs), pool_(num_threads) {}
  void PrepareForEvaluation(bool evaluate_jacobians,
                            bool new_evaluation_point) override {
    if (!evaluate_jacobians && !new_evaluation_point) return;
    for (size_t p = 0; p < pairs_->size(); ++p) {
      pool_.AddTask([this, p, evaluate_jacobians]() {
        (*pairs_)[p].Fill(evaluate_jacobians);
      });
    }
    pool_.Wait();
  }
  std::vector<Pair>* pairs_;
  ThreadPool pool_;
};

template <int K>
using GravitySampsonEvalCallback = PairCacheEvalCallback<GravityPair<K>>;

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

// Same costs with (yaw, t) in ONE 4-vector block [yaw, t0, t1, t2]. Each
// residual then touches exactly one per-pair block, which is what Schur
// elimination needs (Ceres requires the eliminated blocks to be an
// independent set; separate yaw and t blocks share every residual).
// params: g_i[3], g_j[3], pose[4], calib_i[K], calib_j[K].
template <int K>
class GravityPairAnalyticPoseCost
    : public ceres::SizedCostFunction<1, 3, 3, 4, K, K> {
 public:
  GravityPairAnalyticPoseCost(const GravityPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[0]); m = pair_->Jg_i[idx_]; }
      if (jac[1]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[1]); m = pair_->Jg_j[idx_]; }
      if (jac[2]) {
        jac[2][0] = pair_->Jyaw[idx_];
        for (int q = 0; q < 3; ++q) jac[2][1 + q] = pair_->Jt[idx_](q);
      }
      if (jac[3]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[3]); m = pair_->Jc_i[idx_]; }
      if (jac[4]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[4]); m = pair_->Jc_j[idx_]; }
    }
    return true;
  }

 private:
  const GravityPair<K>* pair_;
  const int idx_;
};

// Shared-calib variant of GravityPairAnalyticPoseCost.
// params: g_i[3], g_j[3], pose[4], calib[K].
template <int K>
class GravityPairAnalyticPoseSharedCost
    : public ceres::SizedCostFunction<1, 3, 3, 4, K> {
 public:
  GravityPairAnalyticPoseSharedCost(const GravityPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[0]); m = pair_->Jg_i[idx_]; }
      if (jac[1]) { Eigen::Map<Eigen::Matrix<double, 1, 3>> m(jac[1]); m = pair_->Jg_j[idx_]; }
      if (jac[2]) {
        jac[2][0] = pair_->Jyaw[idx_];
        for (int q = 0; q < 3; ++q) jac[2][1 + q] = pair_->Jt[idx_](q);
      }
      if (jac[3]) {
        Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[3]);
        m = pair_->Jc_i[idx_] + pair_->Jc_j[idx_];
      }
    }
    return true;
  }

 private:
  const GravityPair<K>* pair_;
  const int idx_;
};

// ---------------------------------------------------------------------------
// Projective stage (pipeline 2, step 5): analytic version of
// FundamentalCalibSampsonCostFunctor{,2}. Free per-pair F (row-major, 9) on
// DISTORTION-ONLY rays: each ray's z and the z-row of its pixel Jacobian are
// divided by that view's focal. The per-pair cache is filled once per
// evaluation point by PairCacheEvalCallback; the cost functions copy it.
template <int K>
struct FundamentalPair {
  bool shared = false;
  double* F = nullptr;
  double *c_i = nullptr, *c_j = nullptr;
  double scale_i = 1, scale_j = 1;
  std::vector<Eigen::Vector2d> px_i, px_j;

  std::vector<double> res;
  std::vector<Eigen::Matrix<double, 1, 9>> JF;
  std::vector<Eigen::Matrix<double, 1, K>> Jc_i, Jc_j;

  // Ray, its pixel Jacobian and their calib derivatives, all divided by f.
  static void Lift(const double* px, double s, const double* c,
                   Eigen::Vector3d* r, Eigen::Matrix<double, 3, 2>* J,
                   Eigen::Matrix<double, 3, K>* dr,
                   Eigen::Matrix<double, 2, K>* dJz) {
    PolynomialDivisionMap<double, K>(px, s, c, r, J);
    const double inv_f = 1.0 / c[0];
    if (dr) {
      PolynomialDivisionParamJac<K>(px, s, c, dr, dJz);
      // d(z/f) = dz/f - z/f^2 df ;  d(Jz/f) = dJz/f - Jz/f^2 df
      dr->row(2) *= inv_f;
      (*dr)(2, 0) -= (*r)(2) * inv_f * inv_f;
      *dJz *= inv_f;
      dJz->col(0) -= J->row(2).transpose() * inv_f * inv_f;
    }
    (*r)(2) *= inv_f;
    (*J)(2, 0) *= inv_f;
    (*J)(2, 1) *= inv_f;
  }

  void Fill(bool jacobians) {
    const int m = static_cast<int>(px_i.size());
    res.resize(m);
    if (jacobians) { JF.resize(m); Jc_i.resize(m); Jc_j.resize(m); }
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> Fm(F);
    const Eigen::Matrix3d E = Fm;
    Eigen::Matrix<double, 3, K> dri, drj;
    Eigen::Matrix<double, 2, K> dJi, dJj;
    for (int k = 0; k < m; ++k) {
      Eigen::Vector3d ri, rj;
      Eigen::Matrix<double, 3, 2> Ji, Jj;
      const double pi_[2] = {px_i[k].x(), px_i[k].y()};
      const double pj_[2] = {px_j[k].x(), px_j[k].y()};
      if (!jacobians) {
        Lift(pi_, scale_i, c_i, &ri, &Ji, nullptr, nullptr);
        Lift(pj_, scale_j, c_j, &rj, &Jj, nullptr, nullptr);
        res[k] = SampsonErrorJac<double>(E, ri, rj, Ji, Jj);
        continue;
      }
      Lift(pi_, scale_i, c_i, &ri, &Ji, &dri, &dJi);
      Lift(pj_, scale_j, c_j, &rj, &Jj, &drj, &dJj);
      SampsonGradient sg;
      SampsonErrorGrad(E, ri, rj, Ji, Jj, &sg);
      res[k] = sg.s;
      JF[k] = sg.dE;
      Jc_i[k] = sg.dri * dri + sg.dJzi * dJi;
      Jc_j[k] = sg.drj * drj + sg.dJzj * dJj;
    }
  }
};

// params: F[9], calib_i[K], calib_j[K].
template <int K>
class FundamentalPairAnalyticCost
    : public ceres::SizedCostFunction<1, 9, K, K> {
 public:
  FundamentalPairAnalyticCost(const FundamentalPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 9>> m(jac[0]); m = pair_->JF[idx_]; }
      if (jac[1]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[1]); m = pair_->Jc_i[idx_]; }
      if (jac[2]) { Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[2]); m = pair_->Jc_j[idx_]; }
    }
    return true;
  }

 private:
  const FundamentalPair<K>* pair_;
  const int idx_;
};

// Shared-calib variant. params: F[9], calib[K].
template <int K>
class FundamentalPairAnalyticSharedCost
    : public ceres::SizedCostFunction<1, 9, K> {
 public:
  FundamentalPairAnalyticSharedCost(const FundamentalPair<K>* pair, int idx)
      : pair_(pair), idx_(idx) {}
  bool Evaluate(double const* const* /*params*/, double* residuals,
                double** jac) const override {
    residuals[0] = pair_->res[idx_];
    if (jac) {
      if (jac[0]) { Eigen::Map<Eigen::Matrix<double, 1, 9>> m(jac[0]); m = pair_->JF[idx_]; }
      if (jac[1]) {
        Eigen::Map<Eigen::Matrix<double, 1, K>> m(jac[1]);
        m = pair_->Jc_i[idx_] + pair_->Jc_j[idx_];
      }
    }
    return true;
  }

 private:
  const FundamentalPair<K>* pair_;
  const int idx_;
};

}  // namespace gravity_averaging
