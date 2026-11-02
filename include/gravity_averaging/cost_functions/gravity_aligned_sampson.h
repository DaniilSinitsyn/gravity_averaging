// Cost functors for gravity-aligned two-view Sampson error.
//
// Bearing rays are pre-aligned by the (fixed) prior gravity so that gravity
// maps to +Y; the relative rotation is then a single yaw about +Y. Two functors:
//   * UprightSampsonCostFunctor        - gravity fixed; optimizes (yaw, t).
//   * GravityAlignedSampsonCostFunctor - gravity refined via a 2-DoF correction
//     per image (small rotation about X/Z in the aligned frame; the Y/yaw
//     component is excluded since it does not change the gravity direction and
//     is absorbed by the relative yaw), plus (yaw, t).

#pragma once

#include "gravity_averaging/cost_functions/polynomial_division_model.h"
#include "colmap/estimators/cost_functions/sampson_error.h"
#include "colmap/estimators/cost_functions/utils.h"

#include <Eigen/Core>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


// Rotation about the +Y (vertical) axis by `yaw`.
template <typename T>
Eigen::Matrix<T, 3, 3> RotationAboutY(const T yaw) {
  const T c = ceres::cos(yaw);
  const T s = ceres::sin(yaw);
  Eigen::Matrix<T, 3, 3> R;
  R << c, T(0), s, T(0), T(1), T(0), -s, T(0), c;
  return R;
}

// Small gravity correction rotation from a 2-vector (dx, dz): the exponential
// map of the angle-axis (dx, 0, dz). Excludes the yaw (Y) component.
template <typename T>
Eigen::Matrix<T, 3, 3> GravityCorrectionRotation(const T* const d) {
  const T aa[3] = {d[0], T(0), d[1]};
  T R[9];  // column-major
  ceres::AngleAxisToRotationMatrix(aa, R);
  return Eigen::Map<const Eigen::Matrix<T, 3, 3>>(R);
}

// Differentiable rotation aligning a unit vector g to +Y, via
// R = I + [v]x + [v]x^2 / (1 + c), with v = g x e_y, c = g . e_y. Smooth for
// c > -1; callers keep g in the +Y hemisphere (c > 0) so the antipode is never
// reached. Autodiff-safe (no eigen-solve / normalization branch).
template <typename T>
Eigen::Matrix<T, 3, 3> AlignVectorToYDiff(const Eigen::Matrix<T, 3, 1>& g) {
  const Eigen::Matrix<T, 3, 1> ey(T(0), T(1), T(0));
  const Eigen::Matrix<T, 3, 1> v = g.cross(ey);
  const T c = g.dot(ey);
  Eigen::Matrix<T, 3, 3> vx;
  vx << T(0), -v.z(), v.y(), v.z(), T(0), -v.x(), -v.y(), v.x(), T(0);
  const T k = T(1) / (T(1) + c);
  return Eigen::Matrix<T, 3, 3>::Identity() + vx + k * vx * vx;
}

// Recover the refined gravity direction (unit, in the original camera frame)
// from the prior alignment U0 (aligns prior gravity to +Y) and the correction.
// g = U0^T * D(d)^T * e_y.
inline Eigen::Vector3d RefinedGravity(const Eigen::Matrix3d& U0,
                                      const Eigen::Vector2d& d) {
  const double aa[3] = {d[0], 0.0, d[1]};
  double R[9];
  ceres::AngleAxisToRotationMatrix(aa, R);
  const Eigen::Matrix3d D = Eigen::Map<const Eigen::Matrix3d>(R);
  return (U0.transpose() * D.transpose() * Eigen::Vector3d::UnitY()).normalized();
}

// Rotation aligning unit vector g to +Y (robust to g near +/-Y). Used to
// precompute U0 on the host (no autodiff needed).
inline Eigen::Matrix3d AlignVectorToY(const Eigen::Vector3d& g_in) {
  const Eigen::Vector3d g = g_in.normalized();
  const Eigen::Vector3d ey = Eigen::Vector3d::UnitY();
  const double c = g.dot(ey);
  if (c > 1.0 - 1e-9) return Eigen::Matrix3d::Identity();
  if (c < -1.0 + 1e-9) {
    // 180 deg about X axis maps +Y (or -Y) appropriately.
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(1, 1) = -1.0;
    R(2, 2) = -1.0;
    return R;
  }
  return Eigen::Quaterniond::FromTwoVectors(g, ey).toRotationMatrix();
}

// Camera-aware Sampson error: C = ray2^T E ray1, divided by the norm of the
// gradient of C w.r.t. the PIXEL coordinates, chained through the camera
// unprojection Jacobians J1, J2 = d(ray)/d(pixel) (3x2). This is the general
// Sampson distance (pixel units); for a distorted/fisheye camera J captures the
// distortion. (Pinhole normalized coords: J = [[1,0],[0,1],[0,0]] -> recovers
// the classic form.)
template <typename T>
T SampsonErrorJac(const Eigen::Matrix<T, 3, 3>& E,
                  const Eigen::Matrix<T, 3, 1>& ray1,
                  const Eigen::Matrix<T, 3, 1>& ray2,
                  const Eigen::Matrix<T, 3, 2>& J1,
                  const Eigen::Matrix<T, 3, 2>& J2) {
  const Eigen::Matrix<T, 3, 1> E_ray1 = E * ray1;
  const T num = ray2.dot(E_ray1);
  const Eigen::Matrix<T, 1, 2> dC_dpix1 = (ray2.transpose() * E) * J1;
  const Eigen::Matrix<T, 1, 2> dC_dpix2 = E_ray1.transpose() * J2;
  const T denom = dC_dpix1.squaredNorm() + dC_dpix2.squaredNorm();
  if (denom <= T(0)) return T(0);
  return num / ceres::sqrt(denom);
}

// Full joint cost: gravity (S^2) + relative pose + per-camera polynomial
// division model (K params = [focal, cx, cy, poly_1..poly_{K-3}]), with the
// camera Jacobians (distortion) in the Sampson denominator. Observed pixels and
// per-camera scale are constants; the principal point (cx, cy) is ESTIMATED
// inside calib. Model-agnostic: any camera is first fit to the polynomial
// division model, then optimized here.
// params: g_i[3], g_j[3], yaw[1], t[3], calib_i[K], calib_j[K].
template <int K>
class GravityCalibSampsonCostFunctor
    : public AutoDiffCostFunctor<GravityCalibSampsonCostFunctor<K>,
                                 1, 3, 3, 1, 3, K, K> {
 public:
  GravityCalibSampsonCostFunctor(const Eigen::Vector2d& pix_i,
                                 const Eigen::Vector2d& pix_j,
                                 const Eigen::Vector3d& center_scale_i,
                                 const Eigen::Vector3d& center_scale_j)
      : pix_i_(pix_i), pix_j_(pix_j),
        cs_i_(center_scale_i), cs_j_(center_scale_j) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, const T* const calib_i,
                  const T* const calib_j, T* residuals) const {
    const T pi[2] = {T(pix_i_[0]), T(pix_i_[1])};
    const T pj[2] = {T(pix_j_[0]), T(pix_j_[1])};
    Eigen::Matrix<T, 3, 1> ray_i, ray_j;
    Eigen::Matrix<T, 3, 2> J_i, J_j;
    // center (cx, cy) now lives in calib[1], calib[2]; only scale is fixed.
    PolynomialDivisionMap<T, K>(pi, cs_i_[2], calib_i, &ray_i, &J_i);
    PolynomialDivisionMap<T, K>(pj, cs_j_[2], calib_j, &ray_j, &J_j);
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;
    residuals[0] = SampsonErrorJac<T>(E, ray_i, ray_j, J_i, J_j);
    return true;
  }

 private:
  const Eigen::Vector2d pix_i_, pix_j_;
  const Eigen::Vector3d cs_i_, cs_j_;  // (cx, cy, scale) per camera
};

// STAGE 3 (PRaDA optimizeEssentialMatricescwise + EssentialMatrixComponentwise
// Cost, our gravity-parametrized variant): fit the per-pair fundamentals
// (FIXED data, estimated on distortion-only rays) onto the essential BUILT from
// shared gravity + per-pair (yaw, t), with the shared focal free.
//   E_built = Uj(g_j)^T [t]x Ry(yaw) Ui(g_i)          (||.||_F = sqrt2, |t|=1)
//   E_data  = diag(f,f,1) F diag(f,f,1),  then *= sqrt2/||.||   <-- THE RESCALE
//   r(9)    = componentwise min(E_built - E_data, E_built + E_data)  <-- sign
// The f-rescale must live INSIDE the functor: f changes E_data's norm every
// iteration, and without renormalization the solver shrinks f to kill the
// residual. PRaDA's median Hartley focal is only the INIT for f here — never
// bake the median without this refinement (measured: baking alone pulls
// tumvi/room1 focal 32% off and 0.54 -> 6.71px).
template <int KMODEL>
class GravityEssentialAveragingCost
    : public AutoDiffCostFunctor<GravityEssentialAveragingCost<KMODEL>,
                                 9, 3, 3, 1, 3, 1> {
 public:
  explicit GravityEssentialAveragingCost(const Eigen::Matrix3d& F)
      : F_(F / F.norm()) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, const T* const focal, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E_built =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;

    const T f = focal[0];
    Eigen::Matrix<T, 3, 3> E_data = F_.cast<T>();
    // diag(f,f,1) * F * diag(f,f,1) done entrywise
    E_data(0, 0) *= f * f; E_data(0, 1) *= f * f;
    E_data(1, 0) *= f * f; E_data(1, 1) *= f * f;
    E_data(0, 2) *= f;     E_data(1, 2) *= f;
    E_data(2, 0) *= f;     E_data(2, 1) *= f;
    E_data *= T(M_SQRT2) / E_data.norm();

    const Eigen::Matrix<T, 3, 3> d1 = E_built - E_data;
    const Eigen::Matrix<T, 3, 3> d2 = E_built + E_data;
    const bool use1 = d1.squaredNorm() < d2.squaredNorm();
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        residuals[3 * r + c] = use1 ? d1(r, c) : d2(r, c);
    return true;
  }

 private:
  Eigen::Matrix3d F_;
};

// TWO-CAMERA variant of GravityEssentialAveragingCost (#22): view i and view j
// come from DIFFERENT physical cameras, so they carry different focals.
//   E_data = diag(f_j, f_j, 1) * F * diag(f_i, f_i, 1)
// i.e. ROW r is scaled by a_r = (f_j, f_j, 1) and COLUMN c by b_c = (f_i, f_i, 1).
// This is the same relation the single-focal version implements (F = K_j^-T E
// K_i^-1  =>  E = K_j^T F K_i, and K is diagonal hence symmetric); setting
// f_i = f_j here reproduces it entrywise, which is the regression test.
// The sqrt2 renormalisation must stay INSIDE the functor for the same reason as
// the single-focal case: both focals change E_data's norm every iteration, and
// without it the solver shrinks them to kill the residual.
template <int KMODEL>
class GravityEssentialAveragingCost2
    : public AutoDiffCostFunctor<GravityEssentialAveragingCost2<KMODEL>,
                                 9, 3, 3, 1, 3, 1, 1> {
 public:
  explicit GravityEssentialAveragingCost2(const Eigen::Matrix3d& F)
      : F_(F / F.norm()) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, const T* const focal_i,
                  const T* const focal_j, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E_built =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;

    const T fi = focal_i[0];
    const T fj = focal_j[0];
    const T a[3] = {fj, fj, T(1)};   // row scale   (view j / left)
    const T b[3] = {fi, fi, T(1)};   // column scale (view i / right)
    Eigen::Matrix<T, 3, 3> E_data = F_.cast<T>();
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) E_data(r, c) *= a[r] * b[c];
    E_data *= T(M_SQRT2) / E_data.norm();

    const Eigen::Matrix<T, 3, 3> d1 = E_built - E_data;
    const Eigen::Matrix<T, 3, 3> d2 = E_built + E_data;
    const bool use1 = d1.squaredNorm() < d2.squaredNorm();
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        residuals[3 * r + c] = use1 ? d1(r, c) : d2(r, c);
    return true;
  }

 private:
  Eigen::Matrix3d F_;
};

// DEAD (superseded by GravityEssentialAveragingCost): the old step 6-7
// stabilizer below put the focal in the z coordinate (diag(1,1,1/s)), which
// matched the pre-2026-08-02 baked-focal ray space, and held gravity fixed
// with only a single scale free.
// PRaDA fundamental<->essential consistency stabilizer, gravity-aligned variant
// (System::optimizeEssentialMatricescwise + EssentialMatrixComponentwiseCost).
// The averaged projective fundamentals F (fixed) must simultaneously become
// valid metric essentials under a SINGLE shared focal: this global rank-2 /
// equal-singular-value constraint pins the focal far more robustly than a
// per-pair scale search. Metric essential E(yaw,t) = Uj^T [t]x Ry(yaw) Ui;
// in our focal-in-z lifting F ~ diag(1,1,s) E diag(1,1,s) with s = f_true/
// f_gauge, so E ~ diag(1,1,1/s) F diag(1,1,1/s). Both sides normalized to
// Frobenius norm sqrt(2) (an essential's), sign ambiguity handled.
// params: yaw[1], t[3] (Sphere), s[1] (shared). Ui, Uj fixed (current gravity).
struct GravityFocalConsistencyCost
    : public AutoDiffCostFunctor<GravityFocalConsistencyCost, 9, 1, 3, 1> {
  GravityFocalConsistencyCost(const Eigen::Matrix3d& F,
                              const Eigen::Matrix3d& Ui,
                              const Eigen::Matrix3d& Uj)
      : F_(F.normalized()), Ui_(Ui), Uj_(Uj) {}
  template <typename T>
  bool operator()(const T* const yaw, const T* const t, const T* const s,
                  T* res) const {
    // Our essential, built our way (gravity + yaw + unit t) — canonical
    // (Frobenius sqrt2) by construction, so NOT normalized: it plays the role
    // of PRaDA's parameterized E. Verbatim EssentialMatrixComponentwiseCost
    // otherwise: normalize ONLY the F-derived essential to sqrt2; sign via
    // min(||E - Es||, ||E + Es||).
    Eigen::Matrix<T, 3, 3> tx;
    tx << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E =
        Uj_.cast<T>().transpose() * tx * RotationAboutY(yaw[0]) * Ui_.cast<T>();
    const Eigen::Matrix<T, 3, 1> d(T(1), T(1), T(1) / s[0]);
    Eigen::Matrix<T, 3, 3> Es = d.asDiagonal() * F_.cast<T>() * d.asDiagonal();
    Es *= (T(M_SQRT2) / (Es.norm() + T(1e-18)));
    const Eigen::Matrix<T, 3, 3> d1 = E - Es, d2 = E + Es;
    Eigen::Map<Eigen::Matrix<T, 3, 3>> r(res);
    r = (d1.squaredNorm() < d2.squaredNorm()) ? d1 : d2;
    return true;
  }
  static ceres::CostFunction* Create(const Eigen::Matrix3d& F,
                                     const Eigen::Matrix3d& Ui,
                                     const Eigen::Matrix3d& Uj) {
    return new ceres::AutoDiffCostFunction<GravityFocalConsistencyCost, 9, 1, 3,
                                           1>(
        new GravityFocalConsistencyCost(F, Ui, Uj));
  }
  const Eigen::Matrix3d F_, Ui_, Uj_;
};

// Pipeline-B family-scale step: after the projective stage the shared model is
// a member lambda*(f*, c*) of the scale family; this functor refines the ONE
// scalar s (applied to focal AND all poly coeffs; center untouched) jointly
// with gravity + per-pair poses under the metric gravity-aligned Sampson.
// Sliding ALONG the family diagonal is well-conditioned, unlike axis-wise
// focal-only / distortion-only moves. params: g_i[3], g_j[3], yaw[1], t[3], s[1].
template <int K>
class GravityCalibFamilyScaleCostFunctor
    : public AutoDiffCostFunctor<GravityCalibFamilyScaleCostFunctor<K>,
                                 1, 3, 3, 1, 3, 1> {
 public:
  GravityCalibFamilyScaleCostFunctor(const Eigen::Vector2d& pix_i,
                                     const Eigen::Vector2d& pix_j,
                                     const Eigen::Vector3d& center_scale_i,
                                     const Eigen::Vector3d& center_scale_j,
                                     const Eigen::Matrix<double, K, 1>& base)
      : pix_i_(pix_i), pix_j_(pix_j),
        cs_i_(center_scale_i), cs_j_(center_scale_j), base_(base) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, const T* const s, T* residuals) const {
    T calib_eff[K];
    calib_eff[0] = T(base_[0]) * s[0];
    calib_eff[1] = T(base_[1]);
    calib_eff[2] = T(base_[2]);
    for (int m = 3; m < K; ++m) calib_eff[m] = T(base_[m]) * s[0];
    const T pi[2] = {T(pix_i_[0]), T(pix_i_[1])};
    const T pj[2] = {T(pix_j_[0]), T(pix_j_[1])};
    Eigen::Matrix<T, 3, 1> ray_i, ray_j;
    Eigen::Matrix<T, 3, 2> J_i, J_j;
    PolynomialDivisionMap<T, K>(pi, cs_i_[2], calib_eff, &ray_i, &J_i);
    PolynomialDivisionMap<T, K>(pj, cs_j_[2], calib_eff, &ray_j, &J_j);
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;
    residuals[0] = SampsonErrorJac<T>(E, ray_i, ray_j, J_i, J_j);
    return true;
  }

 private:
  const Eigen::Vector2d pix_i_, pix_j_;
  const Eigen::Vector3d cs_i_, cs_j_;
  const Eigen::Matrix<double, K, 1> base_;
};

// Pipeline-B projective stage: per-pair FREE fundamental matrix (9 params, up
// to scale — use a Sphere manifold) acting on division-lifted points of a
// SHARED camera. Focal/center stay FIXED (gauge) in this stage — the free F
// absorbs the scale family, so distortion is estimated without the
// (lambda*f, lambda*c) valley. params: F[9] (row-major), calib[K].
template <int K>
class FundamentalCalibSampsonCostFunctor
    : public AutoDiffCostFunctor<FundamentalCalibSampsonCostFunctor<K>,
                                 1, 9, K> {
 public:
  FundamentalCalibSampsonCostFunctor(const Eigen::Vector2d& pix_i,
                                     const Eigen::Vector2d& pix_j,
                                     const Eigen::Vector3d& center_scale_i,
                                     const Eigen::Vector3d& center_scale_j)
      : pix_i_(pix_i), pix_j_(pix_j),
        cs_i_(center_scale_i), cs_j_(center_scale_j) {}

  template <typename T>
  bool operator()(const T* const F_raw, const T* const calib,
                  T* residuals) const {
    const T pi[2] = {T(pix_i_[0]), T(pix_i_[1])};
    const T pj[2] = {T(pix_j_[0]), T(pix_j_[1])};
    Eigen::Matrix<T, 3, 1> ray_i, ray_j;
    Eigen::Matrix<T, 3, 2> J_i, J_j;
    PolynomialDivisionMap<T, K>(pi, cs_i_[2], calib, &ray_i, &J_i);
    PolynomialDivisionMap<T, K>(pj, cs_j_[2], calib, &ray_j, &J_j);
    // DISTORTION-ONLY rays (PRaDA space). PolynomialDivisionMap returns
    // ray = [x, y, z] with z = f + sum_m c_m r^{2m}. Dividing z by the focal
    // gives z~ = 1 + sum_m (c_m/f) r^{2m}, i.e. PRaDA's polynomial normalised
    // to leading coefficient 1 (PolynomialIntegrationSolver.cpp:72), and
    //     ray ~ diag(1/f,1/f,1) * [x, y, z~].
    // Therefore  ray_j^T E ray_i = 0  <=>  r~_j^T diag(f,f,1) E diag(f,f,1) r~_i = 0,
    // so F estimated HERE is a true FUNDAMENTAL matrix with
    //     E = diag(f,f,1) * F * diag(f,f,1)      (PRaDA E_static = calibA F calibB).
    // Applying F to the fully-calibrated ray instead would make F an ESSENTIAL
    // matrix with the focal baked in -- from which focal is NOT identifiable,
    // which is why focal used to be imported from GeoCalib and patched by a
    // single global scalar. Keep the focal FIXED while solving for F here: r~ is
    // invariant to scaling (f, c_1..c_m) together, so calib[0] is a pure gauge
    // in this stage and the focal is recovered later, from the essential fit.
    const T inv_f = T(1) / calib[0];
    ray_i[2] *= inv_f;
    ray_j[2] *= inv_f;
    J_i(2, 0) *= inv_f;
    J_i(2, 1) *= inv_f;
    J_j(2, 0) *= inv_f;
    J_j(2, 1) *= inv_f;
    const Eigen::Map<const Eigen::Matrix<T, 3, 3, Eigen::RowMajor>> F(F_raw);
    // Constraint r~_j^T F r~_i = 0.
    residuals[0] = SampsonErrorJac<T>(F, ray_i, ray_j, J_i, J_j);
    return true;
  }

 private:
  const Eigen::Vector2d pix_i_, pix_j_;
  const Eigen::Vector3d cs_i_, cs_j_;
};

// TWO-CAMERA variant of FundamentalCalibSampsonCostFunctor (#22): view i and
// view j are lifted by DIFFERENT calibration blocks. Each ray is divided by ITS
// OWN focal, so the F estimated here relates the two distortion-only spaces and
// the essential is recovered with the two focals:
//     E = diag(f_j, f_j, 1) * F * diag(f_i, f_i, 1)
// (see GravityEssentialAveragingCost2). With calib_i == calib_j this is
// identical to the single-block functor, which is how it is regression-tested.
//
// Ceres FORBIDS passing the same parameter block twice to one residual, so this
// functor must NOT be used for same-camera pairs -- the caller dispatches on
// group(i) == group(j) and uses the single-block functor there. That is the same
// rule GravityCalibSampsonSharedCostFunctor exists for below.
template <int K>
class FundamentalCalibSampsonCostFunctor2
    : public AutoDiffCostFunctor<FundamentalCalibSampsonCostFunctor2<K>,
                                 1, 9, K, K> {
 public:
  FundamentalCalibSampsonCostFunctor2(const Eigen::Vector2d& pix_i,
                                      const Eigen::Vector2d& pix_j,
                                      const Eigen::Vector3d& center_scale_i,
                                      const Eigen::Vector3d& center_scale_j)
      : pix_i_(pix_i), pix_j_(pix_j),
        cs_i_(center_scale_i), cs_j_(center_scale_j) {}

  template <typename T>
  bool operator()(const T* const F_raw, const T* const calib_i,
                  const T* const calib_j, T* residuals) const {
    const T pi[2] = {T(pix_i_[0]), T(pix_i_[1])};
    const T pj[2] = {T(pix_j_[0]), T(pix_j_[1])};
    Eigen::Matrix<T, 3, 1> ray_i, ray_j;
    Eigen::Matrix<T, 3, 2> J_i, J_j;
    PolynomialDivisionMap<T, K>(pi, cs_i_[2], calib_i, &ray_i, &J_i);
    PolynomialDivisionMap<T, K>(pj, cs_j_[2], calib_j, &ray_j, &J_j);
    const T inv_fi = T(1) / calib_i[0];
    const T inv_fj = T(1) / calib_j[0];
    ray_i[2] *= inv_fi;
    J_i(2, 0) *= inv_fi;
    J_i(2, 1) *= inv_fi;
    ray_j[2] *= inv_fj;
    J_j(2, 0) *= inv_fj;
    J_j(2, 1) *= inv_fj;
    const Eigen::Map<const Eigen::Matrix<T, 3, 3, Eigen::RowMajor>> F(F_raw);
    residuals[0] = SampsonErrorJac<T>(F, ray_i, ray_j, J_i, J_j);
    return true;
  }

 private:
  const Eigen::Vector2d pix_i_, pix_j_;
  const Eigen::Vector3d cs_i_, cs_j_;
};

// Shared-camera variant of GravityCalibSampsonCostFunctor: ONE calib block used
// for both views (PRaDA same_camera). Needed because ceres forbids passing the
// same parameter block twice to one residual. params: g_i[3], g_j[3], yaw[1],
// t[3], calib[K].
template <int K>
class GravityCalibSampsonSharedCostFunctor
    : public AutoDiffCostFunctor<GravityCalibSampsonSharedCostFunctor<K>,
                                 1, 3, 3, 1, 3, K> {
 public:
  GravityCalibSampsonSharedCostFunctor(const Eigen::Vector2d& pix_i,
                                       const Eigen::Vector2d& pix_j,
                                       const Eigen::Vector3d& center_scale_i,
                                       const Eigen::Vector3d& center_scale_j)
      : pix_i_(pix_i), pix_j_(pix_j),
        cs_i_(center_scale_i), cs_j_(center_scale_j) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, const T* const calib, T* residuals) const {
    const T pi[2] = {T(pix_i_[0]), T(pix_i_[1])};
    const T pj[2] = {T(pix_j_[0]), T(pix_j_[1])};
    Eigen::Matrix<T, 3, 1> ray_i, ray_j;
    Eigen::Matrix<T, 3, 2> J_i, J_j;
    PolynomialDivisionMap<T, K>(pi, cs_i_[2], calib, &ray_i, &J_i);
    PolynomialDivisionMap<T, K>(pj, cs_j_[2], calib, &ray_j, &J_j);
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;
    residuals[0] = SampsonErrorJac<T>(E, ray_i, ray_j, J_i, J_j);
    return true;
  }

 private:
  const Eigen::Vector2d pix_i_, pix_j_;
  const Eigen::Vector3d cs_i_, cs_j_;
};

// Camera-aware, gravity fixed. Rays/Jacobians pre-aligned by prior gravity.
// params: yaw[1], t[3].
class UprightSampsonJacCostFunctor
    : public AutoDiffCostFunctor<UprightSampsonJacCostFunctor, 1, 1, 3> {
 public:
  UprightSampsonJacCostFunctor(const Eigen::Vector3d& ray1,
                               const Eigen::Vector3d& ray2,
                               const Eigen::Matrix<double, 3, 2>& J1,
                               const Eigen::Matrix<double, 3, 2>& J2)
      : ray1_(ray1), ray2_(ray2), J1_(J1), J2_(J2) {}

  template <typename T>
  bool operator()(const T* const yaw, const T* const t, T* residuals) const {
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E = t_x * RotationAboutY(yaw[0]);
    residuals[0] = SampsonErrorJac<T>(E, ray1_.cast<T>(), ray2_.cast<T>(),
                                      J1_.cast<T>(), J2_.cast<T>());
    return true;
  }

 private:
  const Eigen::Vector3d ray1_, ray2_;
  const Eigen::Matrix<double, 3, 2> J1_, J2_;
};

// Camera-aware, gravity as full S^2 vectors (use CreateSphereManifold<3>()).
// params: g_i[3], g_j[3], yaw[1], t[3]. Rays/Jacobians in the ORIGINAL frame.
class GravityAlignedSampsonJacCostFunctor
    : public AutoDiffCostFunctor<GravityAlignedSampsonJacCostFunctor,
                                 1, 3, 3, 1, 3> {
 public:
  GravityAlignedSampsonJacCostFunctor(const Eigen::Vector3d& ray1,
                                      const Eigen::Vector3d& ray2,
                                      const Eigen::Matrix<double, 3, 2>& J1,
                                      const Eigen::Matrix<double, 3, 2>& J2)
      : ray1_(ray1), ray2_(ray2), J1_(J1), J2_(J2) {}

  template <typename T>
  bool operator()(const T* const g_i, const T* const g_j, const T* const yaw,
                  const T* const t, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gi =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_i).normalized();
    const Eigen::Matrix<T, 3, 1> gj =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g_j).normalized();
    const Eigen::Matrix<T, 3, 3> Ui = AlignVectorToYDiff<T>(gi);
    const Eigen::Matrix<T, 3, 3> Uj = AlignVectorToYDiff<T>(gj);
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E =
        Uj.transpose() * t_x * RotationAboutY(yaw[0]) * Ui;
    residuals[0] = SampsonErrorJac<T>(E, ray1_.cast<T>(), ray2_.cast<T>(),
                                      J1_.cast<T>(), J2_.cast<T>());
    return true;
  }

 private:
  const Eigen::Vector3d ray1_, ray2_;
  const Eigen::Matrix<double, 3, 2> J1_, J2_;
};

// Gravity fixed. params: yaw[1], t[3] (t on a sphere manifold externally).
class UprightSampsonCostFunctor
    : public AutoDiffCostFunctor<UprightSampsonCostFunctor, 1, 1, 3> {
 public:
  UprightSampsonCostFunctor(const Eigen::Vector3d& ray1_aligned,
                            const Eigen::Vector3d& ray2_aligned)
      : ray1_(ray1_aligned), ray2_(ray2_aligned) {}

  template <typename T>
  bool operator()(const T* const yaw, const T* const t, T* residuals) const {
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E = t_x * RotationAboutY(yaw[0]);
    residuals[0] = SampsonError<T>(E, ray1_.cast<T>(), ray2_.cast<T>());
    return true;
  }

 private:
  const Eigen::Vector3d ray1_;
  const Eigen::Vector3d ray2_;
};

// Gravity refined. params: delta_i[2], delta_j[2], yaw[1], t[3].
// Rays are pre-aligned by the prior gravity (U0_i, U0_j) on the host.
class GravityAlignedSampsonCostFunctor
    : public AutoDiffCostFunctor<GravityAlignedSampsonCostFunctor,
                                 1, 2, 2, 1, 3> {
 public:
  GravityAlignedSampsonCostFunctor(const Eigen::Vector3d& ray1_aligned,
                                   const Eigen::Vector3d& ray2_aligned)
      : ray1_(ray1_aligned), ray2_(ray2_aligned) {}

  template <typename T>
  bool operator()(const T* const delta_i,
                  const T* const delta_j,
                  const T* const yaw,
                  const T* const t,
                  T* residuals) const {
    const Eigen::Matrix<T, 3, 1> r1 =
        GravityCorrectionRotation(delta_i) * ray1_.cast<T>();
    const Eigen::Matrix<T, 3, 1> r2 =
        GravityCorrectionRotation(delta_j) * ray2_.cast<T>();
    Eigen::Matrix<T, 3, 3> t_x;
    t_x << T(0), -t[2], t[1], t[2], T(0), -t[0], -t[1], t[0], T(0);
    const Eigen::Matrix<T, 3, 3> E = t_x * RotationAboutY(yaw[0]);
    residuals[0] = SampsonError<T>(E, r1, r2);
    return true;
  }

 private:
  const Eigen::Vector3d ray1_;
  const Eigen::Vector3d ray2_;
};

// --- Bayesian gravity priors (docs/bayesian_gravity.md) --------------------

// Deterministic orthonormal tangent basis B=[b1 b2] (3x2) at unit g. Matches
// tools/lib_s2.py:tangent_basis so the Python validation and C++ agree.
inline Eigen::Matrix<double, 3, 2> TangentBasisD(const Eigen::Vector3d& g_in) {
  const Eigen::Vector3d g = g_in.normalized();
  int k = 0;
  g.cwiseAbs().minCoeff(&k);
  Eigen::Vector3d e = Eigen::Vector3d::Zero();
  e[k] = 1.0;
  const Eigen::Vector3d b1 = g.cross(e).normalized();
  const Eigen::Vector3d b2 = g.cross(b1);
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = b1;
  B.col(1) = b2;
  return B;
}

// Log map of unit g at fixed base ghat, in the fixed 2D basis B (3x2).
// Guarded for autodiff at g==ghat (theta -> 0).
template <typename T>
Eigen::Matrix<T, 2, 1> LogMapS2(const Eigen::Matrix<T, 3, 1>& g,
                                const Eigen::Vector3d& ghat,
                                const Eigen::Matrix<double, 3, 2>& B) {
  const Eigen::Matrix<T, 3, 1> gh = ghat.cast<T>();
  T c = gh.dot(g);
  c = ceres::fmin(ceres::fmax(c, T(-1.0)), T(1.0));
  const Eigen::Matrix<T, 3, 1> perp = g - c * gh;
  const T n = ceres::sqrt(perp.squaredNorm() + T(1e-18));
  const T theta = ceres::atan2(n, c);
  const Eigen::Matrix<T, 3, 1> v3 = (theta / n) * perp;
  return B.cast<T>().transpose() * v3;
}

// Anisotropic prior: residual = W * LogMap_ghat(g), W = chol(Sigma^{-1})^T (2x2).
struct AnisotropicGravityPriorCostFunctor {
  AnisotropicGravityPriorCostFunctor(const Eigen::Vector3d& prior,
                                     const Eigen::Matrix2d& W)
      : prior_(prior.normalized()), W_(W), B_(TangentBasisD(prior)) {}
  template <typename T>
  bool operator()(const T* const g, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gn =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g).normalized();
    const Eigen::Matrix<T, 2, 1> delta = LogMapS2<T>(gn, prior_, B_);
    const Eigen::Matrix<T, 2, 1> r = W_.cast<T>() * delta;
    residuals[0] = r[0];
    residuals[1] = r[1];
    return true;
  }
  static ceres::CostFunction* Create(const Eigen::Vector3d& prior,
                                     const Eigen::Matrix2d& W) {
    return new ceres::AutoDiffCostFunction<AnisotropicGravityPriorCostFunctor,
                                           2, 3>(
        new AnisotropicGravityPriorCostFunctor(prior, W));
  }
  const Eigen::Vector3d prior_;
  const Eigen::Matrix2d W_;
  const Eigen::Matrix<double, 3, 2> B_;
};

// Shared-bias prior: residual = W * (LogMap_ghat(g) - A * beta). beta (2-vec)
// is a single global block shared by all images (world-tilt bias).
struct BiasedGravityPriorCostFunctor {
  BiasedGravityPriorCostFunctor(const Eigen::Vector3d& prior,
                                const Eigen::Matrix2d& W,
                                const Eigen::Matrix2d& A)
      : prior_(prior.normalized()), W_(W), A_(A), B_(TangentBasisD(prior)) {}
  template <typename T>
  bool operator()(const T* const g, const T* const beta, T* residuals) const {
    const Eigen::Matrix<T, 3, 1> gn =
        Eigen::Map<const Eigen::Matrix<T, 3, 1>>(g).normalized();
    const Eigen::Matrix<T, 2, 1> delta = LogMapS2<T>(gn, prior_, B_);
    const Eigen::Matrix<T, 2, 1> b(beta[0], beta[1]);
    const Eigen::Matrix<T, 2, 1> r = W_.cast<T>() * (delta - A_.cast<T>() * b);
    residuals[0] = r[0];
    residuals[1] = r[1];
    return true;
  }
  static ceres::CostFunction* Create(const Eigen::Vector3d& prior,
                                     const Eigen::Matrix2d& W,
                                     const Eigen::Matrix2d& A) {
    return new ceres::AutoDiffCostFunction<BiasedGravityPriorCostFunctor,
                                           2, 3, 2>(
        new BiasedGravityPriorCostFunctor(prior, W, A));
  }
  const Eigen::Vector3d prior_;
  const Eigen::Matrix2d W_;
  const Eigen::Matrix2d A_;
  const Eigen::Matrix<double, 3, 2> B_;
};

// Weak Gaussian prior on beta: residual = beta / sigma_beta.
struct BetaPriorCostFunctor {
  explicit BetaPriorCostFunctor(double sigma_beta)
      : inv_sigma_(1.0 / sigma_beta) {}
  template <typename T>
  bool operator()(const T* const beta, T* residuals) const {
    residuals[0] = T(inv_sigma_) * beta[0];
    residuals[1] = T(inv_sigma_) * beta[1];
    return true;
  }
  static ceres::CostFunction* Create(double sigma_beta) {
    return new ceres::AutoDiffCostFunction<BetaPriorCostFunctor, 2, 2>(
        new BetaPriorCostFunctor(sigma_beta));
  }
  const double inv_sigma_;
};

}  // namespace gravity_averaging
