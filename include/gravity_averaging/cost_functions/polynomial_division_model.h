// Polynomial division camera model (PRaDA), templated for Ceres autodiff.
//
// A single universal distortion representation: any camera model is fit to this
// one (by sampling its unprojection and least-squares fitting the polynomial),
// then optimized inside the reconstruction. The projective map keeps distortion
// in the ray's z-component so it is CLOSED-FORM and differentiable w.r.t. focal,
// the principal point, and the distortion coefficients (no iterative unproj).
//
//   ray = ( (px-cx)/scale, (py-cy)/scale, z ),   r^2 = x^2 + y^2,
//   z   = focal + sum_{m=1}^{K-3} calib[2+m] * r^(2m),
//   calib = [focal, cx, cy, poly_1, ..., poly_{K-3}]   (K optimized params),
//   scale is the only fixed per-camera constant.
//
// EVEN-POWER radial division model (PRaDA parameterization for these lenses):
// the principal point (cx, cy) is ESTIMATED (calib[1], calib[2]) -- fixing it at
// the image center caps calibration at 12-54 px on offset-PP lenses -- and the
// distortion is a polynomial in r^2 only (physically-correct radial terms r^2,
// r^4, r^6, r^8). K=7 = focal + center(2) + 4 even coeffs (the "7-param" model:
// cx cy f p2 p4 p6 p8, scale fixed). All powers are integer powers of r^2, so no
// sqrt / no NaN-at-center epsilon is needed.
//
// Also returns J = d(ray)/d(pixel) (3x2) for the Sampson denominator.

#pragma once

#include <Eigen/Core>
#include <ceres/ceres.h>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


template <typename T, int K>
void PolynomialDivisionMap(const T* const px_py,
                           double scale,
                           const T* const calib,  // [focal, cx, cy, poly_1..]
                           Eigen::Matrix<T, 3, 1>* ray,
                           Eigen::Matrix<T, 3, 2>* jac) {
  const T x = (px_py[0] - calib[1]) / T(scale);   // cx = calib[1] (estimated)
  const T y = (px_py[1] - calib[2]) / T(scale);   // cy = calib[2] (estimated)
  const T r2 = x * x + y * y;

  // z = focal + sum_{m=1}^{K-3} calib[2+m] (r^2)^m   (even powers r^2, r^4, ...);
  // d z/d(head) = a*head with a = sum_{m} calib[2+m] * 2m * (r^2)^(m-1).
  T z = calib[0];
  T a = T(0);
  T r2pm1 = T(1);  // (r^2)^(m-1), starts at (r^2)^0 for m=1
  for (int m = 1; m <= K - 3; ++m) {
    z += calib[2 + m] * r2pm1 * r2;          // calib[2+m] * (r^2)^m -> r^(2m)
    a += calib[2 + m] * T(2 * m) * r2pm1;
    r2pm1 *= r2;                             // integer powers of r^2 -> no sqrt
  }

  (*ray) << x, y, z;
  // d(ray)/d(pixel): x,y differentiate the (px - cx)/scale map; z through r^2.
  const T inv_s = T(1) / T(scale);
  (*jac) << inv_s, T(0), T(0), inv_s, a * x * inv_s, a * y * inv_s;
}

}  // namespace gravity_averaging
