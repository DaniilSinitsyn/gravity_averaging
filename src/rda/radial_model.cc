#include "gravity_averaging/rda/radial_model.h"

#include <Eigen/SVD>
#include <cmath>
#include <limits>

namespace gravity_averaging::rda {

Mat Lift(const Eigen::Ref<const Mat>& x, int n) {
  const Eigen::Index N = x.rows();
  Mat q(N, n + 3);
  const Vec r2 = x.rowwise().squaredNorm();
  for (int k = 0; k < n; ++k) {           // r^(2n) first, r^2 last
    const int power = n - k;
    q.col(k) = r2.array().pow(power);
  }
  q.col(n) = x.col(0);
  q.col(n + 1) = x.col(1);
  q.col(n + 2).setOnes();
  return q;
}

Vec LiftPoint(const Eigen::Vector2d& x, int n) {
  Vec q(n + 3);
  const double r2 = x.squaredNorm();
  for (int k = 0; k < n; ++k) q[k] = std::pow(r2, n - k);
  q[n] = x.x();
  q[n + 1] = x.y();
  q[n + 2] = 1.0;
  return q;
}

Mat LiftPointJacobian(const Eigen::Vector2d& x, int n) {
  Mat J = Mat::Zero(n + 3, 2);
  const double r2 = x.squaredNorm();
  for (int k = 0; k < n; ++k) {
    const int m = n - k;                      // q[k] = r^(2m)
    const double d = 2.0 * m * std::pow(r2, m - 1);  // d(r^2m)/d(r^2) * 2
    J(k, 0) = d * x.x();
    J(k, 1) = d * x.y();
  }
  J(n, 0) = 1.0;
  J(n + 1, 1) = 1.0;
  return J;
}

double SampsonLifted(const Eigen::Ref<const Mat>& Fr,
                     const Eigen::Vector2d& x1, const Eigen::Vector2d& x2,
                     int n) {
  const Vec q1 = LiftPoint(x1, n);
  const Vec q2 = LiftPoint(x2, n);
  const Mat J1 = LiftPointJacobian(x1, n);
  const Mat J2 = LiftPointJacobian(x2, n);
  const double num = q1.dot(Fr * q2);
  // d(q1^T Fr q2) / d(x1) = (Fr q2)^T J1 ; / d(x2) = (Fr^T q1)^T J2
  const Eigen::Vector2d g1 = J1.transpose() * (Fr * q2);
  const Eigen::Vector2d g2 = J2.transpose() * (Fr.transpose() * q1);
  const double den2 = g1.squaredNorm() + g2.squaredNorm();
  if (den2 < 1e-300) return std::numeric_limits<double>::infinity();
  return std::abs(num) / std::sqrt(den2);
}

Mat Delta(const Eigen::Ref<const Vec>& xis) {
  const int n = static_cast<int>(xis.size());
  Mat D = Mat::Zero(n + 3, 3);
  for (int i = 0; i < n; ++i) D(i, 2) = xis[n - 1 - i];
  D(n, 0) = D(n + 1, 1) = D(n + 2, 2) = 1.0;
  return D;
}

Mat RadialF(const Mat3& F, const Eigen::Ref<const Vec>& xi_l,
            const Eigen::Ref<const Vec>& xi_r) {
  return Delta(xi_l) * F * Delta(xi_r).transpose();
}

Mat3 FFromRadialF(const Eigen::Ref<const Mat>& Fr, int n) {
  return Fr.block(n, n, 3, 3);
}

Vec CoeffsFromRadialF(const Eigen::Ref<const Mat>& Fr, int n, bool left) {
  const Mat3 F = FFromRadialF(Fr, n);
  Vec out(n);
  if (left) {
    Eigen::Index j;
    F.row(2).cwiseAbs().maxCoeff(&j);
    const double den = F(2, j);
    if (std::abs(den) < 1e-300) return Vec::Constant(n, std::nan(""));
    for (int k = 0; k < n; ++k) out[k] = Fr(n - 1 - k, n + j) / den;
  } else {
    Eigen::Index i;
    F.col(2).cwiseAbs().maxCoeff(&i);
    const double den = F(i, 2);
    if (std::abs(den) < 1e-300) return Vec::Constant(n, std::nan(""));
    for (int k = 0; k < n; ++k) out[k] = Fr(n + i, n - 1 - k) / den;
  }
  return out;
}

Eigen::Vector2d EssentialResiduals(const Mat3& A) {
  const Eigen::JacobiSVD<Mat3> svd(A);
  const Eigen::Vector3d s = svd.singularValues();
  const double norm = A.norm();
  if (norm < 1e-300) return Eigen::Vector2d::Zero();
  return Eigen::Vector2d((s[0] - s[1]) / norm,
                         std::sqrt(2.0) * s[2] / norm);
}

Mat3 KOf(double f) {
  Mat3 K = Mat3::Identity();
  K(0, 0) = K(1, 1) = f;
  return K;
}

Mat3 EOfPair(const Eigen::Ref<const Mat>& Fr, double f_i,
             const Eigen::Ref<const Vec>& xi_i, double f_j,
             const Eigen::Ref<const Vec>& xi_j) {
  const Mat Dli = Delta(xi_i).completeOrthogonalDecomposition().pseudoInverse();
  const Mat Dlj = Delta(xi_j).completeOrthogonalDecomposition().pseudoInverse();
  return KOf(f_i).transpose() * (Dli * Fr * Dlj.transpose()) * KOf(f_j);
}

double DistanceToEssential(const Mat3& A) {
  const Eigen::JacobiSVD<Mat3> svd(A);
  const Eigen::Vector3d s = svd.singularValues();
  const double fro2 = A.squaredNorm();
  if (fro2 < 1e-300) return 0.0;
  const double d = (s[0] - s[1]) * (s[0] - s[1]) + 2.0 * s[2] * s[2];
  return d / fro2;
}

}  // namespace gravity_averaging::rda
