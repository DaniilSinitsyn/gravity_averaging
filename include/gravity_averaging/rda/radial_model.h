#pragma once
// Radial fundamental matrix with a variable number of division coefficients.
//
// Reference RDA (Solonets, Sinitsyn, Cremers, WACV 2026) averages radial
// fundamental matrices carrying ONE division coefficient.  The construction
// generalises to n, and this header implements the general case so that the
// n = 1 baseline and the n > 1 extension share one code path.
//
// Division model, r = |x|:
//   undistorted ray  u = [x, y, 1 + xi_1 r^2 + ... + xi_n r^(2n)]
// u is LINEAR in the coefficients, so lifting the image point to
//   q = [r^(2n), ..., r^2, x, y, 1]                (n + 3 entries)
// makes the epipolar constraint bilinear:
//   q_l^T Fr q_r = 0,   Fr = Delta(xi_l) F Delta(xi_r)^T
// with Delta (n+3)x3 and Fr (n+3)x(n+3).  The last three rows of Delta are the
// identity, so Fr.bottomRightCorner(3,3) IS F.
//
// NOTE ON n.  n = 1 is the only setting that survives noise: Fr has
// (n+3)^2 - 1 free parameters against 7 + n degrees of freedom, and the added
// coefficients multiply r^4, r^6, ... which are tiny for r < 1.  The extension
// is provided to quantify that breakdown, not as a recommended setting.
#include <Eigen/Core>
#include <vector>

namespace gravity_averaging::rda {

using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using Mat3 = Eigen::Matrix3d;

// [N,2] centred, scale-normalised points -> [N, n+3] lifted points.
Mat Lift(const Eigen::Ref<const Mat>& x, int n);

// One point lifted, and d(q)/d(x) as an (n+3) x 2 matrix. The lift is
// non-linear in the image point (it contains r^2, ..., r^(2n)), so a Sampson
// error on the lifted constraint needs this Jacobian; using the plain
// algebraic residual instead weights points by their radius, which is exactly
// the wrong bias when the radius is what carries the distortion signal.
Vec LiftPoint(const Eigen::Vector2d& x, int n);
Mat LiftPointJacobian(const Eigen::Vector2d& x, int n);

// Sampson error of the lifted epipolar constraint q_l^T Fr q_r = 0, in the
// units of the (centred, scale-normalised) image points.
double SampsonLifted(const Eigen::Ref<const Mat>& Fr,
                     const Eigen::Vector2d& x1, const Eigen::Vector2d& x2,
                     int n);

// Division coefficients -> Delta, (n+3) x 3.
Mat Delta(const Eigen::Ref<const Vec>& xis);

// Fr = Delta(xi_l) F Delta(xi_r)^T.
Mat RadialF(const Mat3& F, const Eigen::Ref<const Vec>& xi_l,
            const Eigen::Ref<const Vec>& xi_r);

// The 3x3 fundamental block that Delta's identity rows leave intact.
Mat3 FFromRadialF(const Eigen::Ref<const Mat>& Fr, int n);

// Read the n division coefficients back out of Fr (left or right side).
Vec CoeffsFromRadialF(const Eigen::Ref<const Mat>& Fr, int n, bool left);

// Calibration matrix, principal point at the origin of centred coordinates.
Mat3 KOf(double f);

// Essential matrix of a pair, Eq. (15):
//   E = K(f_i)^T Delta^dag(xi_i) Fr Delta^dag(xi_j)^T K(f_j)
Mat3 EOfPair(const Eigen::Ref<const Mat>& Fr, double f_i,
             const Eigen::Ref<const Vec>& xi_i, double f_j,
             const Eigen::Ref<const Vec>& xi_j);

// Distance to the normalised essential manifold, Eq. (10):
//   D_E(A) = ((s1 - s2)^2 + 2 s3^2) / ||A||_F^2
double DistanceToEssential(const Mat3& A);

// The same quantity split into the two terms whose squares sum to it:
//   r = [ (s1 - s2) / ||A||_F ,  sqrt(2) s3 / ||A||_F ]
//
// Ceres minimises a sum of SQUARED residuals, so handing it sqrt(D_E) as a
// single residual is algebraically right and numerically poor: the derivative
// of a square root diverges as D_E -> 0, exactly where the solution lives, and
// numeric differentiation across it drifts. These two residuals are smooth
// there and need no clamp.
Eigen::Vector2d EssentialResiduals(const Mat3& A);

}  // namespace gravity_averaging::rda
