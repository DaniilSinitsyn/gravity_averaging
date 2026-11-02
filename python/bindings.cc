// Python bindings for gravity_averaging.
//
// The module is deliberately standalone: it does NOT require a patched
// pycolmap. Our entry points take plain arrays (correspondences, priors) and
// return plain arrays, so a driver pairs this module with upstream pycolmap for
// database and reconstruction I/O.
#include "gravity_averaging/rda/averaging.h"
#include "gravity_averaging/rda/estimator.h"
#include "gravity_averaging/rda/radial_model.h"
#include "gravity_averaging/sampson.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace gravity_averaging;

namespace {

void BindOptions(py::module& m) {
  py::class_<GravitySampsonOptions>(m, "GravitySampsonOptions")
      .def(py::init<>())
#define GA_OPT(name) .def_readwrite(#name, &GravitySampsonOptions::name)
      GA_OPT(ransac_thresh)
      GA_OPT(inlier_thresh_first)
      GA_OPT(inlier_thresh_final)
      GA_OPT(ransac_min_iters)
      GA_OPT(ransac_max_iters)
      GA_OPT(ransac_confidence)
      GA_OPT(min_inliers)
      GA_OPT(lo_iters)
      GA_OPT(skip_stage7)
      GA_OPT(prefilter_fundamental)
      GA_OPT(prefilter_thresh_px)
      GA_OPT(cauchy_scale)
      GA_OPT(max_solver_iters)
      GA_OPT(prior_weight)
      GA_OPT(random_seed)
      GA_OPT(num_threads)
      GA_OPT(global_rounds)
      GA_OPT(loose_factor)
      GA_OPT(general_rot_sigma_deg)
      GA_OPT(min_inlier_ratio)
      GA_OPT(pair_gate_factor)
      GA_OPT(general_ransac_iters)
      GA_OPT(compute_covariance)
      GA_OPT(focal_prior_rel_sigma)
      GA_OPT(dist_prior_sigma)
      GA_OPT(optimize_focal)
      GA_OPT(optimize_center)
      GA_OPT(shared_calib)
      GA_OPT(camera_group)
      GA_OPT(pipeline)
      GA_OPT(linear_solver)
      GA_OPT(min_focal_extractions)
      GA_OPT(use_hartley_init)
      GA_OPT(center_prior_rel)
      GA_OPT(svd_outer_iters)
      GA_OPT(svd_irls_iters)
      GA_OPT(svd_scale_deg)
      GA_OPT(use_analytic_sampson)
      GA_OPT(model_shared_bias)
      GA_OPT(bias_sigma_rad)
      GA_OPT(apply_focal_consistency);
#undef GA_OPT
}

void BindGravity(py::module& m) {
  m.def("run_gravity_sampson", &RunGravitySampsonPipeline, py::arg("node_i"),
        py::arg("node_j"), py::arg("rays1"), py::arg("rays2"), py::arg("jac1"),
        py::arg("jac2"), py::arg("gravity_prior"), py::arg("options"),
        py::arg("prior_sigmas"),
        "Gravity-aligned two-view Sampson pipeline (Stage 1 pairwise -> SVD "
        "aggregation -> Stage 3 global).\n\n"
        "rays{1,2}[p] is (M_p x 3) UNNORMALIZED camera rays [x, y, 1]; "
        "jac{1,2}[p] is (M_p x 6), each row the row-major 3x2 d(ray)/d(pixel) "
        "of the SAME map, so its third row is zero for a pinhole. "
        "gravity_prior is (N x 3) in the COLMAP down hemisphere.\n\n"
        "Returns (gravity N x 3, per-node posterior sigma N in radians; -1 "
        "where options.compute_covariance is off).");

  m.def("run_gravity_calib_sampson", &RunGravityCalibSampsonPipeline,
        py::arg("node_i"), py::arg("node_j"), py::arg("pix1"), py::arg("pix2"),
        py::arg("calib0"), py::arg("center_scale"), py::arg("gravity_prior"),
        py::arg("options"), py::arg("prior_sigmas"),
        "Joint gravity + calibration pipeline (Stages I-III).\n\n"
        "pix{1,2}[p] is (M_p x 2) PIXEL correspondences; calib0 is (N x K) "
        "rows = [focal, cx, cy, poly_1..poly_{K-3}] with the focal "
        "scale-normalized and cx/cy in pixels; center_scale is (N x 3) rows = "
        "(cx, cy, scale).\n\n"
        "Returns (gravity N x 3, calib N x K, final Sampson inlier fraction, "
        "pair_nodes P x 2, pair_yaw P, pair_t P x 3). The per-pair pose is "
        "gravity-ALIGNED: R_ij = Uj^T Ry(yaw) Ui, t_ij = Uj^T t.");

  m.def("run_bayesian_gravity_sampson", &RunBayesianGravitySampsonPipeline,
        py::arg("node_i"), py::arg("node_j"), py::arg("rays1"),
        py::arg("rays2"), py::arg("jac1"), py::arg("jac2"),
        py::arg("gravity_prior"), py::arg("prior_W"), py::arg("bias_A"),
        py::arg("anchor_nodes"), py::arg("options"), py::arg("prior_sigmas"),
        "Bayesian variant: prior_W (N x 4, row-major 2x2 whitening "
        "chol(Sigma^-1)) replaces the scalar prior with the anisotropic "
        "tangent-space one. With options.model_shared_bias, bias_A (N x 4) "
        "gives the per-image world-tilt bias maps and anchor_nodes lists "
        "trusted-GT images held fixed to pin the gauge.\n\n"
        "Returns (gravity N x 3, sigma N, beta 2, cov N x 3 [c11, c22, c12] "
        "tangent posterior via Schur marginalization; -1 rows when "
        "options.compute_covariance is off).");
}

void BindRa47(py::module& m) {
  using namespace gravity_averaging::rda;
  py::module r = m.def_submodule(
      "rda",
      "Reimplementation of RDA (Solonets, Sinitsyn, Cremers, WACV 2026): "
      "global focal and radial distortion averaging from radial fundamental "
      "matrices, generalized to n division coefficients.");

  py::enum_<PriorTarget>(r, "PriorTarget")
      .value("MEDIAN", PriorTarget::kMedian)
      .value("PER_PAIR", PriorTarget::kPerPair);

  py::class_<Pair>(r, "Pair")
      .def(py::init<>())
      .def_readwrite("cam_i", &Pair::cam_i)
      .def_readwrite("cam_j", &Pair::cam_j)
      .def_readwrite("Fr", &Pair::Fr)
      .def_readwrite("xi_i", &Pair::xi_i)
      .def_readwrite("xi_j", &Pair::xi_j);

  py::class_<AveragingOptions>(r, "AveragingOptions")
      .def(py::init<>())
      .def_readwrite("lambda_", &AveragingOptions::lambda)
      .def_readwrite("prior", &AveragingOptions::prior)
      .def_readwrite("focal_lower", &AveragingOptions::focal_lower)
      .def_readwrite("focal_upper", &AveragingOptions::focal_upper)
      .def_readwrite("xi_bound", &AveragingOptions::xi_bound)
      .def_readwrite("max_iterations", &AveragingOptions::max_iterations)
      .def_readwrite("verbose", &AveragingOptions::verbose);

  py::class_<AveragingResult>(r, "AveragingResult")
      .def_readonly("focals", &AveragingResult::focals)
      .def_readonly("coeffs", &AveragingResult::coeffs)
      .def_readonly("final_cost", &AveragingResult::final_cost)
      .def_readonly("converged", &AveragingResult::converged)
      .def_readonly("num_at_bound", &AveragingResult::num_at_bound,
                    "Cameras whose focal or coefficients ended ON a box "
                    "constraint. Ceres still calls that converged, so check "
                    "this before believing the result.")
      .def_readonly("cameras_at_bound", &AveragingResult::cameras_at_bound);

  py::class_<EstimatorOptions>(r, "EstimatorOptions")
      .def(py::init<>())
      .def_readwrite("max_epipolar_error_px",
                     &EstimatorOptions::max_epipolar_error_px)
      .def_readwrite("max_iterations", &EstimatorOptions::max_iterations)
      .def_readwrite("min_iterations", &EstimatorOptions::min_iterations)
      .def_readwrite("success_prob", &EstimatorOptions::success_prob)
      .def_readwrite("seed", &EstimatorOptions::seed);

  py::class_<PairEstimate>(r, "PairEstimate")
      .def_readonly("Fr", &PairEstimate::Fr)
      .def_readonly("F", &PairEstimate::F)
      .def_readonly("xi", &PairEstimate::xi)
      .def_readonly("coeffs", &PairEstimate::coeffs)
      .def_readonly("num_inliers", &PairEstimate::num_inliers)
      .def_readonly("inlier_ratio", &PairEstimate::inlier_ratio)
      .def_readonly("success", &PairEstimate::success)
      .def_readonly("inlier_mask", &PairEstimate::inlier_mask);

  r.def("estimate_radial_fundamental", &EstimateRadialFundamental,
        py::arg("x1"), py::arg("x2"), py::arg("scale"), py::arg("num_coeffs") = 1,
        py::arg("options") = EstimatorOptions(),
        "Per-pair radial fundamental matrix (Fitzgibbon 9-point + LO-RANSAC + "
        "non-linear refinement, via PoseLib). x1/x2 are (N x 2) CENTRED "
        "pixels; `scale` is the normalization (typically max(w, h)). The "
        "returned F and Fr are in normalized units and xi = k_px * scale^2.");

  r.def("calibrate", &Calibrate, py::arg("pairs"), py::arg("num_cameras"),
        py::arg("num_coeffs"), py::arg("options") = AveragingOptions(),
        py::arg("focal_init") = Vec(), py::arg("coeff_init") = Mat(),
        "Eq. (14): global focal and distortion averaging over radial "
        "fundamental matrices. Focals are in normalized units (image scale = "
        "1). See PriorTarget for why MEDIAN is the default.");

  r.def("sampson_lifted", &SampsonLifted, py::arg("Fr"), py::arg("x1"),
        py::arg("x2"), py::arg("n"),
        "Sampson error of q_l^T Fr q_r = 0 in centred, scale-normalized "
        "image units.");

  r.def("lift", &Lift, py::arg("x"), py::arg("n"),
        "[N,2] centred, scale-normalized points -> [N, n+3] lifted points "
        "[r^(2n), ..., r^2, x, y, 1].");
  r.def("delta", &Delta, py::arg("xis"),
        "Division coefficients -> Delta, (n+3) x 3. xis[0] is the coefficient "
        "of r^2.");
  r.def("radial_f", &RadialF, py::arg("F"), py::arg("xi_l"), py::arg("xi_r"),
        "Fr = Delta(xi_l) F Delta(xi_r)^T.");
  r.def("f_from_radial_f", &FFromRadialF, py::arg("Fr"), py::arg("n"),
        "The 3x3 fundamental block of Fr.");
  r.def("coeffs_from_radial_f", &CoeffsFromRadialF, py::arg("Fr"), py::arg("n"),
        py::arg("left"), "Read the n division coefficients back out of Fr.");
  r.def("e_of_pair", &EOfPair, py::arg("Fr"), py::arg("f_i"), py::arg("xi_i"),
        py::arg("f_j"), py::arg("xi_j"), "Eq. (15).");
  r.def("distance_to_essential", &DistanceToEssential, py::arg("A"),
        "Eq. (10): D_E(A) = ((s1 - s2)^2 + 2 s3^2) / ||A||_F^2.");
}

}  // namespace

PYBIND11_MODULE(pygravity_averaging, m) {
  m.doc() =
      "Joint global camera calibration and gravity refinement from learned "
      "priors, plus a reimplementation of RDA with a variable number of "
      "division coefficients.";
  BindOptions(m);
  BindGravity(m);
  BindRa47(m);
}
