// gravity_averaging_refine -- run the joint gravity + calibration pipeline on a
// COLMAP database, in place.
//
// Reads a database produced by COLMAP's own feature extraction and matching,
// refines the per-camera calibration and the per-image gravity, and writes the
// result back into the SAME database so that any downstream COLMAP/GLOMAP
// command consumes it:
//   * cameras            <- refined focal length and principal point
//   * pose_priors        <- refined gravity (PosePrior::gravity, sensor frame)
//   * two_view_geometries<- refined gravity-aligned relative poses (optional)
//
// The polynomial division coefficients have no COLMAP camera model to live in,
// so they are reported and written to a JSON sidecar rather than silently
// dropped into an unrelated model's parameters.
//
// TIMING. --timing_path writes the front-end cost under the accounting used in
// the paper: everything before the global bundle adjustment is front end. This
// binary IS front end in its entirety, so its wall clock is reported whole,
// split by stage.
#include "gravity_averaging/cost_functions/gravity_aligned_sampson.h"
#include "gravity_averaging/sampson.h"

#include "colmap/scene/database.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/sensor/models.h"
#include "colmap/scene/two_view_geometry.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace gravity_averaging;

struct Args {
  std::string database_path;
  std::string gravity_path;
  std::string output_json;
  std::string timing_path;
  int pipeline = 1;
  int num_division_coeffs = 2;  // calib = [focal, cx, cy, poly_1, poly_2]
  int min_num_matches = 30;
  int max_corrs_per_pair = 300;
  bool shared_calib = true;
  bool write_two_view_geometries = false;
  bool optimize_center = true;
  bool optimize_focal = true;
  double prior_sigma_deg = 2.0;
  // Reproducing the research driver needs its input construction, not just its
  // solver options: it consumes RAW matches, seeds the calibration from
  // GeoCalib (principal point and first distortion coefficient included), and
  // drops near-stationary correspondences.
  std::string calib_init_path;
  bool raw_matches = false;
  // Re-run geometric verification after the camera is replaced.
  bool reverify = false;
  // Transfer the DISTORTION, not just the focal, by fitting the database's own
  // camera model to our division model.
  bool fit_camera_model = true;
  // The model to fit. Keeping whatever the database has is usually wrong: the
  // matching seed is typically SIMPLE_RADIAL, which cannot represent a fisheye
  // at all -- fitting our division model to it on a 1752x1168 fisheye leaves a
  // 44 px RMS. The research pipeline exports OPENCV_FISHEYE for those scenes.
  std::string export_camera_model;
  // Refining in place destroys the input. An evaluation run wants the original
  // intact so other arms can start from it.
  std::string output_database_path;
  // Mark the pairs our own gates rejected as DEGENERATE, so a downstream mapper
  // skips them instead of using COLMAP's geometry for pairs we judged wrong.
  bool invalidate_rejected_pairs = false;
  int reverify_min_inliers = 15;
  double stationary_px = 0.0;
  double inlier_thresh_first = -1.0;
  double inlier_thresh_final = -1.0;
  int ransac_max_iters = -1;
  int ransac_min_iters = -1;
  int general_ransac_iters = -1;
  double focal_prior_rel_sigma = -1.0;
  double dist_prior_sigma = -1.0;
  int max_solver_iters = -1;
  int linear_solver = -1;
  int analytic = -1;
  // The pair gates. Exposed because they decide how much of the view graph
  // survives, and a change to them moves results without touching the solver.
  double min_inlier_ratio = -1.0;
  double pair_gate_factor = -1.0;
  // Aggregate the calibration seed to the per-camera MEDIAN before solving.
  // Pipeline 2 requires it: the research driver does this whenever pipeline is
  // 2, and skipping it leaves images of one physical camera with DIFFERENT
  // distortion models, so the rays fed to the pairwise RANSAC are mutually
  // inconsistent before any geometry is fitted. -1 = follow the pipeline.
  int median_calib_init = -1;
  // Dump exactly what is handed to the solver, for diffing against another
  // front end. Guessing at a discrepancy is slower than comparing the inputs.
  std::string dump_inputs;
  // Pass-through solver options; -1 / empty means "keep the library default".
  int use_hartley_init = -1;
  int global_rounds = -1;
  int random_seed = -1;
  int num_threads = -1;
  double ransac_thresh = -1.0;
  double cauchy_scale = -1.0;
  bool compute_covariance = false;
};

void PrintUsage() {
  std::printf(
      "Usage: gravity_averaging_refine --database_path PATH [options]\n"
      "\n"
      "  --database_path PATH        COLMAP database to read.\n"
      "  --output_database_path PATH  Copy the database here and refine the\n"
      "                              COPY, leaving the input untouched. Without\n"
      "                              it the input is modified in place.\n"
      "  --invalidate_rejected_pairs  Mark pairs our gates rejected as\n"
      "                              DEGENERATE. Without it they keep COLMAP's\n"
      "                              geometry and a downstream mapper will use\n"
      "                              pairs we judged wrong.\n"
      "  --gravity_path PATH         Per-image gravity priors, one line per\n"
      "                              image: NAME gx gy gz [sigma_rad].\n"
      "                              Omit to use the database's own\n"
      "                              pose_priors gravity.\n"
      "  --pipeline {1,2}            1 = metric, 2 = projective + Hartley.\n"
      "  --num_division_coeffs N     Division coefficients (default 2).\n"
      "  --shared_calib {0,1}        One calibration for all images (1) or\n"
      "                              one per physical camera (0).\n"
      "  --min_num_matches N         Skip pairs with fewer inlier matches.\n"
      "  --max_corrs_per_pair N      Deterministic stride cap (0 = no cap).\n"
      "  --optimize_focal {0,1}      Default 1.\n"
      "  --optimize_center {0,1}     Default 1.\n"
      "  --prior_sigma_deg D         Fallback prior sigma when the gravity\n"
      "                              file carries none (default 2).\n"
      "  --use_hartley_init {0,1}    Pairwise Hartley focal init. Leave unset\n"
      "                              to keep the library default.\n"
      "  --global_rounds N           Annealed global rounds.\n"
      "  --ransac_thresh PX          Stage-1 RANSAC threshold.\n"
      "  --cauchy_scale PX           Robust loss scale.\n"
      "  --random_seed N             RANSAC seed.\n"
      "  --num_threads N             Threads for Ceres and the per-pair\n"
      "                              stages. Pass 1 for a bit-reproducible\n"
      "                              run: with more, Ceres reduces residuals\n"
      "                              in completion order and a run differs\n"
      "                              from itself in the last bits.\n"
      "  --compute_covariance        Laplace posterior gravity sigma.\n"
      "  --write_two_view_geometries Write refined relative poses back.\n"
      "  --calib_init PATH           Per-image calibration seed, one line per\n"
      "                              image: NAME focal_px cx cy [k1 ...].\n"
      "                              Without it the seed is the database's own\n"
      "                              camera with zero distortion.\n"
      "  --export_camera_model NAME  Replace the camera model before fitting\n"
      "                              (e.g. OPENCV_FISHEYE, OPENCV). The\n"
      "                              database's matching seed is usually\n"
      "                              SIMPLE_RADIAL, which cannot represent a\n"
      "                              fisheye; the fit's reported RMS says\n"
      "                              whether the target model can carry our\n"
      "                              calibration.\n"
      "  --no_fit_camera_model       Write only focal and principal point.\n"
      "                              By default the database's camera model is\n"
      "                              least-squares fitted to our division\n"
      "                              model over a pixel grid, so the\n"
      "                              DISTORTION is transferred too -- COLMAP\n"
      "                              has no division model, and without the\n"
      "                              fit a downstream mapper gets our focal\n"
      "                              and none of our distortion.\n"
      "  --reverify                  After writing the refined camera,\n"
      "                              re-run two-view geometric verification\n"
      "                              under it. The stored inlier sets were\n"
      "                              verified under whatever camera was in\n"
      "                              the database during MATCHING, so without\n"
      "                              this the mapper consumes inliers and an\n"
      "                              E/F that describe a camera no longer\n"
      "                              present. Features and matches are\n"
      "                              reused; nothing is re-detected.\n"
      "  --reverify_min_inliers N    Below this a pair is marked DEGENERATE\n"
      "                              (default 15).\n"
      "  --raw_matches               Consume raw matches instead of COLMAP's\n"
      "                              verified two-view inliers (what the\n"
      "                              research driver does: its own upright\n"
      "                              RANSAC does the verification, and\n"
      "                              COLMAP's strips the periphery that\n"
      "                              carries the distortion signal).\n"
      "  --stationary_px D           Drop correspondences that moved less\n"
      "                              than this.\n"
      "  --inlier_thresh_first PX    Global first reselection threshold.\n"
      "  --inlier_thresh_final PX    Global final reselection threshold.\n"
      "  --ransac_max_iters N        Stage-1 RANSAC iterations.\n"
      "  --ransac_min_iters N        Stage-1 RANSAC minimum iterations.\n"
      "  --general_ransac_iters N    General-E RANSAC iterations.\n"
      "  --focal_prior_rel_sigma D   Relative focal prior sigma.\n"
      "  --dist_prior_sigma D        Distortion prior sigma.\n"
      "  --max_solver_iters N        Ceres iterations in the global stage.\n"
      "  --linear_solver N           Global solves: 0 sparse normal Cholesky\n"
      "                              (default), 3 Schur over per-pair blocks.\n"
      "  --analytic 0|1              Analytic Sampson Jacobians (default 1).\n"
      "  --dump_inputs PATH          Write the solver inputs (node order,\n"
      "                              calib seed, centre/scale, gravity prior,\n"
      "                              sigmas, pair list and correspondence\n"
      "                              counts) as text, for diffing against\n"
      "                              another front end.\n"
      "  --median_calib_init {0,1}   Aggregate the calibration seed to the\n"
      "                              per-camera median before solving. On by\n"
      "                              default for --pipeline 2, which needs it;\n"
      "                              pass 0 to keep per-image seeds.\n"
      "  --min_inlier_ratio R        Drop pairs below this Stage-1 inlier\n"
      "                              ratio (0 disables the gate).\n"
      "  --pair_gate_factor F        Gravity-transport gate width; a large\n"
      "                              value disables the gate.\n"
      "  --output_json PATH          Full calibration incl. division coeffs.\n"
      "  --timing_path PATH          Front-end timing breakdown (JSON).\n");
}

bool ParseArgs(int argc, char** argv, Args* args) {
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        LOG(ERROR) << "Missing value for " << key;
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (key == "--database_path") args->database_path = value();
    else if (key == "--output_database_path")
      args->output_database_path = value();
    else if (key == "--invalidate_rejected_pairs")
      args->invalidate_rejected_pairs = true;
    else if (key == "--gravity_path") args->gravity_path = value();
    else if (key == "--output_json") args->output_json = value();
    else if (key == "--timing_path") args->timing_path = value();
    else if (key == "--pipeline") args->pipeline = std::stoi(value());
    else if (key == "--num_division_coeffs")
      args->num_division_coeffs = std::stoi(value());
    else if (key == "--min_num_matches") args->min_num_matches = std::stoi(value());
    else if (key == "--max_corrs_per_pair")
      args->max_corrs_per_pair = std::stoi(value());
    else if (key == "--shared_calib") args->shared_calib = std::stoi(value()) != 0;
    else if (key == "--optimize_focal")
      args->optimize_focal = std::stoi(value()) != 0;
    else if (key == "--optimize_center")
      args->optimize_center = std::stoi(value()) != 0;
    else if (key == "--prior_sigma_deg")
      args->prior_sigma_deg = std::stod(value());
    else if (key == "--use_hartley_init")
      args->use_hartley_init = std::stoi(value());
    else if (key == "--global_rounds") args->global_rounds = std::stoi(value());
    else if (key == "--random_seed") args->random_seed = std::stoi(value());
    else if (key == "--num_threads") args->num_threads = std::stoi(value());
    else if (key == "--calib_init") args->calib_init_path = value();
    else if (key == "--raw_matches") args->raw_matches = true;
    else if (key == "--export_camera_model")
      args->export_camera_model = value();
    else if (key == "--no_fit_camera_model") args->fit_camera_model = false;
    else if (key == "--reverify") args->reverify = true;
    else if (key == "--reverify_min_inliers")
      args->reverify_min_inliers = std::stoi(value());
    else if (key == "--stationary_px") args->stationary_px = std::stod(value());
    else if (key == "--inlier_thresh_first")
      args->inlier_thresh_first = std::stod(value());
    else if (key == "--inlier_thresh_final")
      args->inlier_thresh_final = std::stod(value());
    else if (key == "--ransac_max_iters")
      args->ransac_max_iters = std::stoi(value());
    else if (key == "--ransac_min_iters")
      args->ransac_min_iters = std::stoi(value());
    else if (key == "--general_ransac_iters")
      args->general_ransac_iters = std::stoi(value());
    else if (key == "--focal_prior_rel_sigma")
      args->focal_prior_rel_sigma = std::stod(value());
    else if (key == "--dist_prior_sigma")
      args->dist_prior_sigma = std::stod(value());
    else if (key == "--max_solver_iters")
      args->max_solver_iters = std::stoi(value());
    else if (key == "--linear_solver")
      args->linear_solver = std::stoi(value());
    else if (key == "--analytic")
      args->analytic = std::stoi(value());
    else if (key == "--dump_inputs") args->dump_inputs = value();
    else if (key == "--median_calib_init")
      args->median_calib_init = std::stoi(value());
    else if (key == "--min_inlier_ratio")
      args->min_inlier_ratio = std::stod(value());
    else if (key == "--pair_gate_factor")
      args->pair_gate_factor = std::stod(value());
    else if (key == "--ransac_thresh") args->ransac_thresh = std::stod(value());
    else if (key == "--cauchy_scale") args->cauchy_scale = std::stod(value());
    else if (key == "--compute_covariance") args->compute_covariance = true;
    else if (key == "--write_two_view_geometries")
      args->write_two_view_geometries = true;
    else if (key == "--help" || key == "-h") { PrintUsage(); std::exit(0); }
    else { LOG(ERROR) << "Unknown argument: " << key; return false; }
  }
  if (args->database_path.empty()) { PrintUsage(); return false; }
  return true;
}

// NAME gx gy gz [sigma_rad] per line; '#' starts a comment.
std::unordered_map<std::string, std::pair<Eigen::Vector3d, double>> ReadGravity(
    const std::string& path) {
  std::unordered_map<std::string, std::pair<Eigen::Vector3d, double>> out;
  std::ifstream file(path);
  THROW_CHECK_FILE_OPEN(file, path);
  std::string line;
  while (std::getline(file, line)) {
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream stream(line);
    std::string name;
    Eigen::Vector3d g;
    if (!(stream >> name >> g.x() >> g.y() >> g.z())) continue;
    double sigma = -1.0;
    stream >> sigma;
    out[name] = {g.normalized(), sigma};
  }
  return out;
}

// NAME focal_px cx cy [k1 k2 ...] per line; '#' starts a comment. The
// coefficients are in the pipeline's own units (the ray's z is
// focal/scale + sum_m c_m r^(2m) with r normalised by scale).
std::unordered_map<std::string, std::vector<double>> ReadCalibInit(
    const std::string& path) {
  std::unordered_map<std::string, std::vector<double>> out;
  std::ifstream file(path);
  THROW_CHECK_FILE_OPEN(file, path);
  std::string line;
  while (std::getline(file, line)) {
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream stream(line);
    std::string name;
    if (!(stream >> name)) continue;
    std::vector<double> values;
    double v;
    while (stream >> v) values.push_back(v);
    if (values.size() >= 3) out[name] = values;
  }
  return out;
}

// Fit a COLMAP camera to our polynomial-division calibration.
//
// WHY THIS IS NEEDED. COLMAP has no division camera model, so writing only the
// focal and principal point hands the mapper our focal and NONE of our
// distortion -- which is where the method's advantage lives. The research
// pipeline converts the model by least squares over a pixel grid; this does the
// same thing through COLMAP's own forward projection, so it works for whatever
// model the database already uses rather than for OPENCV alone.
//
// Our model: ray = ((px-cx)/s, (py-cy)/s, f/s + sum_m c_m r^(2m)). COLMAP's
// ImgFromCam takes the 3D ray directly, so the ray is passed whole rather than
// divided down to (x/z, y/z) -- which also keeps rays past 90 degrees usable,
// the case the research pipeline had to special-case for fisheye.
struct CameraFitCost {
  CameraFitCost(const colmap::Camera& camera, std::vector<Eigen::Vector3d> rays,
                std::vector<Eigen::Vector2d> pixels)
      : camera_(camera), rays_(std::move(rays)), pixels_(std::move(pixels)) {}

  bool operator()(double const* const* params, double* residual) const {
    colmap::Camera camera = camera_;
    for (size_t k = 0; k < camera.params.size(); ++k) {
      camera.params[k] = params[0][k];
    }
    for (size_t i = 0; i < rays_.size(); ++i) {
      const std::optional<Eigen::Vector2d> p = camera.ImgFromCam(rays_[i]);
      if (!p.has_value()) {
        residual[2 * i] = 1e3;
        residual[2 * i + 1] = 1e3;
        continue;
      }
      residual[2 * i] = p->x() - pixels_[i].x();
      residual[2 * i + 1] = p->y() - pixels_[i].y();
    }
    return true;
  }

  const colmap::Camera camera_;
  const std::vector<Eigen::Vector3d> rays_;
  const std::vector<Eigen::Vector2d> pixels_;
};

// Returns the RMS pixel residual of the fit, or -1 if it could not be made.
double FitCameraToDivisionModel(colmap::Camera* camera, double focal_norm,
                                double cx, double cy,
                                const std::vector<double>& coeffs,
                                double scale) {
  const double w = static_cast<double>(camera->width);
  const double h = static_cast<double>(camera->height);
  std::vector<Eigen::Vector3d> rays;
  std::vector<Eigen::Vector2d> pixels;
  const int kGrid = 20;
  for (int iy = 0; iy < kGrid; ++iy) {
    for (int ix = 0; ix < kGrid; ++ix) {
      const double px = w * (0.05 + 0.90 * ix / (kGrid - 1.0));
      const double py = h * (0.05 + 0.90 * iy / (kGrid - 1.0));
      const double X = (px - cx) / scale;
      const double Y = (py - cy) / scale;
      const double r2 = X * X + Y * Y;
      double z = focal_norm;
      double rk = 1.0;
      for (const double c : coeffs) {
        rk *= r2;
        z += c * rk;
      }
      if (z <= 1e-3) continue;  // past the model's pole: it says nothing here
      rays.emplace_back(X, Y, z);
      pixels.emplace_back(px, py);
    }
  }
  if (rays.size() < camera->params.size()) return -1.0;

  std::vector<double> params = camera->params;
  auto* cost = new ceres::DynamicNumericDiffCostFunction<CameraFitCost,
                                                         ceres::CENTRAL>(
      new CameraFitCost(*camera, rays, pixels), ceres::TAKE_OWNERSHIP);
  cost->AddParameterBlock(static_cast<int>(params.size()));
  cost->SetNumResiduals(static_cast<int>(2 * rays.size()));
  ceres::Problem problem;
  problem.AddResidualBlock(cost, nullptr, params.data());
  ceres::Solver::Options options;
  options.max_num_iterations = 200;
  options.linear_solver_type = ceres::DENSE_QR;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  camera->params = params;
  return std::sqrt(2.0 * summary.final_cost /
                   static_cast<double>(2 * rays.size()));
}

}  // namespace

int Run(int argc, char** argv) {
  // Progress belongs on the terminal, not in a log file nobody looks for.
  FLAGS_logtostderr = true;
  colmap::InitializeGlog(argv);
  Args args;
  if (!ParseArgs(argc, argv, &args)) return EXIT_FAILURE;

  colmap::Timer total_timer, stage_timer;
  total_timer.Start();
  stage_timer.Start();

  // Work on a copy when asked, so the input database survives for other arms.
  std::string database_path = args.database_path;
  if (!args.output_database_path.empty()) {
    THROW_CHECK(std::filesystem::exists(args.database_path))
        << "No such database: " << args.database_path;
    std::filesystem::copy_file(
        args.database_path, args.output_database_path,
        std::filesystem::copy_options::overwrite_existing);
    database_path = args.output_database_path;
    LOG(INFO) << "Refining a copy at " << database_path
              << " (input left untouched)";
  }
  const std::shared_ptr<colmap::Database> database_ptr =
      colmap::Database::Open(database_path);
  colmap::Database& database = *THROW_CHECK_NOTNULL(database_ptr);
  const std::vector<colmap::Camera> cameras = database.ReadAllCameras();
  const std::vector<colmap::Image> images = database.ReadAllImages();
  std::unordered_map<colmap::camera_t, colmap::Camera> camera_of_id;
  for (const colmap::Camera& camera : cameras) {
    camera_of_id.emplace(camera.camera_id, camera);
  }

  // Gravity priors: a file if given, otherwise the database's own pose priors.
  std::unordered_map<std::string, std::pair<Eigen::Vector3d, double>> gravity_of_name;
  if (!args.gravity_path.empty()) {
    gravity_of_name = ReadGravity(args.gravity_path);
    LOG(INFO) << "Read " << gravity_of_name.size() << " gravity priors from "
              << args.gravity_path;
  } else {
    // Fall back to the gravity already stored in the database's pose priors.
    // Priors are keyed by pose_prior_id, so match them to images through
    // PosePrior::corr_data_id.
    std::unordered_map<colmap::image_t, std::string> name_of_id;
    for (const colmap::Image& image : images) {
      name_of_id[image.ImageId()] = image.Name();
    }
    for (const colmap::PosePrior& prior : database.ReadAllPosePriors()) {
      if (!prior.HasGravity()) continue;
      const auto it = name_of_id.find(
          static_cast<colmap::image_t>(prior.corr_data_id.id));
      if (it == name_of_id.end()) continue;
      gravity_of_name[it->second] = {prior.gravity.normalized(), -1.0};
    }
    LOG(INFO) << "Read " << gravity_of_name.size()
              << " gravity priors from the database's pose priors";
  }

  // Node indexing over the images that carry a gravity prior.
  std::vector<colmap::image_t> node_image_ids;
  std::unordered_map<colmap::image_t, int> node_of_image;
  std::vector<Eigen::Vector3d> gravity_prior_vec;
  std::vector<double> prior_sigma_vec;
  const double default_sigma = args.prior_sigma_deg * M_PI / 180.0;
  for (const colmap::Image& image : images) {
    const auto it = gravity_of_name.find(image.Name());
    if (it == gravity_of_name.end()) continue;
    node_of_image[image.ImageId()] = static_cast<int>(node_image_ids.size());
    node_image_ids.push_back(image.ImageId());
    gravity_prior_vec.push_back(it->second.first);
    prior_sigma_vec.push_back(it->second.second > 0 ? it->second.second
                                                    : default_sigma);
  }
  THROW_CHECK_GT(node_image_ids.size(), 1u)
      << "No image has a gravity prior; pass --gravity_path.";
  const int num_nodes = static_cast<int>(node_image_ids.size());
  LOG(INFO) << "Using " << num_nodes << " of " << images.size()
            << " images (those with a gravity prior)";

  std::unordered_map<colmap::image_t, colmap::camera_t> camera_of_image;
  std::unordered_map<colmap::image_t, std::string> name_of_image;
  for (const colmap::Image& image : images) {
    camera_of_image[image.ImageId()] = image.CameraId();
    name_of_image[image.ImageId()] = image.Name();
  }

  // Keypoints, loaded once per used image.
  std::unordered_map<colmap::image_t, colmap::FeatureKeypoints> keypoints_of_image;
  for (const colmap::image_t image_id : node_image_ids) {
    keypoints_of_image[image_id] = database.ReadKeypoints(image_id);
  }
  const double read_seconds = stage_timer.ElapsedSeconds();
  stage_timer.Restart();

  // Pairs from the verified two-view geometries (COLMAP's own matching output).
  std::vector<int> node_i, node_j;
  std::vector<Eigen::MatrixX2d> pix1, pix2;
  std::vector<std::pair<colmap::image_t, colmap::image_t>> pair_image_ids;
  size_t num_skipped = 0;
  std::vector<std::pair<colmap::image_pair_t, colmap::FeatureMatches>> sources;
  if (args.raw_matches) {
    sources = database.ReadAllMatches();
  } else {
    for (const auto& [pair_id, two_view] : database.ReadTwoViewGeometries()) {
      sources.emplace_back(pair_id, two_view.inlier_matches);
    }
  }
  LOG(INFO) << "Pair source: "
            << (args.raw_matches ? "raw matches" : "verified two-view inliers")
            << " (" << sources.size() << " candidate pairs)";
  for (const auto& [pair_id, matches] : sources) {
    const auto [image_id1, image_id2] =
        colmap::PairIdToImagePair(pair_id);
    const auto it1 = node_of_image.find(image_id1);
    const auto it2 = node_of_image.find(image_id2);
    if (it1 == node_of_image.end() || it2 == node_of_image.end()) continue;
    if (static_cast<int>(matches.size()) < args.min_num_matches) {
      ++num_skipped;
      continue;
    }
    // Deterministic stride subsample: pose, gravity and calibration need a few
    // hundred well-spread correspondences, not every match.
    const int stride =
        args.max_corrs_per_pair > 0
            ? std::max<int>(1, static_cast<int>(matches.size()) /
                                   args.max_corrs_per_pair)
            : 1;
    const colmap::FeatureKeypoints& kp1 = keypoints_of_image.at(image_id1);
    const colmap::FeatureKeypoints& kp2 = keypoints_of_image.at(image_id2);
    std::vector<Eigen::Vector2d> p1, p2;
    for (size_t k = 0; k < matches.size(); k += stride) {
      const colmap::FeatureMatch& match = matches[k];
      if (match.point2D_idx1 >= kp1.size() || match.point2D_idx2 >= kp2.size()) {
        continue;
      }
      const Eigen::Vector2d a(kp1[match.point2D_idx1].x,
                              kp1[match.point2D_idx1].y);
      const Eigen::Vector2d b(kp2[match.point2D_idx2].x,
                              kp2[match.point2D_idx2].y);
      if (args.stationary_px > 0.0 && (a - b).norm() <= args.stationary_px) {
        continue;
      }
      p1.push_back(a);
      p2.push_back(b);
    }
    if (static_cast<int>(p1.size()) < args.min_num_matches) {
      ++num_skipped;
      continue;
    }
    Eigen::MatrixX2d X1(p1.size(), 2), X2(p2.size(), 2);
    for (size_t k = 0; k < p1.size(); ++k) {
      X1.row(k) = p1[k].transpose();
      X2.row(k) = p2[k].transpose();
    }
    node_i.push_back(it1->second);
    node_j.push_back(it2->second);
    pix1.push_back(std::move(X1));
    pix2.push_back(std::move(X2));
    pair_image_ids.emplace_back(image_id1, image_id2);
  }
  THROW_CHECK_GT(node_i.size(), 0u) << "No usable image pair.";
  LOG(INFO) << "Using " << node_i.size() << " pairs (" << num_skipped
            << " skipped for too few matches)";
  const double pair_seconds = stage_timer.ElapsedSeconds();
  stage_timer.Restart();

  // Calibration init: [focal / scale, cx, cy, poly_1..poly_n].
  std::unordered_map<std::string, std::vector<double>> calib_init;
  if (!args.calib_init_path.empty()) {
    calib_init = ReadCalibInit(args.calib_init_path);
    LOG(INFO) << "Read " << calib_init.size() << " calibration seeds from "
              << args.calib_init_path;
  }

  const int K = 3 + args.num_division_coeffs;
  Eigen::MatrixXd calib0(num_nodes, K);
  Eigen::MatrixX3d center_scale(num_nodes, 3);
  Eigen::MatrixX3d gravity_prior(num_nodes, 3);
  Eigen::VectorXd prior_sigmas(num_nodes);
  for (int n = 0; n < num_nodes; ++n) {
    const colmap::Camera& camera =
        camera_of_id.at(camera_of_image.at(node_image_ids[n]));
    const double scale = static_cast<double>(std::max(camera.width, camera.height));
    calib0.row(n).setZero();
    calib0(n, 0) = camera.MeanFocalLength() / scale;
    calib0(n, 1) = camera.PrincipalPointX();
    calib0(n, 2) = camera.PrincipalPointY();
    const auto seed = calib_init.find(name_of_image.at(node_image_ids[n]));
    if (seed != calib_init.end()) {
      const std::vector<double>& v = seed->second;
      calib0(n, 0) = v[0] / scale;
      calib0(n, 1) = v[1];
      calib0(n, 2) = v[2];
      for (size_t k = 3; k < v.size() && static_cast<int>(k) < K; ++k) {
        calib0(n, k) = v[k];
      }
    }
    // IMAGE CENTRE, not the camera's principal point. The research driver
    // uses width/2, height/2 here, and the two differ whenever the database
    // camera carries a principal point away from the centre -- 20 px and 15 px
    // on fiord, whose camera is (1612, 1617) against a centre of (1632, 1632).
    // On a database whose camera sits at the centre the two agree, which is
    // what hid this: scannetpp matched the driver to 0.46 px while fiord was
    // 200 px out. These two columns seed the principal point; column 2 is the
    // fixed scale.
    center_scale(n, 0) = 0.5 * static_cast<double>(camera.width);
    center_scale(n, 1) = 0.5 * static_cast<double>(camera.height);
    center_scale(n, 2) = scale;
    gravity_prior.row(n) = gravity_prior_vec[n].transpose();
    prior_sigmas(n) = prior_sigma_vec[n];
  }

  // Pipeline 2 aggregates the calibration seed to the per-camera median; see
  // Args::median_calib_init.
  const bool aggregate = args.median_calib_init >= 0
                             ? args.median_calib_init != 0
                             : args.pipeline == 2;
  if (aggregate) {
    std::unordered_map<colmap::camera_t, std::vector<int>> nodes_of_camera;
    for (int n = 0; n < num_nodes; ++n) {
      nodes_of_camera[camera_of_image.at(node_image_ids[n])].push_back(n);
    }
    // numpy's convention: for an even count the median is the MEAN of the two
    // middle values, not the upper one. With 200 images that difference showed
    // up as 1.1e-4 in the seeded focal and 9.2e-4 in the first distortion
    // coefficient against the research driver.
    const auto median_of = [](std::vector<double> v) {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      const size_t mid = v.size() / 2;
      return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
    };
    for (const auto& [camera_id, nodes] : nodes_of_camera) {
      for (int k = 0; k < K; ++k) {
        std::vector<double> column;
        for (const int n : nodes) column.push_back(calib0(n, k));
        const double m = median_of(column);
        for (const int n : nodes) calib0(n, k) = m;
      }
    }
    LOG(INFO) << "Calibration seed aggregated to the per-camera median over "
              << nodes_of_camera.size() << " camera(s): focal "
              << calib0(0, 0) * center_scale(0, 2) << " px, pp ("
              << calib0(0, 1) << "," << calib0(0, 2) << ")";
  }

  GravitySampsonOptions options;
  options.pipeline = args.pipeline;
  options.shared_calib = args.shared_calib;
  options.optimize_focal = args.optimize_focal;
  options.optimize_center = args.optimize_center;
  options.compute_covariance = args.compute_covariance;
  if (args.use_hartley_init >= 0) {
    options.use_hartley_init = args.use_hartley_init != 0;
  }
  if (args.global_rounds > 0) options.global_rounds = args.global_rounds;
  if (args.random_seed >= 0) options.random_seed = args.random_seed;
  if (args.num_threads > 0) options.num_threads = args.num_threads;
  if (args.ransac_thresh > 0) options.ransac_thresh = args.ransac_thresh;
  if (args.cauchy_scale > 0) options.cauchy_scale = args.cauchy_scale;
  if (args.inlier_thresh_first > 0)
    options.inlier_thresh_first = args.inlier_thresh_first;
  if (args.inlier_thresh_final > 0)
    options.inlier_thresh_final = args.inlier_thresh_final;
  if (args.ransac_max_iters > 0) options.ransac_max_iters = args.ransac_max_iters;
  if (args.ransac_min_iters > 0) options.ransac_min_iters = args.ransac_min_iters;
  if (args.general_ransac_iters > 0)
    options.general_ransac_iters = args.general_ransac_iters;
  if (args.focal_prior_rel_sigma > 0)
    options.focal_prior_rel_sigma = args.focal_prior_rel_sigma;
  if (args.dist_prior_sigma > 0) options.dist_prior_sigma = args.dist_prior_sigma;
  if (args.max_solver_iters > 0) options.max_solver_iters = args.max_solver_iters;
  if (args.linear_solver >= 0) options.linear_solver = args.linear_solver;
  if (args.analytic >= 0) options.use_analytic_sampson = args.analytic != 0;
  if (args.min_inlier_ratio >= 0.0)
    options.min_inlier_ratio = args.min_inlier_ratio;
  if (args.pair_gate_factor > 0.0)
    options.pair_gate_factor = args.pair_gate_factor;
  // The driver derives the prior WEIGHT from the same sigma it reports, so the
  // two must move together or the prior silently keeps its 1 deg default.
  options.prior_weight =
      1.0 / (args.prior_sigma_deg * M_PI / 180.0 * args.prior_sigma_deg * M_PI /
             180.0);
  // One calibration block per physical camera, which is what the database's
  // camera_id already expresses -- neither "one model for everything" nor "one
  // model per image".
  if (!args.shared_calib) {
    std::unordered_map<colmap::camera_t, int> group_of_camera;
    options.camera_group.resize(num_nodes);
    for (int n = 0; n < num_nodes; ++n) {
      const colmap::camera_t camera_id = camera_of_image.at(node_image_ids[n]);
      const auto [it, inserted] = group_of_camera.emplace(
          camera_id, static_cast<int>(group_of_camera.size()));
      options.camera_group[n] = it->second;
    }
    LOG(INFO) << "Calibration blocks: " << group_of_camera.size()
              << " (one per physical camera)";
  }

  if (!args.dump_inputs.empty()) {
    std::ofstream file(args.dump_inputs);
    THROW_CHECK_FILE_OPEN(file, args.dump_inputs);
    file << std::setprecision(17);
    file << "# nodes " << num_nodes << " pairs " << node_i.size() << "\n";
    // The OPTIONS are inputs too. Dumping only the arrays once led to
    // "the inputs are identical" while seven solver options differed -- the
    // distortion prior by 20x and the general-E RANSAC budget by 27x.
    file << "opt pipeline " << options.pipeline << "\n"
         << "opt shared_calib " << options.shared_calib << "\n"
         << "opt ransac_thresh " << options.ransac_thresh << "\n"
         << "opt inlier_thresh_first " << options.inlier_thresh_first << "\n"
         << "opt inlier_thresh_final " << options.inlier_thresh_final << "\n"
         << "opt ransac_max_iters " << options.ransac_max_iters << "\n"
         << "opt ransac_min_iters " << options.ransac_min_iters << "\n"
         << "opt general_ransac_iters " << options.general_ransac_iters << "\n"
         << "opt cauchy_scale " << options.cauchy_scale << "\n"
         << "opt min_inliers " << options.min_inliers << "\n"
         << "opt min_inlier_ratio " << options.min_inlier_ratio << "\n"
         << "opt pair_gate_factor " << options.pair_gate_factor << "\n"
         << "opt prior_weight " << options.prior_weight << "\n"
         << "opt focal_prior_rel_sigma " << options.focal_prior_rel_sigma << "\n"
         << "opt dist_prior_sigma " << options.dist_prior_sigma << "\n"
         << "opt max_solver_iters " << options.max_solver_iters << "\n"
         << "opt use_hartley_init " << options.use_hartley_init << "\n"
         << "opt use_analytic_sampson " << options.use_analytic_sampson << "\n"
         << "opt linear_solver " << options.linear_solver << "\n"
         << "opt global_rounds " << options.global_rounds << "\n"
         << "opt num_threads " << options.num_threads << "\n";
    for (int n = 0; n < num_nodes; ++n) {
      file << "node " << n << " " << name_of_image.at(node_image_ids[n]);
      for (int k = 0; k < K; ++k) file << " " << calib0(n, k);
      file << " | " << center_scale(n, 0) << " " << center_scale(n, 1) << " "
           << center_scale(n, 2) << " | " << gravity_prior(n, 0) << " "
           << gravity_prior(n, 1) << " " << gravity_prior(n, 2) << " | "
           << prior_sigmas(n) << "\n";
    }
    for (size_t p = 0; p < node_i.size(); ++p) {
      file << "pair " << node_i[p] << " " << node_j[p] << " " << pix1[p].rows()
           << "\n";
    }
    LOG(INFO) << "Wrote solver inputs to " << args.dump_inputs;
  }

  const auto [gravity, calib, inlier_frac, pair_nodes, pair_yaw, pair_t] =
      RunGravityCalibSampsonPipeline(node_i, node_j, pix1, pix2, calib0,
                                     center_scale, gravity_prior, options,
                                     prior_sigmas);
  const double solve_seconds = stage_timer.ElapsedSeconds();
  stage_timer.Restart();

  LOG(INFO) << "Final Sampson inlier fraction: " << inlier_frac;

  // --- write back ----------------------------------------------------------
  // One transaction: a failure part-way through must not leave a database with
  // refined cameras but stale gravity, or vice versa.
  colmap::DatabaseTransaction transaction(&database);

  // Cameras: focal and principal point, once per physical camera (the first
  // node that uses it; with shared_calib every node carries the same values).
  std::unordered_map<colmap::camera_t, int> first_node_of_camera;
  for (int n = 0; n < num_nodes; ++n) {
    first_node_of_camera.emplace(camera_of_image.at(node_image_ids[n]), n);
  }
  for (const auto& [camera_id, n] : first_node_of_camera) {
    colmap::Camera camera = camera_of_id.at(camera_id);
    const double scale = center_scale(n, 2);
    camera.SetFocalLength(calib(n, 0) * scale);
    camera.SetPrincipalPointX(calib(n, 1));
    camera.SetPrincipalPointY(calib(n, 2));
    camera.has_prior_focal_length = true;
    if (!args.export_camera_model.empty()) {
      const colmap::CameraModelId model_id =
          colmap::CameraModelNameToId(args.export_camera_model);
      THROW_CHECK(model_id != colmap::CameraModelId::kInvalid)
          << "Unknown camera model: " << args.export_camera_model;
      colmap::Camera fresh = colmap::Camera::CreateFromModelId(
          camera.camera_id, model_id, calib(n, 0) * scale, camera.width,
          camera.height);
      fresh.SetPrincipalPointX(calib(n, 1));
      fresh.SetPrincipalPointY(calib(n, 2));
      fresh.has_prior_focal_length = true;
      camera = fresh;
    }
    if (args.fit_camera_model && K > 3) {
      std::vector<double> coeffs;
      for (int k = 3; k < K; ++k) coeffs.push_back(calib(n, k));
      const double rms = FitCameraToDivisionModel(
          &camera, calib(n, 0), calib(n, 1), calib(n, 2), coeffs, scale);
      LOG(INFO) << "Camera " << camera_id << ": fitted "
                << camera.ModelName() << " to our division model, rms "
                << rms << " px";
    }
    database.UpdateCamera(camera);
  }
  LOG(INFO) << "Updated " << first_node_of_camera.size() << " cameras";

  // Pose priors: refined gravity in the sensor frame. Keep any position a
  // prior already carries -- only the gravity is ours to overwrite.
  // --- re-verify under the camera we just wrote ----------------------------
  if (args.reverify) {
    const std::vector<colmap::Camera> updated = database.ReadAllCameras();
    std::unordered_map<colmap::camera_t, colmap::Camera> cam_now;
    for (const colmap::Camera& c : updated) cam_now.emplace(c.camera_id, c);
    colmap::TwoViewGeometryOptions tvg_options;
    tvg_options.min_num_inliers = args.reverify_min_inliers;
    int num_reverified = 0, num_degenerate = 0;
    for (const auto& [pair_id, geometry] : database.ReadTwoViewGeometries()) {
      const auto [id1, id2] = colmap::PairIdToImagePair(pair_id);
      if (!keypoints_of_image.count(id1) || !keypoints_of_image.count(id2)) {
        continue;  // an image without a gravity prior: left alone
      }
      const colmap::FeatureMatches& matches = geometry.inlier_matches;
      if (matches.empty()) continue;
      const colmap::FeatureKeypoints& kp1 = keypoints_of_image.at(id1);
      const colmap::FeatureKeypoints& kp2 = keypoints_of_image.at(id2);
      std::vector<Eigen::Vector2d> p1(kp1.size()), p2(kp2.size());
      for (size_t i = 0; i < kp1.size(); ++i) p1[i] = Eigen::Vector2d(kp1[i].x, kp1[i].y);
      for (size_t i = 0; i < kp2.size(); ++i) p2[i] = Eigen::Vector2d(kp2[i].x, kp2[i].y);
      colmap::TwoViewGeometry fresh = colmap::EstimateTwoViewGeometry(
          cam_now.at(camera_of_image.at(id1)), p1,
          cam_now.at(camera_of_image.at(id2)), p2, matches, tvg_options);
      database.UpdateTwoViewGeometry(id1, id2, fresh);
      ++num_reverified;
      if (fresh.config == colmap::TwoViewGeometry::DEGENERATE) ++num_degenerate;
    }
    LOG(INFO) << "Re-verified " << num_reverified << " two-view geometries under"
              << " the refined camera (" << num_degenerate
              << " now degenerate)";
  }

  std::unordered_map<colmap::image_t, colmap::PosePrior> prior_of_image;
  for (const colmap::PosePrior& prior : database.ReadAllPosePriors()) {
    prior_of_image[static_cast<colmap::image_t>(prior.corr_data_id.id)] = prior;
  }
  int num_written = 0, num_updated = 0;
  for (int n = 0; n < num_nodes; ++n) {
    const colmap::image_t image_id = node_image_ids[n];
    const Eigen::Vector3d g = gravity.row(n).transpose().normalized();
    const auto it = prior_of_image.find(image_id);
    if (it != prior_of_image.end()) {
      colmap::PosePrior prior = it->second;
      prior.gravity = g;
      database.UpdatePosePrior(prior);
      ++num_updated;
    } else {
      colmap::PosePrior prior;
      prior.corr_data_id = colmap::data_t(
          colmap::sensor_t(colmap::SensorType::CAMERA,
                           camera_of_image.at(image_id)),
          image_id);
      prior.gravity = g;
      database.WritePosePrior(prior);
      ++num_written;
    }
  }
  LOG(INFO) << "Gravity pose priors: " << num_updated << " updated, "
            << num_written << " written";

  // Two-view geometries: the refined gravity-aligned relative poses.
  int num_two_view = 0;
  if (args.write_two_view_geometries) {
    std::map<std::pair<int, int>, size_t> row_of_pair;
    for (Eigen::Index p = 0; p < pair_nodes.rows(); ++p) {
      row_of_pair[{pair_nodes(p, 0), pair_nodes(p, 1)}] = p;
    }
    int num_invalidated = 0;
    for (size_t p = 0; p < node_i.size(); ++p) {
      const auto it = row_of_pair.find({node_i[p], node_j[p]});
      if (it == row_of_pair.end()) {
        // The pipeline's gates rejected this pair (inlier ratio, or gravity
        // transport under the general-E rotation).
        if (args.invalidate_rejected_pairs) {
          const auto [id1, id2] = pair_image_ids[p];
          colmap::TwoViewGeometry two_view =
              database.ReadTwoViewGeometry(id1, id2);
          two_view.config = colmap::TwoViewGeometry::DEGENERATE;
          database.UpdateTwoViewGeometry(id1, id2, two_view);
          ++num_invalidated;
        }
        continue;
      }
      const Eigen::Index row = it->second;
      // R_ij = Uj^T Ry(yaw) Ui, t_ij = Uj^T t  (gravity-aligned frame).
      const Eigen::Matrix3d Ui = AlignVectorToY(
          gravity.row(node_i[p]).transpose().normalized());
      const Eigen::Matrix3d Uj = AlignVectorToY(
          gravity.row(node_j[p]).transpose().normalized());
      const double yaw = pair_yaw(row);
      Eigen::Matrix3d Ry;
      Ry << std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0,
          std::cos(yaw);
      const Eigen::Matrix3d R = Uj.transpose() * Ry * Ui;
      const Eigen::Vector3d t = Uj.transpose() * pair_t.row(row).transpose();
      const auto [image_id1, image_id2] = pair_image_ids[p];
      colmap::TwoViewGeometry two_view =
          database.ReadTwoViewGeometry(image_id1, image_id2);
      two_view.config = colmap::TwoViewGeometry::CALIBRATED;
      two_view.cam2_from_cam1 =
          colmap::Rigid3d(Eigen::Quaterniond(R), t.normalized());
      database.UpdateTwoViewGeometry(image_id1, image_id2, two_view);
      ++num_two_view;
    }
    LOG(INFO) << "Wrote " << num_two_view << " refined two-view geometries"
              << (args.invalidate_rejected_pairs
                      ? ", invalidated " + std::to_string(num_invalidated) +
                            " rejected pairs"
                      : ", left " +
                            std::to_string(node_i.size() - num_two_view) +
                            " rejected pairs as COLMAP had them");
  }
  const double write_seconds = stage_timer.ElapsedSeconds();
  const double total_seconds = total_timer.ElapsedSeconds();

  // Full calibration, division coefficients included (no COLMAP model holds
  // them, so they go to a sidecar rather than into an unrelated model).
  if (!args.output_json.empty()) {
    std::ofstream file(args.output_json);
    THROW_CHECK_FILE_OPEN(file, args.output_json);
    file << std::setprecision(17) << "{\n  \"inlier_fraction\": " << inlier_frac
         << ",\n  \"num_division_coeffs\": " << args.num_division_coeffs
         << ",\n  \"images\": [\n";
    for (int n = 0; n < num_nodes; ++n) {
      file << "    {\"name\": \"" << name_of_image.at(node_image_ids[n])
           << "\", \"scale\": " << center_scale(n, 2)
           << ", \"focal_px\": " << calib(n, 0) * center_scale(n, 2)
           << ", \"cx\": " << calib(n, 1) << ", \"cy\": " << calib(n, 2)
           << ", \"division_coeffs\": [";
      for (int k = 3; k < K; ++k) {
        file << calib(n, k) << (k + 1 < K ? ", " : "");
      }
      file << "], \"gravity\": [" << gravity(n, 0) << ", " << gravity(n, 1)
           << ", " << gravity(n, 2) << "]}" << (n + 1 < num_nodes ? "," : "")
           << "\n";
    }
    file << "  ]\n}\n";
    LOG(INFO) << "Wrote " << args.output_json;
  }

  // Front-end timing. This binary is entirely front end under the paper's
  // accounting (everything before the global bundle adjustment), so the total
  // is reported whole.
  if (!args.timing_path.empty()) {
    std::ofstream file(args.timing_path);
    THROW_CHECK_FILE_OPEN(file, args.timing_path);
    file << std::setprecision(6) << "{\n"
         << "  \"stage\": \"frontend\",\n"
         << "  \"num_images\": " << num_nodes << ",\n"
         << "  \"num_pairs\": " << node_i.size() << ",\n"
         << "  \"read_database_seconds\": " << read_seconds << ",\n"
         << "  \"build_pairs_seconds\": " << pair_seconds << ",\n"
         << "  \"solve_seconds\": " << solve_seconds << ",\n"
         << "  \"write_database_seconds\": " << write_seconds << ",\n"
         << "  \"total_seconds\": " << total_seconds << "\n}\n";
    LOG(INFO) << "Wrote " << args.timing_path;
  }

  LOG(INFO) << "Done in " << total_seconds << " s (read " << read_seconds
            << ", pairs " << pair_seconds << ", solve " << solve_seconds
            << ", write " << write_seconds << ")";
  return EXIT_SUCCESS;
}

// COLMAP's THROW_CHECK macros raise, and an uncaught exception in main aborts
// with a stack trace -- which is the wrong thing to show someone who simply
// pointed the tool at a database with no gravity priors.
int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    LOG(ERROR) << error.what();
    return EXIT_FAILURE;
  }
}
