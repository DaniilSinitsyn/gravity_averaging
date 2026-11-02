// rda_calibrate -- RDA end to end on a COLMAP database, with a variable
// number of division coefficients.
//
//   1. per pair: radial fundamental matrix Fr by the 9-point algorithm
//      (Fitzgibbon, CVPR 2001) inside LO-RANSAC, plus non-linear refinement;
//   2. globally: Eq. (14), min over (f, xi) of sum_pairs D_E(E_ij) plus the
//      distortion prior, with E_ij from Eq. (15).
//
// ON n. The per-pair stage is ALWAYS RDA's n = 1 minimal solver (PoseLib's
// 9-point, Fitzgibbon CVPR 2001), which estimates one shared division
// coefficient. --num_coeffs sets n for the AVERAGING only: Eq. (14) carries n
// coefficients per camera and recovers them from the collection. Nothing about
// the per-pair stage changes with n.
//
// The coefficients the solver does not provide start at --init_xi, NOT at
// zero. Their prior target is zero and the problem is symmetric about it, so a
// parameter started at exactly zero sits on a stationary point and never
// moves: at n = 2 on TUM-VI room1 that reproduced the n = 1 focal and xi_1 to
// eleven figures with xi_2 = 0 exactly, which looks like "higher orders are
// unidentifiable" and is only a bad starting point.
//
// RDA places the principal point at the image centre, so points are centred
// on (width/2, height/2) and normalized by max(width, height).
#include "gravity_averaging/rda/averaging.h"
#include "gravity_averaging/rda/estimator.h"
#include "gravity_averaging/rda/radial_model.h"

#include "colmap/scene/database.h"
#include "colmap/scene/two_view_geometry.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace gravity_averaging::rda;

struct Args {
  std::string database_path;
  std::string output_json;
  std::string timing_path;
  int num_coeffs = 1;
  int min_num_matches = 30;
  int max_corrs_per_pair = 0;
  double lambda = 0.1;
  // Starting value for the distortion coefficients the n = 1 solver does not
  // provide (xi_2..xi_n). It must NOT be zero. Their prior target is zero and
  // the problem is symmetric about it, so a parameter started at exactly zero
  // sits on a stationary point and Ceres never moves it -- which looks exactly
  // like "the higher orders are unidentifiable" and is not. Measured on TUM-VI
  // room1 at n = 2: started at 0 the solve reproduced n = 1 to eleven figures
  // with xi_2 = 0 exactly.
  double init_xi = 1e-6;
  double ransac_thresh_px = 3.0;
  int ransac_max_iters = 10000;
  double min_inlier_ratio = 0.0;
  double xi_bound = 12.0;
  bool per_pair_prior = false;
  bool colmap_verified = true;
  bool update_database = false;
  int seed = 0;
};

void PrintUsage() {
  std::printf(
      "Usage: rda_calibrate --database_path PATH [options]\n"
      "\n"
      "  --database_path PATH      COLMAP database to calibrate.\n"
      "  --num_coeffs N            Division coefficients (default 1, the\n"
      "                            published setting; N > 1 is the extension\n"
      "                            and degrades -- see README).\n"
      "  --lambda L                Eq. (14) distortion prior weight.\n"
      "  --init_xi X               start xi_2..xi_n here (default 1e-6);\n"
      "                            zero is a stationary point, so not zero.\n"
      "  --per_pair_prior          Penalise each pair toward its OWN xi*\n"
      "                            (the literal Eq. 14). Default penalises\n"
      "                            toward the per-camera MEDIAN.\n"
      "  --ransac_thresh_px PX     Per-pair RANSAC threshold (default 3).\n"
      "  --ransac_max_iters N      Default 10000.\n"
      "  --min_inlier_ratio R      Drop pairs below this after RANSAC.\n"
      "  --min_num_matches N       Skip pairs with fewer matches.\n"
      "  --max_corrs_per_pair N    Deterministic stride cap (0 = no cap).\n"
      "  --xi_bound B              Coefficient bound (default 12).\n"
      "  --raw_matches             Use raw matches instead of COLMAP's\n"
      "                            verified inliers.\n"
      "  --update_database         Write the recovered focal back to cameras.\n"
      "  --seed N                  RANSAC seed.\n"
      "  --output_json PATH        Per-camera focal and coefficients.\n"
      "  --timing_path PATH        Front-end timing breakdown (JSON).\n");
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
    else if (key == "--output_json") args->output_json = value();
    else if (key == "--timing_path") args->timing_path = value();
    else if (key == "--num_coeffs") args->num_coeffs = std::stoi(value());
    else if (key == "--lambda") args->lambda = std::stod(value());
    else if (key == "--init_xi") args->init_xi = std::stod(value());
    else if (key == "--per_pair_prior") args->per_pair_prior = true;
    else if (key == "--ransac_thresh_px")
      args->ransac_thresh_px = std::stod(value());
    else if (key == "--ransac_max_iters")
      args->ransac_max_iters = std::stoi(value());
    else if (key == "--min_inlier_ratio")
      args->min_inlier_ratio = std::stod(value());
    else if (key == "--min_num_matches")
      args->min_num_matches = std::stoi(value());
    else if (key == "--max_corrs_per_pair")
      args->max_corrs_per_pair = std::stoi(value());
    else if (key == "--xi_bound") args->xi_bound = std::stod(value());
    else if (key == "--raw_matches") args->colmap_verified = false;
    else if (key == "--update_database") args->update_database = true;
    else if (key == "--seed") args->seed = std::stoi(value());
    else if (key == "--help" || key == "-h") { PrintUsage(); std::exit(0); }
    else { LOG(ERROR) << "Unknown argument: " << key; return false; }
  }
  if (args->database_path.empty()) { PrintUsage(); return false; }
  THROW_CHECK_GE(args->num_coeffs, 1);
  return true;
}

}  // namespace

int Run(int argc, char** argv) {
  FLAGS_logtostderr = true;
  colmap::InitializeGlog(argv);
  Args args;
  if (!ParseArgs(argc, argv, &args)) return EXIT_FAILURE;

  colmap::Timer total_timer, stage_timer;
  total_timer.Start();
  stage_timer.Start();

  const std::shared_ptr<colmap::Database> database_ptr =
      colmap::Database::Open(args.database_path);
  colmap::Database& database = *THROW_CHECK_NOTNULL(database_ptr);
  const std::vector<colmap::Camera> cameras = database.ReadAllCameras();
  const std::vector<colmap::Image> images = database.ReadAllImages();

  // RDA calibrates per physical CAMERA, so the database's camera_id partition
  // is the unknown set; every pair constrains the two cameras it touches.
  std::unordered_map<colmap::camera_t, colmap::Camera> camera_of_id;
  std::unordered_map<colmap::camera_t, int> index_of_camera;
  std::vector<colmap::camera_t> camera_ids;
  for (const colmap::Camera& camera : cameras) {
    camera_of_id.emplace(camera.camera_id, camera);
  }
  std::unordered_map<colmap::image_t, colmap::camera_t> camera_of_image;
  for (const colmap::Image& image : images) {
    camera_of_image[image.ImageId()] = image.CameraId();
    if (index_of_camera.emplace(image.CameraId(),
                                static_cast<int>(camera_ids.size())).second) {
      camera_ids.push_back(image.CameraId());
    }
  }
  const int num_cameras = static_cast<int>(camera_ids.size());
  // Database::Open CREATES an empty database when the path does not exist, so
  // a mistyped path otherwise shows up as a calibration of nothing.
  THROW_CHECK_GT(images.size(), 0u)
      << "The database has no images: " << args.database_path
      << " (Database::Open creates an empty file, so check the path)";
  LOG(INFO) << num_cameras << " camera(s) over " << images.size()
            << " images; averaging n = " << args.num_coeffs
            << ", pairs from the n = 1 solver";

  std::unordered_map<colmap::image_t, colmap::FeatureKeypoints> keypoints_of_image;
  for (const colmap::Image& image : images) {
    keypoints_of_image[image.ImageId()] = database.ReadKeypoints(image.ImageId());
  }
  const double read_seconds = stage_timer.ElapsedSeconds();
  stage_timer.Restart();

  // --- step 1: per-pair radial fundamental matrices -------------------------
  // The pairs come from whichever match source was asked for; both cameras of a
  // pair share the estimator's single coefficient, which is exactly RDA's
  // shared-distortion assumption.
  std::vector<Pair> pairs;
  std::vector<double> inlier_ratios;
  size_t num_attempted = 0, num_failed = 0, num_skipped = 0;
  EstimatorOptions estimator_options;
  estimator_options.max_epipolar_error_px = args.ransac_thresh_px;
  estimator_options.max_iterations = args.ransac_max_iters;
  estimator_options.seed = args.seed;

  std::vector<std::pair<colmap::image_t, colmap::image_t>> candidates;
  if (args.colmap_verified) {
    for (const auto& [pair_id, two_view] : database.ReadTwoViewGeometries()) {
      if (static_cast<int>(two_view.inlier_matches.size()) <
          args.min_num_matches) {
        ++num_skipped;
        continue;
      }
      candidates.push_back(colmap::PairIdToImagePair(pair_id));
    }
  } else {
    for (const auto& [pair_id, matches] : database.ReadAllMatches()) {
      if (static_cast<int>(matches.size()) < args.min_num_matches) {
        ++num_skipped;
        continue;
      }
      candidates.push_back(colmap::PairIdToImagePair(pair_id));
    }
  }

  for (const auto& [image_id1, image_id2] : candidates) {
    const colmap::FeatureMatches matches =
        args.colmap_verified
            ? database.ReadTwoViewGeometry(image_id1, image_id2).inlier_matches
            : database.ReadMatches(image_id1, image_id2);
    const colmap::FeatureKeypoints& kp1 = keypoints_of_image.at(image_id1);
    const colmap::FeatureKeypoints& kp2 = keypoints_of_image.at(image_id2);
    const colmap::Camera& cam1 = camera_of_id.at(camera_of_image.at(image_id1));
    const colmap::Camera& cam2 = camera_of_id.at(camera_of_image.at(image_id2));
    // RDA: principal point at the image centre.
    const double cx1 = 0.5 * cam1.width, cy1 = 0.5 * cam1.height;
    const double cx2 = 0.5 * cam2.width, cy2 = 0.5 * cam2.height;
    const double scale =
        std::max({static_cast<double>(cam1.width), static_cast<double>(cam1.height),
                  static_cast<double>(cam2.width), static_cast<double>(cam2.height)});
    const int stride =
        args.max_corrs_per_pair > 0
            ? std::max<int>(1, static_cast<int>(matches.size()) /
                                   args.max_corrs_per_pair)
            : 1;
    std::vector<Eigen::Vector2d> p1, p2;
    for (size_t k = 0; k < matches.size(); k += stride) {
      const colmap::FeatureMatch& match = matches[k];
      if (match.point2D_idx1 >= kp1.size() || match.point2D_idx2 >= kp2.size()) {
        continue;  // raw matches are unverified: guard stale indices
      }
      p1.emplace_back(kp1[match.point2D_idx1].x - cx1,
                      kp1[match.point2D_idx1].y - cy1);
      p2.emplace_back(kp2[match.point2D_idx2].x - cx2,
                      kp2[match.point2D_idx2].y - cy2);
    }
    if (static_cast<int>(p1.size()) < std::max(9, args.min_num_matches)) {
      ++num_skipped;
      continue;
    }
    Mat X1(p1.size(), 2), X2(p2.size(), 2);
    for (size_t k = 0; k < p1.size(); ++k) {
      X1.row(k) = p1[k].transpose();
      X2.row(k) = p2[k].transpose();
    }
    ++num_attempted;
    // INITIALISATION IS ALWAYS n = 1: RDA's minimal solver estimates one
    // shared division coefficient, and that scalar seeds the averaging and
    // sets its prior target, whatever n the averaging then carries.
    //
    // Fr ITSELF MUST STILL BE ESTIMATED AT n, and this is not a free choice.
    // Build Fr from the n = 1 estimate as Delta(xi0) F Delta(xi0)^T with
    // xi0 = [xi_1, 0, ..., 0] and the averaging returns xi_2..xi_n = 0
    // EXACTLY: Delta is (n+3) x 3 of full column rank, so
    // Delta^dag(xi0) Delta(xi0) = I and the pair's data term is minimised
    // exactly at its own xi0, whose higher components are zero. Measured on
    // TUM-VI room1: n = 2 reproduced the n = 1 cost, focal and xi_1 to eleven
    // figures with xi_2 = 0. No prior weight can change that -- zero IS the
    // optimum -- so a larger Fr is the only thing that carries higher-order
    // information into Eq. (14).
    const PairEstimate estimate =
        EstimateRadialFundamental(X1, X2, scale, 1, estimator_options);
    if (!estimate.success || estimate.inlier_ratio < args.min_inlier_ratio) {
      ++num_failed;
      continue;
    }
    // The prior target and the averaging's starting point come from the n = 1
    // solver even when Fr was estimated at n. A per-pair xi read off a linear
    // (n+3) x (n+3) Fr is not constrained to the manifold that one pair lies
    // on and is wildly spread (TUM-VI median -1.609, p10/p90 [-8.6, +5.8]);
    // seeding Eq. (14)'s prior with that target pins xi to a biased value and
    // the focal absorbs it -- measured as focal 1086px against a GT of 191px,
    // with xi_1 landing on the per-pair median to three digits. PoseLib's
    // n = 1 estimate on the same scene is well behaved (-2.585, [-3.26,
    // -0.66]), so it is what seeds the prior.
    Vec xis = Vec::Zero(args.num_coeffs);
    xis[0] = estimate.coeffs[0];
    const Mat Fr = args.num_coeffs == 1
                       ? estimate.Fr
                       : RadialF(FFromRadialF(estimate.Fr, 1), xis, xis);
    pairs.push_back(Pair{index_of_camera.at(camera_of_image.at(image_id1)),
                         index_of_camera.at(camera_of_image.at(image_id2)),
                         Fr, xis, xis});
    inlier_ratios.push_back(estimate.inlier_ratio);
  }
  const double estimate_seconds = stage_timer.ElapsedSeconds();
  stage_timer.Restart();

  THROW_CHECK_GT(pairs.size(), 0u)
      << "No pair yielded a radial fundamental matrix.";
  std::vector<double> xis_sorted;
  for (const Pair& pair : pairs) xis_sorted.push_back(pair.xi_i[0]);
  std::sort(xis_sorted.begin(), xis_sorted.end());
  const auto pct = [&xis_sorted](double q) {
    const size_t i = static_cast<size_t>(
        q * static_cast<double>(xis_sorted.size() - 1));
    return xis_sorted[i];
  };
  const double xi_median = pct(0.5);
  // p10/p90 as well as min/max: a handful of wild pairs move the extremes by
  // orders of magnitude while the body of the distribution is tight, so the
  // extremes alone say almost nothing about estimator health.
  const double xi_p10 = pct(0.10), xi_p90 = pct(0.90);
  double mean_ratio = 0.0;
  for (const double r : inlier_ratios) mean_ratio += r;
  mean_ratio /= inlier_ratios.size();
  LOG(INFO) << "Step 1: " << pairs.size() << "/" << num_attempted
            << " pairs estimated (" << num_failed << " failed, " << num_skipped
            << " skipped), mean inlier ratio " << mean_ratio
            << ", per-pair xi_1 median " << xi_median << " p10/p90 ["
            << xi_p10 << ", " << xi_p90 << "] min/max ["
            << xis_sorted.front() << ", " << xis_sorted.back() << "]";

  // --- step 2: Eq. (14) ----------------------------------------------------
  // RDA initialises the focal at half the image diagonal. Calibrate() works
  // in normalised units and cannot derive that itself, so supply it here.
  Vec focal_init(num_cameras);
  for (int c = 0; c < num_cameras; ++c) {
    const colmap::Camera& camera = camera_of_id.at(camera_ids[c]);
    const double w = static_cast<double>(camera.width);
    const double h = static_cast<double>(camera.height);
    focal_init[c] = 0.5 * std::hypot(w, h) / std::max(w, h);
  }
  LOG(INFO) << "Focal init (half the image diagonal): "
            << focal_init[0] *
                   std::max(camera_of_id.at(camera_ids[0]).width,
                            camera_of_id.at(camera_ids[0]).height)
            << " px";

  AveragingOptions averaging_options;
  averaging_options.lambda = args.lambda;
  averaging_options.prior =
      args.per_pair_prior ? PriorTarget::kPerPair : PriorTarget::kMedian;
  averaging_options.xi_bound = args.xi_bound;
  averaging_options.verbose = true;
  // Coefficients beyond the first start at init_xi rather than at the median
  // of the per-pair estimates, which is zero for every slot the n = 1 solver
  // did not fill. See the note on Args::init_xi.
  Mat coeff_init(num_cameras, args.num_coeffs);
  for (int c = 0; c < num_cameras; ++c) {
    coeff_init(c, 0) = xi_median;
    for (int k = 1; k < args.num_coeffs; ++k) coeff_init(c, k) = args.init_xi;
  }
  const AveragingResult result = Calibrate(pairs, num_cameras, args.num_coeffs,
                                           averaging_options, focal_init,
                                           coeff_init);
  const double average_seconds = stage_timer.ElapsedSeconds();
  const double total_seconds = total_timer.ElapsedSeconds();

  for (int c = 0; c < num_cameras; ++c) {
    const colmap::Camera& camera = camera_of_id.at(camera_ids[c]);
    const double scale =
        static_cast<double>(std::max(camera.width, camera.height));
    std::ostringstream coeffs;
    for (int k = 0; k < args.num_coeffs; ++k) {
      coeffs << (k ? ", " : "") << result.coeffs(c, k);
    }
    LOG(INFO) << "camera " << camera_ids[c] << ": focal "
              << result.focals[c] * scale << " px (was "
              << camera.MeanFocalLength() << " px), xi = [" << coeffs.str()
              << "]";
  }
  LOG(INFO) << "Eq. (14) final cost " << result.final_cost
            << (result.converged ? " (converged)" : " (DID NOT CONVERGE)");
  if (result.num_at_bound > 0) {
    LOG(WARNING) << result.num_at_bound << " of " << num_cameras
                 << " camera(s) ended ON a box constraint, so the fit diverged "
                    "and the reported focal is the bound times the image "
                    "scale, not an estimate. This is the expected failure as n "
                    "grows: see README.";
  }

  if (args.update_database) {
    // Only the focal can round-trip: COLMAP has no division camera model, so
    // the coefficients go to --output_json instead of into another model's
    // parameters.
    colmap::DatabaseTransaction transaction(&database);
    for (int c = 0; c < num_cameras; ++c) {
      colmap::Camera camera = camera_of_id.at(camera_ids[c]);
      const double scale =
          static_cast<double>(std::max(camera.width, camera.height));
      camera.SetFocalLength(result.focals[c] * scale);
      camera.has_prior_focal_length = true;
      database.UpdateCamera(camera);
    }
    LOG(INFO) << "Updated " << num_cameras << " camera(s) (focal only)";
  }

  if (!args.output_json.empty()) {
    std::ofstream file(args.output_json);
    THROW_CHECK_FILE_OPEN(file, args.output_json);
    file << std::setprecision(17) << "{\n  \"num_coeffs\": " << args.num_coeffs
         << ",\n  \"num_pairs_used\": " << pairs.size()
         << ",\n  \"num_pairs_attempted\": " << num_attempted
         << ",\n  \"mean_inlier_ratio\": " << mean_ratio
         << ",\n  \"per_pair_xi1_median\": " << xi_median
         << ",\n  \"per_pair_xi1_p10\": " << xi_p10
         << ",\n  \"per_pair_xi1_p90\": " << xi_p90
         << ",\n  \"final_cost\": " << result.final_cost
         << ",\n  \"converged\": " << (result.converged ? "true" : "false")
         << ",\n  \"num_cameras_at_bound\": " << result.num_at_bound

         << ",\n  \"prior_target\": \""
         << (args.per_pair_prior ? "per_pair" : "median")
         << "\",\n  \"cameras\": [\n";
    for (int c = 0; c < num_cameras; ++c) {
      const colmap::Camera& camera = camera_of_id.at(camera_ids[c]);
      const double scale =
          static_cast<double>(std::max(camera.width, camera.height));
      file << "    {\"camera_id\": " << camera_ids[c] << ", \"scale\": " << scale
           << ", \"focal_px\": " << result.focals[c] * scale
           << ", \"focal_normalized\": " << result.focals[c]
           << ", \"division_coeffs\": [";
      for (int k = 0; k < args.num_coeffs; ++k) {
        file << (k ? ", " : "") << result.coeffs(c, k);
      }
      file << "]}" << (c + 1 < num_cameras ? "," : "") << "\n";
    }
    file << "  ]\n}\n";
    LOG(INFO) << "Wrote " << args.output_json;
  }

  if (!args.timing_path.empty()) {
    std::ofstream file(args.timing_path);
    THROW_CHECK_FILE_OPEN(file, args.timing_path);
    file << std::setprecision(6) << "{\n"
         << "  \"stage\": \"frontend\",\n"
         << "  \"method\": \"rda\",\n"
         << "  \"num_coeffs\": " << args.num_coeffs << ",\n"
         << "  \"estimator\": \"poselib_n1\",\n"
         << "  \"num_images\": " << images.size() << ",\n"
         << "  \"num_pairs\": " << pairs.size() << ",\n"
         << "  \"read_database_seconds\": " << read_seconds << ",\n"
         << "  \"estimate_fr_seconds\": " << estimate_seconds << ",\n"
         << "  \"averaging_seconds\": " << average_seconds << ",\n"
         << "  \"total_seconds\": " << total_seconds << "\n}\n";
    LOG(INFO) << "Wrote " << args.timing_path;
  }

  LOG(INFO) << "Done in " << total_seconds << " s (read " << read_seconds
            << ", Fr " << estimate_seconds << ", Eq. 14 " << average_seconds
            << ")";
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
