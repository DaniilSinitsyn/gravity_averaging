#include "gravity_averaging/averaging_global.h"

#include "colmap/math/math.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

namespace colmap {}  // Named here so the using-directive below is valid
                     // even in our headers that include none of COLMAP's.

namespace gravity_averaging {

// This project is a COLMAP extension: everything from colmap:: is used
// unqualified, exactly as it is inside COLMAP itself, but our own symbols
// live in gravity_averaging:: so they never land in another project's
// namespace.
using namespace colmap;  // NOLINT(build/namespaces)


Eigen::Vector3d RobustSVDDirection(const std::vector<Eigen::Vector3d>& vecs,
                                   const std::vector<double>& weights,
                                   const Eigen::Vector3d& sign_ref,
                                   int num_iters,
                                   double scale_rad) {
  Eigen::Vector3d d = sign_ref.normalized();
  const double s2 = scale_rad * scale_rad;
  for (int it = 0; it < num_iters; ++it) {
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    for (size_t k = 0; k < vecs.size(); ++k) {
      double w = weights[k];
      if (it > 0) {
        const double c = std::min(1.0, std::abs(vecs[k].dot(d)));
        const double ang = std::acos(c);
        const double denom = s2 + ang * ang;
        w *= s2 / (denom * denom);
      }
      M += w * vecs[k] * vecs[k].transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(M);
    d = es.eigenvectors().col(2);  // largest eigenvalue is last
  }
  if (d.dot(sign_ref) < 0) d = -d;
  return d;
}

namespace {

// Robust (IRLS Geman-McClure on angular residual) mean of unit vectors.
Eigen::Vector3d RobustMeanDirection(const std::vector<Eigen::Vector3d>& vecs,
                                    const std::vector<double>& weights,
                                    int num_iters,
                                    double scale_rad) {
  Eigen::Vector3d m = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < vecs.size(); ++k) {
    m += weights[k] * vecs[k];
  }
  if (m.norm() < 1e-12) {
    return vecs.empty() ? Eigen::Vector3d::UnitY() : vecs.front();
  }
  m.normalize();
  const double s2 = scale_rad * scale_rad;
  for (int it = 0; it < num_iters; ++it) {
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    for (size_t k = 0; k < vecs.size(); ++k) {
      const double c = std::clamp(vecs[k].dot(m), -1.0, 1.0);
      const double ang = std::acos(c);
      const double denom = s2 + ang * ang;
      const double w = weights[k] * s2 / (denom * denom);
      acc += w * vecs[k];
    }
    if (acc.norm() < 1e-12) {
      break;
    }
    m = acc.normalized();
  }
  return m;
}

}  // namespace

void RunGravityAveraging(const GravityAveragingOptions& options,
                         const PoseGraph& pose_graph,
                         const Reconstruction& reconstruction,
                         std::vector<PosePrior>& pose_priors) {
  // Map gravity-equipped images (trivial frames only) to their pose priors.
  NodeHashMap<image_t, PosePrior*> image_to_prior;
  for (auto& pose_prior : pose_priors) {
    if (pose_prior.corr_data_id.sensor_id.type == SensorType::CAMERA &&
        pose_prior.HasGravity()) {
      const image_t image_id = pose_prior.corr_data_id.id;
      const Image& image = reconstruction.Image(image_id);
      if (image.IsRefInFrame()) {
        image_to_prior.emplace(image_id, &pose_prior);
      }
    }
  }
  if (image_to_prior.empty()) {
    LOG(INFO) << "Gravity averaging: no gravity priors to refine";
    return;
  }

  // Adjacency with the relative rotation R_{i<-j} (g_i = R_{i<-j} g_j).
  // For a stored edge (id1, id2), cam2_from_cam1 maps cam1 -> cam2, so
  // g_2 = R g_1  =>  R_{2<-1} = R and R_{1<-2} = R^T.
  NodeHashMap<image_t, std::vector<std::pair<image_t, Eigen::Matrix3d>>> adj;
  for (const auto& [pair_id, edge] : pose_graph.ValidEdges()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    if (image_to_prior.count(image_id1) == 0 ||
        image_to_prior.count(image_id2) == 0) {
      continue;
    }
    const Eigen::Matrix3d R = edge.cam2_from_cam1.rotation().toRotationMatrix();
    adj[image_id2].emplace_back(image_id1, R);
    adj[image_id1].emplace_back(image_id2, R.transpose());
  }

  // Fixed priors and the mutable consensus estimate.
  NodeHashMap<image_t, Eigen::Vector3d> g_prior;
  NodeHashMap<image_t, Eigen::Vector3d> g;
  std::vector<image_t> nodes;
  nodes.reserve(image_to_prior.size());
  for (const auto& [image_id, prior] : image_to_prior) {
    const Eigen::Vector3d g0 = prior->gravity.normalized();
    g_prior.emplace(image_id, g0);
    g.emplace(image_id, g0);
    nodes.push_back(image_id);
  }

  const double scale_rad = DegToRad(options.robust_scale_deg);
  for (int outer = 0; outer < options.num_outer_iterations; ++outer) {
    NodeHashMap<image_t, Eigen::Vector3d> g_new;
    g_new.reserve(nodes.size());
    for (const image_t image_id : nodes) {
      std::vector<Eigen::Vector3d> vecs;
      std::vector<double> weights;
      vecs.push_back(g_prior.at(image_id));
      weights.push_back(options.prior_weight);
      const auto it = adj.find(image_id);
      if (it != adj.end()) {
        for (const auto& [neighbor_id, R_i_from_j] : it->second) {
          vecs.push_back((R_i_from_j * g.at(neighbor_id)).normalized());
          weights.push_back(1.0);
        }
      }
      if (static_cast<int>(vecs.size()) - 1 < options.min_num_neighbors) {
        g_new[image_id] = g.at(image_id);
        continue;
      }
      if (options.use_svd) {
        g_new[image_id] =
            RobustSVDDirection(vecs, weights, g_prior.at(image_id),
                               options.num_irls_iterations, scale_rad);
      } else {
        g_new[image_id] = RobustMeanDirection(
            vecs, weights, options.num_irls_iterations, scale_rad);
      }
    }
    g = std::move(g_new);
  }

  int num_refined = 0;
  for (const image_t image_id : nodes) {
    image_to_prior.at(image_id)->gravity = g.at(image_id);
    ++num_refined;
  }
  LOG(INFO) << "Gravity averaging: refined " << num_refined << " gravities";
}

}  // namespace gravity_averaging
