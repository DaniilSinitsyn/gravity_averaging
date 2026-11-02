# Internal provenance tools

These are kept as the record of how the equivalence claim in the top-level
README was established. **They do not run on a clone**: they need the research
tree the method was developed in, which is not part of this repository, and
the absolute paths inside them point at that tree.

| | |
|---|---|
| `refcheck/` | builds the research sources as a second Python module against the same COLMAP, Ceres and PoseLib, runs both single-threaded on identical inputs, and compares every output field |
| `arm_eq_scene.sh` | feeds each implementation's solution through the same arm tool, so an ATE difference can be attributed to the solution rather than the pipeline |

The result they produced: bit-identical output over four input sets and 8.9M
real correspondences — per-image gravity and calibration, per-pair yaw and
translation, inlier fraction — with the research tree never modified.

Nothing else in this repository depends on them.
