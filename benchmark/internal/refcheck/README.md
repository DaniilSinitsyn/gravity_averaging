# Bit-exact check against the research sources

The port differs from the research sources by 46 lines in the 2,276-line
`sampson.cc`: include paths, the namespace wrapper, and the `num_threads`
option. Those *should* be semantically inert. This proves it rather than
arguing it.

Procedure:

1. Copy `gravity_sampson.{h,cc}`, `gravity_averaging.{h,cc}` and
   `cost_functions/{analytic_gravity_sampson,gravity_aligned_sampson,
   polynomial_division_model}.h` from the research tree, UNMODIFIED.
2. Replace the hard-coded thread counts with 1 (9 lines: `num_threads = 8` and
   `ThreadPool::kMaxNumThreads`). Nothing else is touched -- the sources keep
   their own include paths, satisfied by adding the research tree's `src`
   directory to the include path.
3. Build them as a second Python module (`CMakeLists.txt.example`,
   `bindings.cc`) against the SAME COLMAP, Ceres and PoseLib, with the same
   flags.
4. Run both modules single-threaded on identical inputs and compare
   (`compare_against_reference.py`).

Results. Every output is bit-identical, on synthetic inputs and on real ones:

| inputs | gravity | calib | inlier frac | pair nodes | pair yaw | pair t |
|--------|---------|-------|-------------|------------|----------|--------|
| synthetic, 8 images, 28 pairs | 0 | 0 | 0 | 0 | 0 | 0 |
| eth3d/courtyard, 38 images, 686 pairs, 304k correspondences | 0 | 0 | 0 | 0 | 0 | 0 |
| fiord/Kitchen_In, 200 images, 19768 pairs, 3.2M correspondences, pipeline 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| scannetpp/02a980c994, 544 images, 4417 pairs, 5.4M correspondences, pipeline 2 | 0 | 0 | 0 | 0 | 0 | 0 |

8.9 million real correspondences in total, and the two larger scenes run the
published configuration (`--K 7 --pipeline 2 --analytic 1`). fiord is included
deliberately: it is the hardest scene in the set, where GeoCalib's focal is
79% off and the solve converges at a 10-18% inlier fraction.

Single-threaded on both sides, so this is not "within run-to-run noise" -- the
two are the same computation. `compare_against_reference_real.py` takes the
real inputs, which the research driver itself builds from a COLMAP database
and exports (as flat arrays plus offsets: an object array would be pickled,
and a numpy 2.x pickle cannot be read by numpy 1.x, which is what the module
interpreter has).

The research tree is not modified by any of this: the sources are copied to a
scratch directory first. `CMakeLists.txt.example` has the absolute path to the
research tree in it, which is why it is an example rather than a build file.
