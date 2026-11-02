# PoseLib resolution.
#
# COLMAP consumes PoseLib through FetchContent and *exports* the static archive
# as colmap::PoseLib, but it does not install PoseLib's headers. So an external
# project can link COLMAP's PoseLib but cannot include it. We therefore fetch
# the same pinned revision COLMAP pins (src/thirdparty/CMakeLists.txt) so the
# code we compile is bit-identical to the code inside libcolmap.
#
# Set FETCHCONTENT_SOURCE_DIR_POSELIB to an existing checkout to skip the
# download, e.g. <colmap-build>/_deps/poselib-src.

set(GA_POSELIB_COMMIT "fa7280fee27f97aff31ae7f98bab7f583fac7d08")

if(TARGET PoseLib::PoseLib)
  return()
endif()

find_package(PoseLib QUIET)
if(PoseLib_FOUND)
  message(STATUS "PoseLib: found via find_package")
  return()
endif()

include(FetchContent)
FetchContent_Declare(poselib
  URL https://github.com/PoseLib/PoseLib/archive/${GA_POSELIB_COMMIT}.zip
  EXCLUDE_FROM_ALL)
message(STATUS "PoseLib: fetching ${GA_POSELIB_COMMIT}")
FetchContent_MakeAvailable(poselib)
# PoseLib exposes its whole source dir as an include path, so its "benchmark"
# folder shadows Google Benchmark's <benchmark/benchmark.h>. COLMAP renames it;
# so do we.
if(EXISTS "${poselib_SOURCE_DIR}/benchmark")
  file(RENAME "${poselib_SOURCE_DIR}/benchmark" "${poselib_SOURCE_DIR}/poselib_benchmark")
endif()
