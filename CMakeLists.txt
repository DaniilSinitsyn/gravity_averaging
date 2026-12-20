cmake_minimum_required(VERSION 3.18)
project(gravity_averaging LANGUAGES C CXX)
# C is required: COLMAP's FindDependencies looks for OpenMP in both languages,
# and a CXX-only project fails with a misleading "Could NOT find OpenMP".

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

find_package(colmap REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)
include(GetPoseLib)

# ---------------------------------------------------------------------------
# ga_rda -- reimplementation of RDA (radial fundamental matrix averaging),
# generalized to n division coefficients. Self-contained: Eigen + Ceres only.
# ---------------------------------------------------------------------------
add_library(ga_rda STATIC
  src/rda/radial_model.cc
  src/rda/averaging.cc)
target_include_directories(ga_rda PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ga_rda PUBLIC Eigen3::Eigen Ceres::ceres)

# Per-pair radial fundamental matrix estimation (Fitzgibbon 9-point +
# LO-RANSAC), kept apart from the averaging math so that ga_rda stays free of
# PoseLib.
add_library(ga_rda_estimator STATIC src/rda/estimator.cc)
target_link_libraries(ga_rda_estimator PUBLIC ga_rda PoseLib::PoseLib)

# ---------------------------------------------------------------------------
# ga_gravity -- our method: gravity-aligned Sampson refinement (Stages I-III)
# and global gravity averaging. Needs COLMAP (scene/pose graph types, DEGENSAC)
# and PoseLib (5-point and upright 3-point relative pose).
# ---------------------------------------------------------------------------
add_library(ga_gravity STATIC
  src/gravity/sampson.cc
  src/gravity/averaging_global.cc)
target_include_directories(ga_gravity PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(ga_gravity PUBLIC
  colmap::colmap Eigen3::Eigen Ceres::ceres PoseLib::PoseLib)

add_library(gravity_averaging INTERFACE)
target_link_libraries(gravity_averaging INTERFACE ga_rda ga_rda_estimator ga_gravity)

option(GA_BUILD_TESTS "Build C++ tests" ON)
if(GA_BUILD_TESTS)
  enable_testing()
  foreach(t radial_model averaging)
    add_executable(test_${t} tests/test_${t}.cc)
    target_link_libraries(test_${t} PRIVATE ga_rda)
    add_test(NAME ${t} COMMAND test_${t})
  endforeach()
  foreach(t gravity_sampson analytic_sampson)
    add_executable(test_${t} tests/test_${t}.cc)
    target_link_libraries(test_${t} PRIVATE ga_gravity)
    add_test(NAME ${t} COMMAND test_${t})
  endforeach()
  foreach(t rda_estimator)
    add_executable(test_${t} tests/test_${t}.cc)
    target_link_libraries(test_${t} PRIVATE ga_rda_estimator)
    add_test(NAME ${t} COMMAND test_${t})
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Python module. Off by default so a plain C++ build needs no pybind11.
# ---------------------------------------------------------------------------
option(GA_BUILD_PYTHON "Build the pygravity_averaging Python module" OFF)
if(GA_BUILD_PYTHON)
  find_package(pybind11 REQUIRED)
  pybind11_add_module(pygravity_averaging python/bindings.cc)
  target_link_libraries(pygravity_averaging PRIVATE ga_gravity ga_rda_estimator)
endif()

# ---------------------------------------------------------------------------
# CLIs.
# ---------------------------------------------------------------------------
add_executable(gravity_averaging_refine src/exe/refine.cc)
target_link_libraries(gravity_averaging_refine PRIVATE ga_gravity)

# RDA end to end: per-pair Fr, then Eq. (14), with a variable n.
add_executable(rda_calibrate src/exe/rda_calibrate.cc)
target_link_libraries(rda_calibrate PRIVATE ga_rda_estimator colmap::colmap)
