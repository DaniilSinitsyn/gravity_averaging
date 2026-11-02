#!/usr/bin/env bash
# Configure, build and run the test gates.
#
#   colmap_DIR=<install>/share/colmap Ceres_DIR=<install>/lib/cmake/Ceres \
#     scripts/00_build.sh
#
# Point Ceres_DIR at the SAME Ceres that COLMAP was built against: its types
# cross the ABI boundary, so a different version links and then misbehaves.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

: "${colmap_DIR:?set colmap_DIR=<colmap-install>/share/colmap}"

cmake -S "$REPO" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -Dcolmap_DIR="$colmap_DIR" \
  ${Ceres_DIR:+-DCeres_DIR="$Ceres_DIR"} \
  ${GA_BUILD_PYTHON:+-DGA_BUILD_PYTHON=ON}
cmake --build "$BUILD" -j"$(nproc)"
ctest --test-dir "$BUILD" --output-on-failure
echo "built: $BUILD"
