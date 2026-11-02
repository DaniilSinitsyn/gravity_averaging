#!/usr/bin/env bash
# Build a scene directory from raw images: COLMAP database + GeoCalib priors.
#
#   RAW=/path/to/raw DATA=/path/to/prepared scripts/05_prepare.sh
#
# RAW holds <dataset>/<scene>/images/. For each one this writes
# $DATA/<dataset>/<scene>/ with db.db, images/ (a symlink) and geocalib.npz --
# the layout every later script expects. gt_sparse/ is NOT produced here: it is
# the dataset's own ground truth and is only needed for scoring.
#
# Knobs:
#   MATCHER        exhaustive (default) | sequential | spatial
#                  sequential is right for video (EuRoC, TUM-VI, KITTI-360),
#                  exhaustive for unordered collections.
#   CAMERA_MODEL   the model COLMAP matches under (default OPENCV_FISHEYE).
#                  The front-end replaces it, but two-view verification runs
#                  under whatever is set here, so a wildly wrong model costs
#                  inliers before the refiner ever sees the pairs.
#   GEOCALIB_PYTHON  interpreter with torch + geocalib (default: $PYTHON)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

: "${RAW:?set RAW=<root holding <dataset>/<scene>/images/>}"
command -v colmap >/dev/null || die "colmap not on PATH"

MATCHER="${MATCHER:-exhaustive}"
CAMERA_MODEL="${CAMERA_MODEL:-OPENCV_FISHEYE}"
GEOCALIB_PYTHON="${GEOCALIB_PYTHON:-$PYTHON}"

prepare_one() {
  local scene="$1"
  local src="$RAW/$scene" dst="$DATA/$scene"
  mkdir -p "$dst"

  if [ ! -e "$dst/images" ]; then ln -s "$(cd "$src/images" && pwd)" "$dst/images"; fi

  if [ ! -f "$dst/db.db" ]; then
    colmap feature_extractor --database_path "$dst/db.db" \
        --image_path "$dst/images" \
        --ImageReader.camera_model "$CAMERA_MODEL" \
        --ImageReader.single_camera 1 \
        > "$dst/prepare.log" 2>&1 || { echo "FAIL extract $scene"; return; }
    colmap "${MATCHER}_matcher" --database_path "$dst/db.db" \
        >> "$dst/prepare.log" 2>&1 || { echo "FAIL match $scene"; return; }
  fi

  if [ ! -f "$dst/geocalib.npz" ]; then
    "$GEOCALIB_PYTHON" "$REPO/benchmark/run_geocalib.py" \
        "$dst/images" "$dst/geocalib.npz" \
        >> "$dst/prepare.log" 2>&1 || { echo "FAIL geocalib $scene"; return; }
  fi
  echo "done $scene"
}

mapfile -t scenes < <(cd "$RAW" && for d in */*/images; do echo "${d%/images}"; done)
[ "${#scenes[@]}" -gt 0 ] || die "no <dataset>/<scene>/images/ under $RAW"
echo "preparing ${#scenes[@]} scene(s) into $DATA (matcher=$MATCHER, camera=$CAMERA_MODEL)"
# Feature extraction already uses the GPU and all cores; do not stack scenes.
JOBS="${JOBS_PREPARE:-1}" pool prepare_one "${scenes[@]}"
