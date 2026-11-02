#!/usr/bin/env bash
# Run the evaluation arms and score each against ground truth.
#
#   DATA=/path/to/prepared scripts/20_baselines.sh
#   ARMS=glomap,pan_ours scripts/20_baselines.sh
#
# An arm is a choice of camera, pose priors and two-view edges. The full set:
#   colmap colmap_ours colmap_gt glomap glomap_ours
#   pan_geocalib pan_ours pan_reference
#
# This is the expensive one -- each arm runs a mapper over the whole scene.
# Expect hours per dataset, not minutes.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$BUILD/gravity_averaging_refine"

ARMS="${ARMS:-colmap,colmap_ours,glomap,glomap_ours,pan_geocalib,pan_ours,pan_reference}"
REFINE_ARGS="${REFINE_ARGS:---pipeline 2 --num_division_coeffs 4 --shared_calib 1}"

arm_one() {
  local scene="$1"
  local dst="$OUT/arms/$scene"
  mkdir -p "$dst"
  [ -f "$dst/arms.json" ] && { echo "skip $scene"; return; }
  "$PYTHON" "$REPO/benchmark/run_arms.py" \
      --scene "$DATA/$scene" --out "$dst" --arms "$ARMS" \
      --refine-bin "$BUILD/gravity_averaging_refine" \
      --refine-args "$REFINE_ARGS" > "$dst/arms.log" 2>&1 \
    && echo "done $scene" || echo "FAIL $scene (see $dst/arms.log)"
}

mapfile -t scenes < <(list_scenes)
echo "running arms [$ARMS] on ${#scenes[@]} scene(s)"
# Mappers are themselves parallel, so do not stack many scenes at once.
JOBS="${JOBS_ARMS:-2}" pool arm_one "${scenes[@]}"
