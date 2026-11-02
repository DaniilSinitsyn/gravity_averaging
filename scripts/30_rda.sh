#!/usr/bin/env bash
# Run RDA on every scene.
#
#   DATA=/path/to/prepared scripts/30_rda.sh
#   N_COEFFS=2 scripts/30_rda.sh
#
# --num_coeffs sets n for the AVERAGING only; the per-pair stage is always
# RDA's n = 1 minimal solver.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$BUILD/rda_calibrate"

N_COEFFS="${N_COEFFS:-1}"
THRESH="${THRESH:-2.0}"
mkdir -p "$OUT/rda"

rda_one() {
  local scene="$1"
  local tag="${scene/\//__}"
  [ -f "$OUT/rda/$tag.json" ] && { echo "skip $scene"; return; }
  # Private copy: several processes on one sqlite file gives "database is
  # locked" and the run dies without a fit.
  cp "$DATA/$scene/db.db" "$WORK/$tag.db"
  "$BUILD/rda_calibrate" --database_path "$WORK/$tag.db" \
      --num_coeffs "$N_COEFFS" --ransac_thresh_px "$THRESH" \
      --max_corrs_per_pair 0 --output_json "$OUT/rda/$tag.json" \
      > "$OUT/rda/$tag.log" 2>&1 \
    && echo "done $scene" || echo "FAIL $scene (see $OUT/rda/$tag.log)"
  rm -f "$WORK/$tag.db"
}

mapfile -t scenes < <(list_scenes)
echo "running RDA n=$N_COEFFS on ${#scenes[@]} scene(s)"
pool rda_one "${scenes[@]}"
