#!/usr/bin/env bash
# Run the front-end on every scene, writing a refined database per scene.
#
#   DATA=/path/to/prepared scripts/10_refine.sh
#   DATASETS=tumvi,fiord scripts/10_refine.sh        # subset
#   REFINE_ARGS="--pipeline 1" scripts/10_refine.sh  # override the pipeline
#
# pipeline 2 (projective middle, Hartley focal init) is the default because it
# does not trust the prior focal. Use pipeline 1 when the prior is reliable.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need "$BUILD/gravity_averaging_refine"

REFINE_ARGS="${REFINE_ARGS:---pipeline 2 --num_division_coeffs 4 --shared_calib 1}"
EXPORT_MODEL="${EXPORT_MODEL:-OPENCV_FISHEYE}"

refine_one() {
  local scene="$1"
  local src="$DATA/$scene" dst="$OUT/refine/$scene"
  mkdir -p "$dst"
  [ -f "$dst/refined.db" ] && { echo "skip $scene"; return; }

  # Gravity and calibration priors from the scene's GeoCalib output.
  # --scale is the image normalisation max(width, height); it converts
  # GeoCalib's k1 into our c_1 and differs per dataset, so read it from the
  # database rather than assuming one value.
  local scale
  scale=$("$PYTHON" - "$src/db.db" <<'EOF'
import sqlite3, sys
con = sqlite3.connect(sys.argv[1])
w, h = con.execute("SELECT width, height FROM cameras LIMIT 1").fetchone()
print(max(int(w), int(h)))
EOF
) || { echo "FAIL scale $scene"; return; }

  "$PYTHON" "$REPO/benchmark/export_geocalib.py" \
      --geocalib "$src/geocalib.npz" --out-prefix "$dst/priors" \
      --scale "$scale" \
      > "$dst/priors.log" 2>&1 || { echo "FAIL priors $scene"; return; }

  # Refine into a COPY: the pass rewrites the camera and invalidates the
  # stored inlier sets, so the input database must not be touched.
  cp "$src/db.db" "$dst/refined.db"
  "$BUILD/gravity_averaging_refine" \
      --database_path "$src/db.db" --output_database_path "$dst/refined.db" \
      --gravity_path "$dst/priors.gravity.txt" \
      --calib_init "$dst/priors.calib.txt" \
      --export_camera_model "$EXPORT_MODEL" --reverify \
      --write_two_view_geometries \
      --output_json "$dst/calib.json" --timing_path "$dst/frontend.json" \
      $REFINE_ARGS > "$dst/refine.log" 2>&1 \
    && echo "done $scene" || echo "FAIL $scene (see $dst/refine.log)"
}

mapfile -t scenes < <(list_scenes)
echo "refining ${#scenes[@]} scene(s) into $OUT/refine"
pool refine_one "${scenes[@]}"
