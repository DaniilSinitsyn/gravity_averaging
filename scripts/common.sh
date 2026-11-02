#!/usr/bin/env bash
# Shared settings for the experiment scripts. Override any of these in the
# environment; nothing here is baked into a path inside the repo.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD:-$REPO/build}"

# A scene directory holds: db.db, images/, geocalib.npz, gt_sparse/.
# DATA is the root holding <dataset>/<scene>/ directories.
DATA="${DATA:-$HOME/gravity_experiments/prepared}"
OUT="${OUT:-$REPO/out}"
WORK="${WORK:-$OUT/work}"          # scratch: private database copies
JOBS="${JOBS:-8}"                  # concurrent scenes

# Python with pycolmap, numpy and scipy. The evaluation scripts import
# pycolmap BEFORE numpy on purpose; importing numpy first binds an older
# libstdc++ and pycolmap then fails to load.
PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT" "$WORK"

die() { echo "error: $*" >&2; exit 1; }

need() {
  [ -x "$1" ] || die "missing $1 -- run scripts/00_build.sh first"
}

# All scenes as "<dataset>/<scene>", or the subset in DATASETS/SCENES.
list_scenes() {
  local ds_filter="${DATASETS:-}"
  for d in "$DATA"/*/; do
    local ds; ds="$(basename "$d")"
    if [ -n "$ds_filter" ] && [[ ",$ds_filter," != *",$ds,"* ]]; then continue; fi
    for s in "$d"*/; do
      [ -f "$s/db.db" ] || continue
      echo "$ds/$(basename "$s")"
    done
  done
}

# Run a function over scenes, JOBS at a time.
pool() {
  local fn="$1"; shift
  local n=0
  for scene in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
    "$fn" "$scene" &
    n=$((n+1))
  done
  wait
  echo "$n scene(s) processed"
}
