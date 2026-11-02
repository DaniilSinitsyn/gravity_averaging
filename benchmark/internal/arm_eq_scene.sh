#!/bin/bash
# Arm-level equivalence on one scene, end to end:
#   solve with each implementation (paper config), then run the research arm
#   tool once per solution so the injector, mapper and GT alignment are shared
#   and only the solution differs.
set -u
G=/home/wiss/sida/projects/gravity_colmap
AB=/storage/local/sida/ga_ab
C=/storage/local/sida/ga_copies
M=$G/clean_git_repo/gravity_averaging/build311
P="$1"; tag="$2"; shift 2; extra="$*"

for side in old new; do
  d=$C/${tag}_$side; mkdir -p "$d"
  cp "$P/db.db" "$P/geocalib.npz" "$d/"
  mod=""; [ "$side" = new ] && mod="--module-dir $M"
  (cd "$G" && env -u LD_LIBRARY_PATH .venv/bin/python $AB/bin/ab_backend.py $side $mod -- \
      --db "$d/db.db" --geocalib "$d/geocalib.npz" --out "$AB/${tag}_$side.npz" \
      --K 7 --pipeline 2 --analytic 1 $extra > "$AB/${tag}_$side.log" 2>&1)
  echo "solved: $side"
done

O=/storage/local/sida/ga_armeq_$tag
rm -rf "$O"; mkdir -p "$O/ref" "$O/new"
for side in old new; do
  out=$O/ref; [ "$side" = new ] && out=$O/new
  (cd "$G" && env -u LD_LIBRARY_PATH .venv/bin/python $AB/bin/ab_backend.py old \
      --driver $G/tools/glomap_ate_configs.py -- \
      --db "$P/db.db" --poses "$AB/${tag}_$side.npz" --images "$P/images" \
      --gt_sparse "$P/gt_sparse" --geocalib "$P/geocalib.npz" \
      --out "$out" --configs 3,4,1,2 > "$O/$side.log" 2>&1)
  echo "arms done: $side"
done
echo "ARM EQ COMPLETE: $tag"
