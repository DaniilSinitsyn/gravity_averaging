#!/usr/bin/env bash
# Produce the paper tables from whatever results are present.
#
#   RDA calibration   needs scripts/30_rda.sh
#   ATE reproduction   needs scripts/20_baselines.sh
#
# Each table is skipped, with a note, when its inputs are missing -- so this
# is safe to run at any point and again later.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

made=0

if [ -d "$OUT/rda" ] && compgen -G "$OUT/rda/*.json" > /dev/null; then
  echo "== RDA calibration, per dataset"
  "$PYTHON" "$REPO/benchmark/rda_all_datasets.py" \
      --fit-dir "$OUT/rda" --data "$DATA" --jobs "${JOBS:-6}" \
      --json-out "$OUT/rda_all_datasets.json" \
      --latex-out "$OUT/tab_rda.tex"
  made=$((made+1))
else
  echo "-- skipping the RDA table: no fits in $OUT/rda (run 30_rda.sh)"
fi

if [ -d "$OUT/arms" ] && compgen -G "$OUT/arms/*/*/arms.json" > /dev/null; then
  echo
  echo "== ATE, per dataset"
  "$PYTHON" "$REPO/benchmark/ate_tables.py" \
      --arms-dir "$OUT/arms" --arms "${TABLE_ARMS:-glomap,pan_ours}" \
      --latex-out "$OUT/tab_repro_ate.tex"
  made=$((made+1))
else
  echo "-- skipping the ATE table: no arms.json under $OUT/arms (run 20_baselines.sh)"
fi

[ "$made" -gt 0 ] || die "nothing to tabulate"
echo
echo "tables in $OUT"
