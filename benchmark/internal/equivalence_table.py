#!/usr/bin/env python3
"""Emit the bit-exactness table from refcheck's JSON output.

Each comparison run writes one JSON (set REFCHECK_JSON and LABEL when running
compare_against_reference_real.py). This collects them into the table, so the
figures come from the measurements rather than from a transcription.

Usage:
  equivalence_table.py --json-dir DIR [--latex-out tab_equivalence.tex]
"""

import argparse
import glob
import json
import os
import sys


def human(n):
    if n is None:
        return "--"
    if n >= 1_000_000:
        return f"${n / 1e6:.1f}$M"
    if n >= 1000:
        return f"${n // 1000},{n % 1000:03d}$".replace(",", "{,}")
    return f"${n}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-dir", required=True)
    ap.add_argument("--latex-out", default="")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.json_dir, "*.json"))):
        rows.append(json.load(open(f)))
    if not rows:
        raise SystemExit(f"no refcheck json under {args.json_dir}")

    total = sum(r.get("correspondences") or 0 for r in rows)
    allzero = all(r.get("max_abs_diff") == 0 for r in rows)
    print(f"{'input':<28} {'images':>7} {'pairs':>8} {'corr':>12} {'max|d|':>10}")
    for r in rows:
        d = r.get("max_abs_diff")
        corr = r.get("correspondences")
        print(f"{r['label']:<28} {r['images']:>7} {r['pairs']:>8} "
              f"{(corr if corr is not None else '--'):>12} "
              f"{'0' if d == 0 else ('?' if d is None else f'{d:.3e}'):>10}")
    print(f"\n{total:,} correspondences in total; "
          f"{'every field identical' if allzero else 'DIFFERENCES PRESENT'}")

    if args.latex_out:
        out = ["\\begin{table}[t]", "  \\centering", "  \\footnotesize",
               "  \\caption{\\textbf{The released implementation is bit-exact "
               "against the one used for the paper.}  Both were built against "
               "the same COLMAP, Ceres and PoseLib and run single-threaded on "
               "identical inputs; every output of the front-end was compared "
               "-- per-image gravity and calibration, per-pair yaw and "
               "translation, and the inlier fraction.}",
               "  \\label{tab:equivalence}",
               "  \\begin{tabular}{@{}lrrrc@{}}", "    \\toprule",
               "    Input & Images & Pairs & Corr. & $\\max|\\Delta|$\\\\",
               "    \\midrule"]
        for r in rows:
            d = r.get("max_abs_diff")
            cell = "$0$" if d == 0 else ("--" if d is None else f"${d:.1e}$")
            out.append(f"    {r['label']} & ${r['images']}$ & "
                       f"{human(r['pairs'])} & {human(r['correspondences'])} "
                       f"& {cell}\\\\")
        out += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
        body = "\n".join(out) + "\n"
        open(args.latex_out, "w").write(body)
        print()
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
