#!/usr/bin/env python3
"""Score RDA on every scene of every dataset and aggregate per dataset row.

The row value is the MEDIAN OVER SCENES of each scene's median grid error,
which is how the paper's calibration table is built, and the scoring goes
through benchmark/rda_calib_paper_metric.py so the figures land in the same
units and definitions as the published cells.

The "ours" column is NOT rescored here. It is quoted from the paper, because
re-deriving it would reproduce the published value only to within the research
tree's artifact drift (about 5%), and a supplementary table that silently
disagrees with the main table is worse than one that reuses its numbers.

Usage:
  rda_all_datasets.py --fit-dir DIR [--jobs 6] [--json-out OUT]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# Overridable so nothing is tied to one machine. PYTHON needs pycolmap, numpy
# and scipy; DATA is the root holding <dataset>/<scene>/.
PY = os.environ.get("PYTHON", sys.executable)
PREPARED = os.environ.get("DATA",
                          os.path.expanduser("~/gravity_experiments/prepared"))

# Row order and the published "ours" cells (e_cal / e_dist, px). Kept as
# STRINGS so they reproduce the main table's formatting exactly -- as floats,
# 1.20 prints as 1.2 and the supplementary no longer matches the paper.
ROWS = [
    ("scannetpp", "ScanNet++", ("1.32", "1.20")),
    ("tumvi",     "TUM-VI",    ("0.64", "0.63")),
    ("euroc",     "EuRoC",     ("1.84", "1.84")),
    ("kitti360",  "KITTI-360", ("6.47", "5.29")),
    ("fiord",     "FIORD",     ("10.1", "8.78")),
    ("eth3d",     "ETH3D",     ("22.7", "1.91")),
]


def score(ds, scene, fit, data):
    gt = f"{data}/{ds}/{scene}/gt_sparse"
    db = f"{data}/{ds}/{scene}/db.db"
    with tempfile.NamedTemporaryFile("r", suffix=".json") as tmp:
        cmd = [PY, os.path.join(HERE, "rda_calib_paper_metric.py"),
               "--gt", gt, "--fit", fit, "--json-out", tmp.name,
               "--label", f"{ds}/{scene}"]
        if os.path.exists(db):
            cmd += ["--database", db]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            tail = (r.stderr.strip().splitlines() or ["(no stderr)"])[-1]
            print(f"  ! {ds}/{scene}: {tail}", file=sys.stderr)
            return None
        tmp.seek(0)
        out = json.load(tmp)
    print(f"  {ds}/{scene:<16} e_cal={out['e_cal_med']:9.3f} "
          f"e_dist={out['e_dist_med']:9.3f}", file=sys.stderr)
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir",
                    default=os.environ.get(
                        "FITS", os.path.join(REPO, "out", "rda")),
                    help="directory of rda_calibrate json fits")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--data", default=PREPARED,
                    help="root holding <dataset>/<scene>/ (default $DATA)")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--latex-out", default="",
                    help="write the supplementary table here")
    args = ap.parse_args()

    tasks = []
    for ds, _, _ in ROWS:
        for f in sorted(os.listdir(args.fit_dir)):
            if f.startswith(f"{ds}__") and f.endswith(".json"):
                tasks.append((ds, f[len(ds) + 2:-5],
                              os.path.join(args.fit_dir, f), args.data))

    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(score, *t): t for t in tasks}
        for fu, t in futs.items():
            r = fu.result()
            if r:
                results[f"{t[0]}/{t[1]}"] = r

    print()
    print("| Dataset | # | ours $e_{cal}$/$e_{dist}$ | RDA $e_{cal}$/$e_{dist}$ |")
    print("|---|---|---|---|")
    table = {}
    for ds, label, ours in ROWS:
        cal = [v["e_cal_med"] for k, v in results.items()
               if k.startswith(ds + "/")]
        dist = [v["e_dist_med"] for k, v in results.items()
                if k.startswith(ds + "/")]
        if not cal:
            print(f"| {label} | 0 | {ours[0]} / {ours[1]} | -- |")
            continue
        mc, md = median(cal), median(dist)
        table[ds] = {"n": len(cal), "ours": ours, "rda": (mc, md),
                     "scenes": sorted(k for k in results if
                                      k.startswith(ds + "/"))}
        print(f"| {label} | {len(cal)} | {ours[0]} / {ours[1]} "
              f"| {mc:.2f} / {md:.2f} |")

    if args.latex_out:
        lines = [
            "\\begin{table}[t]",
            "  \\centering",
            "  \\footnotesize",
            "  \\caption{\\textbf{Calibration accuracy against~"
            "\\cite{solonets2026global}.}  $e_{\\rm cal}/e_{\\rm dist}$ in "
            "pixels, median over the scenes of each dataset, under the "
            "protocol of \\cref{tab:calib}.}",
            "  \\label{tab:rda}",
            "  \\begin{tabular}{@{}l r@{\\;/\\;}l r@{\\;/\\;}l@{}}",
            "    \\toprule",
            "    Dataset",
            "    & \\multicolumn{2}{c}{Ours}",
            "    & \\multicolumn{2}{c}{\\cite{solonets2026global}} \\\\",
            "    \\midrule",
        ]
        def fmt(v):
            return f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
        for ds, label, ours in ROWS:
            if ds not in table:
                continue
            mc, md = table[ds]["rda"]
            lines.append(f"    {label}")
            lines.append(f"    & \\textbf{{{ours[0]}}} & \\textbf{{{ours[1]}}}")
            lines.append(f"    & {fmt(mc)} & {fmt(md)} \\\\")
        lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
        body = "\n".join(lines) + "\n"
        open(args.latex_out, "w").write(body)
        print()
        print(body)

    if args.json_out:
        json.dump({"rows": table, "per_scene": results},
                  open(args.json_out, "w"), indent=2, sort_keys=True)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
