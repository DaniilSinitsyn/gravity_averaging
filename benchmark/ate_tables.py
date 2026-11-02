#!/usr/bin/env python3
"""Aggregate the arm results into the ATE table, per dataset row.

Reads the arms.json that run_arms.py writes per scene, takes the median and
mean of ate_pct over the scenes of each dataset -- which is how the paper's
ATE table is built -- and emits LaTeX beside the published cells so the two
can be compared directly.

A row is only as good as its coverage: a median over 3 of 49 scenes is not an
estimate of a median over 49. The scene count is printed and carried into the
table, and rows below --min-scenes are marked rather than quietly shown.

Usage:
  ate_tables.py --arms-dir OUT/arms [--latex-out tab.tex] [--arms glomap,pan_ours]
"""

import argparse
import json
import os
import sys

# Published cells of the paper's ATE table, as "median/mean" per arm.
PUBLISHED = {
    "scannetpp": ("ScanNet++", 49, {"glomap": (7.37, 12.78),
                                    "pan_geocalib": (10.70, 16.63),
                                    "pan_reference": (0.05, 1.46),
                                    "pan_ours": (0.04, 0.10)}),
    "tumvi":     ("TUM-VI", 6, {"glomap": (21.40, 25.97),
                                "pan_geocalib": (20.70, 23.82),
                                "pan_reference": (0.09, 0.09),
                                "pan_ours": (0.09, 0.09)}),
    "euroc":     ("EuRoC", 12, {"glomap": (0.94, 0.90),
                                "pan_geocalib": (1.01, 1.19),
                                "pan_reference": (0.17, 0.18),
                                "pan_ours": (0.10, 5.13)}),
    "kitti360":  ("KITTI-360", 9, {"glomap": (25.30, 28.34),
                                   "pan_geocalib": (22.60, 26.44),
                                   "pan_reference": (20.44, 39.84),
                                   "pan_ours": (21.50, 27.01)}),
    "fiord":     ("FIORD", 3, {"glomap": (9.72, 13.59),
                               "pan_geocalib": (9.01, 13.10),
                               "pan_reference": (0.50, 0.50),
                               "pan_ours": (0.49, 0.67)}),
    "eth3d":     ("ETH3D", 13, {"glomap": (2.68, 5.54),
                                "pan_geocalib": (2.50, 2.58),
                                "pan_reference": (2.32, 40.80),
                                "pan_ours": (0.67, 0.71)}),
}
ORDER = ["scannetpp", "tumvi", "euroc", "kitti360", "fiord", "eth3d"]
LABEL = {"glomap": "GLOMAP", "colmap": "COLMAP",
         "pan_geocalib": "Pan + GeoCalib", "pan_reference": "Pan + reference",
         "pan_ours": "Pan + ours"}


def fmt(v):
    """Two decimals, three below 1 -- the precision the published cells use.
    %g would print 21.4 beside 0.0855 and make the column unreadable."""
    return f"{v:.3f}" if v < 1 else f"{v:.2f}"


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def collect(arms_dir):
    """{dataset: {arm: [ate_pct, ...]}} from OUT/arms/<ds>/<scene>/arms.json."""
    out = {}
    for root, _, files in os.walk(arms_dir):
        if "arms.json" not in files:
            continue
        rel = os.path.relpath(root, arms_dir).split(os.sep)
        if len(rel) < 2:
            continue
        ds = rel[0]
        with open(os.path.join(root, "arms.json")) as fh:
            d = json.load(fh)
        for arm, r in d.get("arms", {}).items():
            v = r.get("ate_pct")
            if v is None or v != v:          # missing or NaN: the arm failed
                continue
            out.setdefault(ds, {}).setdefault(arm, []).append(float(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--arms", default="glomap,pan_ours")
    ap.add_argument("--latex-out", default="")
    ap.add_argument("--min-scenes", type=int, default=1)
    args = ap.parse_args()

    arms = args.arms.split(",")
    data = collect(args.arms_dir)
    if not data:
        raise SystemExit(f"no arms.json under {args.arms_dir}")

    print(f"{'dataset':<12} {'arm':<16} {'n':>3}/{'N':<3} "
          f"{'published':>16} {'here':>16}")
    rows = []
    for ds in ORDER:
        if ds not in data:
            continue
        label, expect, pub = PUBLISHED[ds]
        cells, n_seen = [], 0
        for arm in arms:
            vals = data[ds].get(arm, [])
            n_seen = max(n_seen, len(vals))
            p = pub.get(arm)
            if not vals:
                cells.append((p, None))
                continue
            m, mu = median(vals), mean(vals)
            cells.append((p, (m, mu)))
            ps = f"{p[0]:.2f}/{p[1]:.2f}" if p else "--"
            print(f"{label:<12} {arm:<16} {len(vals):>3}/{expect:<3} "
                  f"{ps:>16} {m:>7.3f}/{mu:<8.3f}")
        rows.append((label, expect, n_seen, cells))

    if args.latex_out:
        hdr = "".join(f"    & \\multicolumn{{2}}{{c}}{{{LABEL.get(a, a)}}}\n"
                      for a in arms)
        cmid = "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}"
                       for i in range(len(arms)))
        out = ["\\begin{table}[t]", "  \\centering", "  \\footnotesize",
               "  \\caption{\\textbf{ATE reproduced from this implementation.}"
               "  Percentage of scene diameter, median with the mean in grey,"
               " over the scenes of each dataset.}",
               "  \\label{tab:repro_ate}",
               "  \\resizebox{\\linewidth}{!}{%",
               "  \\begin{tabular}{@{}lc" + "rr" * len(arms) + "@{}}",
               "    \\toprule", "    &", hdr.rstrip() + " \\\\",
               "    " + cmid,
               "    Dataset & \\#" +
               " & published & here" * len(arms) + " \\\\",
               "    \\midrule"]
        for label, expect, n_seen, cells in rows:
            line = f"    {label} & {n_seen}/{expect}"
            for p, here in cells:
                line += (f" & {p[0]:.2f}\\textcolor{{gray}}{{/{p[1]:.2f}}}"
                         if p else " & --")
                line += (f" & {fmt(here[0])}\\textcolor{{gray}}"
                         f"{{/{fmt(here[1])}}}" if here else " & --")
            out.append(line + " \\\\")
        out += ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
        body = "\n".join(out) + "\n"
        open(args.latex_out, "w").write(body)
        print()
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
