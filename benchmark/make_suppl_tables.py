#!/usr/bin/env python3
"""Regenerate the supplementary LaTeX tables from measured artifacts.

Numbers in a paper should come from a file something wrote, not from a hand
transcription, so every cell here is scored on the spot by
rda_calib_paper_metric.py -- the PAPER's e_cal/e_dist, via the research tree's
vendored metric -- and the LaTeX is emitted from those results.

Style follows figures/tables/tab_pairwise.tex: booktabs, \\footnotesize, and
median over mean as \\makecell[r]{med\\\\[-1pt]\\textcolor{gray}{\\scriptsize mean}}.

Usage:
  make_suppl_tables.py [--fit-dir DIR] [--out-dir DIR] [--cache FILE]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = os.environ.get("PYTHON", sys.executable)
EXP = os.environ.get("EXP", os.path.expanduser("~/gravity_experiments"))

# (json prefix, LaTeX label, scene under EXP/prepared and EXP/runs)
SCENES = [
    ("sn", "ScanNet++", "scannetpp/02a980c994"),
    ("tv", "TUM-VI", "tumvi/room1"),
    ("fi", "FIORD", "fiord/Kitchen_In"),
]
# n = 1 ONLY. The averaging accepts any n, but on real data the higher
# coefficients are either exactly zero or accompanied by a collapsed first
# coefficient, at every prior weight, so a sweep would be one number repeated.
# That result is recorded in the README; the caption below says nothing about
# it, by request.
NS = [1]


def score(gt, label, fit=None, ours=None):
    """Run the paper-metric scorer and read back its JSON.

    Through a temp file rather than /dev/stdout: the scorer also prints a human
    line there, and the two interleave into something json.loads rejects.
    """
    with tempfile.NamedTemporaryFile("r", suffix=".json") as tmp:
        cmd = [PY, os.path.join(HERE, "rda_calib_paper_metric.py"),
               "--gt", gt, "--label", label, "--json-out", tmp.name]
        cmd += ["--fit", fit] if fit else ["--ours-npz", ours]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            tail = (r.stderr.strip().splitlines() or ["(no stderr)"])[-1]
            print(f"  ! {label}: {tail}", file=sys.stderr)
            return None
        print("  " + r.stdout.strip().splitlines()[-1], file=sys.stderr)
        tmp.seek(0)
        return json.load(tmp)


def num(v):
    """One formatting rule for every cell, so a row does not mix 44.45 with 99."""
    if v is None:
        return "--"
    return f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")


def pair(d, key):
    """median over mean, stacked -- the style of tab:pairwise."""
    if d is None:
        return "--"
    return (f"\\makecell[r]{{{num(d[f'{key}_med'])}\\\\[-1pt]"
            f"\\textcolor{{gray}}{{\\scriptsize {num(d[f'{key}_mean'])}}}}}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir",
                    default=os.environ.get(
                        "FITS", os.path.join(REPO, "out", "rda")),
                    help="directory of rda_calibrate json fits")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "paper_tables"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--fit-suffix", default="_final",
                    help="suffix on the rda json names (default _final, the "
                         "fits produced by the released binary)")
    ap.add_argument("--domain", default="inscribed",
                    choices=("inscribed", "corner"),
                    help="radius range to score over (default inscribed)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.cache and os.path.exists(args.cache):
        res = json.load(open(args.cache))
    else:
        res = {}
        for pfx, label, scene in SCENES:
            gt = f"{EXP}/prepared/{scene}/gt_sparse"
            print(f"scoring {scene}", file=sys.stderr)
            res[f"ours_{pfx}"] = score(gt, f"{label} ours",
                                       ours=f"{EXP}/runs/{scene}/ours.npz")
            for n in NS:
                fit = os.path.join(args.fit_dir, f"{pfx}_n{n}{args.fit_suffix}.json")
                res[f"{pfx}_n{n}"] = (score(gt, f"{label} RDA n={n}", fit=fit)
                                      if os.path.exists(fit) else None)
        if args.cache:
            json.dump(res, open(args.cache, "w"), indent=2, sort_keys=True)

    cells = ["Ours"] + [r"\cite{solonets2026global}" for _ in NS]
    keys = ["ours_%s"] + [f"{{}}_n{n}" for n in NS]

    # ---- primary: e_cal / e_dist medians, in the style of tab:calib so the
    # ---- supplementary reads directly against the main calibration table.
    cols = "@{}l" + " r@{\\;/\\;}l" * len(cells) + "@{}"
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\footnotesize",
        "  \\caption{\\textbf{Our reimplementation "
        "of~\\cite{solonets2026global}.}  $e_{\\rm cal}/e_{\\rm dist}$ in "
        "pixels, under the protocol of \\cref{tab:calib}.  Our front-end is "
        "shown for reference.}",
        "  \\label{tab:rda}",
        # No \resizebox here. It scales to the column width in BOTH
        # directions, so with one method column this narrow table would be
        # magnified well past the surrounding text rather than shrunk to fit.
        f"  \\begin{{tabular}}{{{cols}}}",
        "    \\toprule",
        "    Dataset",
    ]
    for c in cells:
        lines.append(f"    & \\multicolumn{{2}}{{c}}{{{c}}}")
    lines[-1] += " \\\\"
    lines.append("    \\midrule")
    for pfx, label, _ in SCENES:
        row = [f"    {label}"]
        for k in keys:
            d = res.get(k % pfx if "%s" in k else k.format(pfx))
            if d is None:
                row.append("    & \\multicolumn{2}{c}{--}")
            else:
                row.append(f"    & {num(d['e_cal_med'])} & {num(d['e_dist_med'])}")
        lines.append("\n".join(row) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    cal = "\n".join(lines) + "\n"

    # ---- alternate: medians with the means in grey beneath, which is where the
    # ---- per-image blow-ups show (FIORD mean 293 against a median of 319).
    cols2 = "@{}l" + "r" * len(cells) + "@{}"
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\footnotesize",
        "  \\caption{\\textbf{Calibration error with means.}  "
        "$e_{\\rm cal}$ in pixels, median with the mean below in grey.  Same "
        "fits as \\cref{tab:rda}; the mean exposes the per-image "
        "blow-ups a median hides.}",
        "  \\label{tab:rda_mean}",
        f"  \\begin{{tabular}}{{{cols2}}}",
        "    \\toprule",
        "    Dataset & " + " & ".join(cells) + " \\\\",
        "    \\midrule",
    ]
    for pfx, label, _ in SCENES:
        row = [label]
        for k in keys:
            row.append(pair(res.get(k % pfx if "%s" in k else k.format(pfx)),
                            "e_cal"))
        lines.append("    " + " & ".join(row) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    shape = "\n".join(lines) + "\n"

    for name, body in (("tab_rda.tex", cal),
                       ("tab_rda_mean.tex", shape)):
        with open(os.path.join(args.out_dir, name), "w") as fh:
            fh.write(body)
        print(f"wrote {os.path.join(args.out_dir, name)}", file=sys.stderr)
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
