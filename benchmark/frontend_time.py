#!/usr/bin/env python3
"""Front-end runtime, measured under one accounting rule for every method.

THE RULE. Everything before the global bundle adjustment is front end. For
COLMAP that means every "Global bundle adjustment" block is NOT front end and
everything else is; for GLOMAP the same, with its global rotation/translation
averaging and track establishment counted as front end.

WHY THIS MATTERS. `"Reconstruction done in N seconds"` is mapper-only, so it
charges COLMAP and GLOMAP nothing for two-view verification -- which happens
during *matching*, in a separate command, and is exactly the stage our method
replaces. Timing the mapper alone makes the baselines look free; it is not a
valid comparison.

OUR METHOD. gravity_averaging_refine is front end in its entirety (it ends
before any bundle adjustment), so its wall clock is taken whole from the
--timing_path JSON it writes.

PASS EVERY LOG OF THE RUN. COLMAP's and GLOMAP's two-view verification runs in
`colmap *_matcher`, a different command from the mapper, so a mapper log alone
charges the baseline nothing for the stage our method replaces. --log is
repeatable and the front-end times add up:

  frontend_time.py colmap --log match.log --log mapper.log

Usage:
  frontend_time.py ours   --database PATH [--gravity PATH] [refine args...]
  frontend_time.py colmap --log PATH [--log PATH ...]
  frontend_time.py glomap --log PATH [--log PATH ...]

Logs are parsed, not re-run, so a run can be accounted repeatedly. Produce one
by redirecting the command's stderr (COLMAP logs there by default).
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# glog line prefix: I1101 21:30:24.632824 1827515 file.cc:185] message
GLOG = re.compile(
    r"^[IWEF](\d{4})\s+(\d{2}):(\d{2}):(\d{2})\.(\d{6})\s+\d+\s+(\S+?):(\d+)\]\s*(.*)$"
)
# COLMAP prints "Elapsed time: 1.234 [minutes]" at the end of a stage.
ELAPSED = re.compile(r"Elapsed time:\s*([0-9.]+)\s*\[(minutes|seconds)\]")

# A log line opens (or continues) a global bundle adjustment if its MESSAGE is
# one of the mapper's BA banners...
#   incremental_pipeline.cc:433  "Global bundle adjustment"
#   incremental_pipeline.cc:80   "Retriangulation and Global bundle adjustment"
# ...or if it was EMITTED BY the bundle adjuster itself (some builds print the
# Ceres summary through glog, which would otherwise land in the front end).
BA_MESSAGE = re.compile(r"global bundle adjustment|^bundle adjustment")
BA_SOURCE = re.compile(r"bundle_adjust|ceres")

# Retriangulation shares a banner with BA above and is charged with it, which is
# the conservative choice: it runs inside the mapper's BA loop, so counting it
# as front end would inflate OUR advantage.


def _stamp(match):
    """Seconds since the start of the month; the MMDD field carries day rollover."""
    mmdd, hh, mm, ss, us = match.group(1, 2, 3, 4, 5)
    return (
        int(mmdd[2:]) * 86400.0
        + int(hh) * 3600.0
        + int(mm) * 60.0
        + int(ss)
        + int(us) / 1e6
    )


def classify(source, message):
    """True if this log line's interval belongs to the bundle adjustment."""
    return bool(
        BA_MESSAGE.search(message.lower()) or BA_SOURCE.search(source.lower())
    )


def split_log(path):
    """-> dict of frontend / BA seconds under the rule in this module's docstring.

    Each interval between consecutive timestamped lines is charged to whichever
    side the line that OPENS it belongs to. A BA banner therefore pays for
    everything until the mapper logs again, which is precisely the adjustment.
    Non-glog noise in between (EXIF warnings and the like) carries no timestamp
    and so changes nothing.
    """
    stamps, ba_flags = [], []
    num_blocks = 0
    previous_ba = False
    for raw in Path(path).read_text(errors="replace").splitlines():
        match = GLOG.match(raw)
        if match is None:
            continue
        is_ba = classify(match.group(6), match.group(8))
        if is_ba and not previous_ba:
            num_blocks += 1
        previous_ba = is_ba
        stamps.append(_stamp(match))
        ba_flags.append(is_ba)

    if len(stamps) < 2:
        raise SystemExit(f"{path}: fewer than two timestamped lines; nothing to split")

    frontend = ba = 0.0
    for k in range(len(stamps) - 1):
        delta = stamps[k + 1] - stamps[k]
        if delta < 0:  # non-monotonic stamps (month rollover): skip the interval
            continue
        if ba_flags[k]:
            ba += delta
        else:
            frontend += delta
    return {
        "frontend_seconds": frontend,
        "ba_seconds": ba,
        "total_seconds": frontend + ba,
        "span_seconds": stamps[-1] - stamps[0],
        "num_ba_blocks": num_blocks,
        "num_log_lines": len(stamps),
    }


def run_ours(args, extra):
    binary = args.binary or "gravity_averaging_refine"
    timing = Path(args.timing or "frontend_timing.json")
    command = [binary, "--database_path", str(args.database),
               "--timing_path", str(timing)]
    if args.gravity:
        command += ["--gravity_path", str(args.gravity)]
    command += extra
    print("+ " + " ".join(command), file=sys.stderr)
    started = time.monotonic()
    completed = subprocess.run(command)
    wall = time.monotonic() - started
    if completed.returncode != 0:
        raise SystemExit(f"{binary} exited {completed.returncode}")
    report = json.loads(timing.read_text())
    # The binary's own total excludes process startup; report both so the
    # number cannot be quietly understated.
    report["wall_seconds_including_startup"] = wall
    report["frontend_seconds"] = report["total_seconds"]
    report["ba_seconds"] = 0.0
    report["method"] = "ours"
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="method", required=True)

    ours = sub.add_parser("ours", help="run and time gravity_averaging_refine")
    ours.add_argument("--database", required=True)
    ours.add_argument("--gravity")
    ours.add_argument("--binary")
    ours.add_argument("--timing")

    for name in ("colmap", "glomap"):
        parsed = sub.add_parser(name, help=f"account existing {name} logs")
        parsed.add_argument(
            "--log", required=True, action="append", metavar="PATH",
            help="repeat once per log of the run (matching AND mapping)")

    args, extra = parser.parse_known_args()

    if args.method == "ours":
        report = run_ours(args, extra)
    else:
        per_log = []
        for path in args.log:
            one = split_log(path)
            one["log"] = path
            one["reported_elapsed_seconds"] = [
                float(m.group(1)) * (60.0 if m.group(2) == "minutes" else 1.0)
                for m in ELAPSED.finditer(Path(path).read_text(errors="replace"))
            ]
            per_log.append(one)
        report = {
            "method": args.method,
            "per_log": per_log,
            "frontend_seconds": sum(x["frontend_seconds"] for x in per_log),
            "ba_seconds": sum(x["ba_seconds"] for x in per_log),
            "total_seconds": sum(x["total_seconds"] for x in per_log),
            "num_ba_blocks": sum(x["num_ba_blocks"] for x in per_log),
        }
        if len(args.log) == 1:
            report["warning"] = (
                "Only one log given. If this is the mapper log, the two-view "
                "verification done by colmap's matcher is NOT counted and the "
                "front-end time is understated; pass the matching log too."
            )

    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
