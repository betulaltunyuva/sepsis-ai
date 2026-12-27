"""Runs the analysis steps in scripts/ in an order that respects their dependencies.

The steps are numbered in the order they were written, which is not always the order they can run in: the README
figures (16), the demo animation (23) and the story cards (24) use results of later steps (13, 14, 17, 19, 21), and
the demo bundle (25) packs outputs of steps 06, 08, 13 and 32. This module keeps that order in one place.

  python -m sepsisai.pipeline --list                 the steps, in run order, with their typical time
  python -m sepsisai.pipeline                        everything (about 4 hours on a laptop, mostly training)
  python -m sepsisai.pipeline --from 26 --to 31      a range of step numbers (still in run order)
  python -m sepsisai.pipeline --only 36 37 38        selected steps
  python -m sepsisai.pipeline --reports-only         only the steps that rebuild reports from saved results
  python -m sepsisai.pipeline --dry-run ...          print what would run

Each step runs as its own process with the current Python, from the repository root; the run stops at the first
failure.
"""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


@dataclass(frozen=True)
class Step:
    number: int
    minutes: float          # typical time on a laptop, from the README table
    report_only: bool = False  # rebuilds outputs from saved results; no download or training

    @property
    def script(self) -> Path:
        matches = sorted(SCRIPTS.glob(f"{self.number:02d}_*.py"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one script for step {self.number:02d}, found {len(matches)}")
        return matches[0]


# Run order. Numbers are the script prefixes; see the module docstring for why 16, 23, 24 and 25 move.
ORDER = [
    Step(1, 60), Step(2, 1), Step(3, 1), Step(4, 0.1), Step(5, 0.2), Step(6, 1), Step(7, 2), Step(8, 7),
    Step(9, 0.1, True), Step(10, 35), Step(11, 0.1, True), Step(12, 3), Step(13, 3), Step(14, 30),
    Step(15, 0.1, True), Step(17, 3), Step(18, 0.1, True), Step(19, 18), Step(20, 0.1, True), Step(21, 6),
    Step(22, 0.1, True), Step(16, 2, True), Step(23, 0.2, True), Step(24, 0.2, True), Step(26, 6),
    Step(27, 0.2, True), Step(28, 15), Step(29, 0.1, True), Step(30, 47), Step(31, 0.1, True), Step(32, 2),
    Step(33, 25), Step(34, 0.1, True), Step(35, 0.2, True), Step(36, 0.3, True), Step(37, 1), Step(38, 1, True),
    Step(39, 20), Step(40, 0.1, True), Step(41, 30), Step(42, 3), Step(43, 12), Step(44, 3), Step(45, 3), Step(25, 1, True),
]


def select(first: int | None = None, last: int | None = None, only: list[int] | None = None,
           reports_only: bool = False) -> list[Step]:
    steps = [s for s in ORDER if (first is None or s.number >= first) and (last is None or s.number <= last)]
    if only:
        unknown = set(only) - {s.number for s in ORDER}
        if unknown:
            raise ValueError(f"unknown step(s): {sorted(unknown)}")
        steps = [s for s in steps if s.number in set(only)]
    if reports_only:
        steps = [s for s in steps if s.report_only]
    return steps


def run(steps: list[Step], dry_run: bool = False) -> None:
    total = sum(s.minutes for s in steps)
    print(f"{len(steps)} step(s), typically about {total:.0f} min", flush=True)
    for i, s in enumerate(steps, 1):
        rel = s.script.relative_to(ROOT).as_posix()
        print(f"[{i}/{len(steps)}] {rel}", flush=True)
        if dry_run:
            continue
        start = time.time()
        result = subprocess.run([sys.executable, str(s.script)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"step {s.number:02d} failed (exit code {result.returncode}); later steps were not run")
        print(f"    done in {time.time() - start:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="first", type=int, help="first step number to run")
    ap.add_argument("--to", dest="last", type=int, help="last step number to run")
    ap.add_argument("--only", type=int, nargs="+", help="run only these step numbers")
    ap.add_argument("--reports-only", action="store_true", help="only steps that rebuild reports from saved results")
    ap.add_argument("--list", action="store_true", help="list the steps in run order and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the steps that would run")
    a = ap.parse_args(argv)
    steps = select(a.first, a.last, a.only, a.reports_only)
    if a.list:
        for s in steps:
            kind = "report" if s.report_only else ""
            print(f"{s.number:02d}  {s.script.name:<40} ~{s.minutes:g} min  {kind}")
        return
    run(steps, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
