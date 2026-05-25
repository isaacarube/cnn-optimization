"""Convert experiments.csv into the markdown table for the report's Appendix A.

Run after Step 3 (`final_project_experiments.ipynb`) finishes, with `experiments.csv`
in the same directory:

    python3 results_to_report.py

It prints:
  - A clean markdown table (suitable for Appendix A of `final_project_report.md`)
  - A short summary: number of experiments that beat the E0 anchor by more than the
    `IMPROVED_THRESHOLD_PP` (default 0.5 pp), and the list of "improved" vs
    "failed" experiments to put in Sections 3 and 4 of the report.

No external dependencies — pure stdlib.
"""

from __future__ import annotations

import csv
import os
import sys
from typing import Dict, List, Optional


CSV_PATH = "experiments.csv"
HW7_BASELINE_ACC = 65.37  # locked in from HW7_QF_MyNet.ipynb saved output
IMPROVED_THRESHOLD_PP = 0.5  # Δ > this counts as "improved"; reduce to 0.0 to count any positive Δ.


def load_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        sys.exit(f"error: {path} not found in {os.getcwd()}")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"error: {path} is empty")
    return rows


def find_anchor(rows: List[Dict[str, str]], prefer_name_contains: str = "E0") -> Optional[Dict[str, str]]:
    """Find the E0 anchor row (25-epoch HW7 baseline) by name prefix or substring."""
    for r in rows:
        name = r.get("name", "")
        if name.startswith("E0") or prefer_name_contains in name:
            return r
    return None


def as_float(s: Optional[str]) -> Optional[float]:
    if s in (None, ""):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(x: Optional[float], spec: str = "{:.2f}") -> str:
    return spec.format(x) if x is not None else "-"


def main() -> None:
    rows = load_rows(CSV_PATH)
    anchor = find_anchor(rows)
    anchor_acc = as_float(anchor["final_test_acc"]) if anchor else None

    if anchor is None:
        print("[warning] could not find an E0 anchor row; Δ column will be vs HW7 baseline 65.37 %.")
    else:
        print(f"[anchor] using row '{anchor['name']}' with final_test_acc = {anchor_acc:.2f} % as Δ-vs-E0 reference\n")

    interesting = [
        r for r in rows
        if r.get("name", "").startswith("E") or r.get("name", "") == "MyNetV2_final_50ep"
    ]

    interesting.sort(key=lambda r: (
        0 if r.get("name", "") == "MyNetV2_final_50ep" else 1,
        r.get("name", ""),
    ))

    print("| Experiment | Final test acc | Best test acc | Δ vs E0 (pp) | Δ vs HW7 baseline (pp) | Improved? | Notes |")
    print("|---|---:|---:|---:|---:|---|---|")

    improved: List[str] = []
    failed:   List[str] = []

    for r in interesting:
        name = r.get("name", "")
        final_acc = as_float(r.get("final_test_acc"))
        best_acc  = as_float(r.get("best_test_acc"))
        d_anchor  = (final_acc - anchor_acc)        if (final_acc is not None and anchor_acc is not None) else None
        d_hw7     = (final_acc - HW7_BASELINE_ACC)  if final_acc is not None else None
        notes     = r.get("notes", "").strip()

        flag = "-"
        if d_anchor is not None:
            if d_anchor > IMPROVED_THRESHOLD_PP:
                flag = "Y"
                improved.append(name)
            else:
                flag = "N"
                failed.append(name)
        elif final_acc is not None and final_acc > HW7_BASELINE_ACC + IMPROVED_THRESHOLD_PP:
            flag = "Y"
            improved.append(name)

        print(f"| {name} | {fmt(final_acc)} | {fmt(best_acc)} | "
              f"{fmt(d_anchor, '{:+.2f}')} | {fmt(d_hw7, '{:+.2f}')} | {flag} | {notes} |")

    print()
    print(f"HW7 baseline (50 ep, saved): {HW7_BASELINE_ACC:.2f} %")
    if anchor is not None:
        print(f"E0 anchor    (25 ep):        {anchor_acc:.2f} %")
    print(f"Threshold for 'improved':    Δ vs E0 > +{IMPROVED_THRESHOLD_PP:.2f} pp")
    print()
    print(f"Experiments that IMPROVED accuracy (-> Section 3 of the report): {len(improved)}")
    for n in improved:
        print(f"  - {n}")
    print()
    print(f"Experiments that did NOT improve accuracy (-> Section 4 of the report): {len(failed)}")
    for n in failed:
        print(f"  - {n}")

    if len(failed) < 10:
        print(f"\n[warning] only {len(failed)} failed/neutral attempts found; rubric requires >= 10 entries in Section 4.")
        print("           lower IMPROVED_THRESHOLD_PP, or migrate borderline E* rows back into Section 4 by hand.")
    else:
        print(f"\n[ok] {len(failed)} failed/neutral attempts -- rubric's 'at least 10' is satisfied.")


if __name__ == "__main__":
    main()
