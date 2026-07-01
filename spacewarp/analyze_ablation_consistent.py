#!/usr/bin/env python3
"""Ablation analysis with scoring CONSISTENT with check_benchmark_results.py.

The legacy analyze_ablation_study.py has its own, more-lenient matching (line
tolerance 50, no strict object check, no version routing, and a bug that counts
a line-mismatch as a true positive). This script instead REUSES the authoritative
scorer's functions, so every number here matches `check_benchmark_results.py`
exactly (strict object+line via matches_gt, multi-finding parse_verdicts,
per-CVE version routing via libdir_for_cve, CVE roll-up via rollup_cves).

It scores the two pipeline stages the current experiment-5 runs actually produce:

  * comprehensive : comprehensive_uaf_analysis_full_pipeline.txt   (stage-5 output)
  * verification  : final_verification_1.txt                        (stage-6)

so you can see the per-stage ablation (does final verification help vs. the raw
comprehensive verdict?) on the data you already have — no re-runs needed.

Usage:
  python3 analyze_ablation_consistent.py                       # output/, exp 5
  python3 analyze_ablation_consistent.py --output-dir output --experiment 5
  python3 analyze_ablation_consistent.py --codebase graphicsmagick
  python3 analyze_ablation_consistent.py --json
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime

import check_benchmark_results as C   # single source of truth for scoring

# Comprehensive-stage filenames, in the same precedence order read_verdict uses.
COMPREHENSIVE_FILES = [
    "comprehensive_uaf_analysis_full_pipeline.txt",
    "comprehensive_uaf_analysis_with_satisfiability.txt",
    "comprehensive_uaf_analysis_with_path_constraints.txt",
    "comprehensive_uaf_analysis_with_free_summary.txt",
    "comprehensive_uaf_analysis_baseline.txt",
]

STAGES = ["comprehensive", "verification"]


def _read_stage(out_dir, lib, fn, experiment, stage):
    """Raw verdict text for one (lib, fn) at a given pipeline stage, or ""."""
    base = os.path.join(out_dir, f"{lib}_all", f"experiment_{experiment}", fn)
    if stage == "verification":
        p = os.path.join(base, "final_verification_1.txt")
        return open(p, encoding="utf-8", errors="ignore").read() if os.path.exists(p) else ""
    for name in COMPREHENSIVE_FILES:
        p = os.path.join(base, name)
        if os.path.exists(p):
            return open(p, encoding="utf-8", errors="ignore").read()
    return ""


def _score_stage(gt, out_dir, experiment, stage, codebase_filter=None):
    """Per-function rows + per-CVE roll-up for one stage, scored with the
    authoritative classify()/matches_gt()/rollup_cves()."""
    rows = []
    seen = set()
    for cb_key, info in gt.get("codebases", {}).items():
        if codebase_filter and cb_key != codebase_filter:
            continue
        for cve in info.get("cves", []):
            cve_id = cve.get("cve", "")
            libdir = C.libdir_for_cve(cb_key, cve_id)
            fns = []
            for f in cve.get("functions", []):
                if f not in fns:
                    fns.append(f)
            for al in cve.get("additional_locations", []):
                f = al.get("function")
                if f and f not in fns:
                    fns.append(f)
            for fn in fns:
                key = (cb_key, fn, libdir)
                if key in seen:
                    continue
                seen.add(key)
                txt = _read_stage(out_dir, libdir, fn, experiment, stage)
                ffile = C._func_file_map(libdir).get(fn)
                fbody = C._func_body_map(libdir).get(fn)
                parsed = C.parse_verdict(txt)
                parsed["file"], parsed["_body"] = ffile, fbody
                findings = C.parse_verdicts(txt)
                for _f in findings:
                    _f["file"], _f["_body"] = ffile, fbody
                gt_entries = C.gt_entries_for(gt, cb_key, fn)
                if txt and "REASON: SKIPPED — no source body" in txt:
                    status = "NO-BODY"
                else:
                    status, _, _ = C.classify(parsed, gt_entries, findings)
                rows.append({"codebase": cb_key, "function": fn, "lib": libdir,
                             "status": status})
    cve_rows = C.rollup_cves(rows, gt, codebase_filter)
    return rows, cve_rows


def _recall(cve_rows):
    """(correct, analyzable, total) over per-CVE roll-up rows."""
    ct = Counter(r["status"] for r in cve_rows)
    total = len(cve_rows)
    analyzable = total - ct.get("MISSING", 0) - ct.get("NO-BODY", 0)
    return ct.get("CORRECT", 0), analyzable, total, ct


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--experiment", type=int, default=5)
    ap.add_argument("--config", default="ground_truth_config.json")
    ap.add_argument("--codebase", help="Filter to one GT codebase key")
    ap.add_argument("--results-dir", default="analysis_results",
                    help="Root dir for the styled summary + table, matching the legacy "
                         "ablation outputs (default: analysis_results)")
    ap.add_argument("--json", action="store_true", help="Machine-readable output")
    args = ap.parse_args()

    gt = json.load(open(args.config))
    staged = {s: _score_stage(gt, args.output_dir, args.experiment, s, args.codebase)
              for s in STAGES}

    if args.json:
        out = {}
        for s in STAGES:
            rows, cve_rows = staged[s]
            corr, anal, total, ct = _recall(cve_rows)
            out[s] = {"correct": corr, "analyzable": anal, "total": total,
                      "status_counts": dict(ct), "cves": cve_rows}
        print(json.dumps(out, indent=2))
        return

    # ---- per-codebase side-by-side recall (CVE-counted, consistent scoring) ----
    by_cb = {}
    for s in STAGES:
        _, cve_rows = staged[s]
        for r in cve_rows:
            by_cb.setdefault(r["codebase"], {}).setdefault(s, []).append(r["status"])

    # Build the report once; print to console AND write to analysis_results/.
    lines = []
    def emit(line=""):
        lines.append(line)

    BAR = "=" * 100
    emit(BAR)
    emit("CONSISTENT-SCORING ABLATION REPORT")
    emit("USE-AFTER-FREE DETECTION — comprehensive (stage 5) vs verification (stage 6)")
    emit(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    emit(BAR)
    emit("")
    emit("Scoring is IDENTICAL to check_benchmark_results.py (strict object+line, "
         "multi-finding, version-routed).")
    emit(f"Source: {args.output_dir}/  experiment_{args.experiment}")
    emit("")

    emit("PER-CODEBASE RECALL (correct / analyzable CVEs)")
    emit("-" * 52)
    emit(f"{'codebase':16s} {'comprehensive':>16s} {'verification':>16s}")
    emit(f"{'':16s} {'correct/anal':>16s} {'correct/anal':>16s}")
    emit("-" * 52)
    csv_rows = []
    for cb in sorted(by_cb):
        cells = []
        for s in STAGES:
            sts = by_cb[cb].get(s, [])
            ct = Counter(sts)
            anal = len(sts) - ct.get("MISSING", 0) - ct.get("NO-BODY", 0)
            cells.append((ct.get("CORRECT", 0), anal))
        emit(f"{cb:16s} {f'{cells[0][0]}/{cells[0][1]}':>16s} {f'{cells[1][0]}/{cells[1][1]}':>16s}")
        csv_rows.append({"codebase": cb,
                         "comprehensive_correct": cells[0][0], "comprehensive_analyzable": cells[0][1],
                         "verification_correct": cells[1][0], "verification_analyzable": cells[1][1]})
    emit("-" * 52)
    emit("")

    emit("OVERALL STATUS BREAKDOWN PER STAGE")
    emit("-" * 90)
    emit(f"{'stage':16s} {'CORRECT':>8s} {'W-OBJ':>6s} {'W-LINE':>7s} "
         f"{'MISSED':>7s} {'MISSING':>8s} {'NOBODY':>7s} {'recall (corr/anal)':>20s}")
    emit("-" * 90)
    for s in STAGES:
        _, cve_rows = staged[s]
        corr, anal, total, ct = _recall(cve_rows)
        pct = (100 * corr / anal) if anal else 0.0
        emit(f"{s:16s} {ct.get('CORRECT',0):>8d} {ct.get('WRONG-OBJ',0):>6d} "
             f"{ct.get('WRONG-LINE',0):>7d} {ct.get('MISSED',0):>7d} "
             f"{ct.get('MISSING',0):>8d} {ct.get('NO-BODY',0):>7d} "
             f"{f'{corr}/{anal} ({pct:.0f}%)':>20s}")
    emit("")

    # ---- which analyzable CVEs flip between stages (the ablation signal) ----
    comp = {(r["codebase"], r["cve"]): r["status"] for r in staged["comprehensive"][1]}
    veri = {(r["codebase"], r["cve"]): r["status"] for r in staged["verification"][1]}
    gained = [k for k in comp if comp[k] != "CORRECT" and veri.get(k) == "CORRECT"]
    lost = [k for k in comp if comp[k] == "CORRECT" and veri.get(k) != "CORRECT"]
    emit("VERIFICATION-STAGE EFFECT (vs comprehensive)")
    emit("-" * 52)
    if gained:
        emit(f"GAINED ({len(gained)}): " + ", ".join(f"{a}:{b}" for a, b in sorted(gained)))
    if lost:
        emit(f"LOST ({len(lost)}): " + ", ".join(f"{a}:{b}" for a, b in sorted(lost)))
    if not gained and not lost:
        emit("No CVE verdicts changed between comprehensive and verification.")

    report = "\n".join(lines) + "\n"
    print(report, end="")

    # ---- write into analysis_results/ in the legacy style ----
    results_dir = args.results_dir
    tables_dir = os.path.join(results_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "consistent_ablation_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write(report)
    csv_path = os.path.join(tables_dir, "consistent_ablation.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["codebase", "comprehensive_correct",
                           "comprehensive_analyzable", "verification_correct",
                           "verification_analyzable"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {csv_path}")


if __name__ == "__main__":
    main()
