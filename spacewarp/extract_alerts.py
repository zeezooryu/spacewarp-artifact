#!/usr/bin/env python3
"""Extract ALL detected UAFs that do NOT match known ground truth -- the
"alerts" (potential undiscovered true positives), with full detail.

This is the consistent-scoring replacement for analyze_ablation_study.py's
generate_false_positive_reports(): that one classified by FUNCTION NAME (any
detection inside a GT-target function = TP), which on GT-target-only runs hides
the extra UAFs the model flagged on OTHER objects/lines. Here every finding is
classified with the authoritative scorer (check_benchmark_results.matches_gt /
object_match), so "alert" means "detected UAF that is not the known CVE bug".

Classification per detected finding:
  TP                 - matches a known CVE (strict object+line via matches_gt)
  ALERT-known-object - object matches a CVE's freed_object but line/role is off
                       (most likely a mis-located KNOWN bug, not novel)
  ALERT-novel        - object does not match any CVE object in this function
                       (candidate UNDISCOVERED vulnerability -- review these)

Walks every function directory under output/<lib>_all/experiment_<N>/, reads both
the comprehensive (stage 5) and final_verification (stage 6) verdicts, parses ALL
findings (multi-finding parse_verdicts), dedups by signature across stages, and
writes a CSV plus a per-codebase text summary.

Usage:
  python3 extract_alerts.py                          # output/, exp 5 -> alerts.csv
  python3 extract_alerts.py --csv alerts.csv --txt-dir alert_reports
  python3 extract_alerts.py --codebase graphicsmagick
  python3 extract_alerts.py --include-tp            # also emit TP rows in the CSV
  python3 extract_alerts.py --min-confidence 70     # only findings >= 70%
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import check_benchmark_results as C

# Permissive finding splitter: like C.parse_verdicts but also matches the
# comprehensive/verification "Use-After-Free Detected (SUSPECT #N):" blocks that
# the scorer's parse_verdicts (which requires "Detected:" / "(Finding N of M)")
# silently drops. Fields + detected-state come from the authoritative
# C.parse_verdict; only ENUMERATION is widened so alerts aren't undercounted.
# Require a colon after "Detected" (optionally preceded by a parenthetical like
# "(SUSPECT #1)" or "(Finding 1 of 3)") so genuine detection HEADERS are matched
# but bare "Use-After-Free Detected" mentions in prose/rubric are not.
_DET_SPLIT = re.compile(
    r'(?=(?:Use[- ]After[- ]Free|Double[- ]Free)\s+Detected\s*(?:\([^)]*\))?\s*:)',
    re.IGNORECASE)
_DET_HEAD = re.compile(
    r'(?:Use[- ]After[- ]Free|Double[- ]Free)\s+Detected\s*(?:\([^)]*\))?\s*:',
    re.IGNORECASE)


def _findings(txt):
    if not txt:
        return []
    out = []
    for piece in _DET_SPLIT.split(txt):
        if not _DET_HEAD.match(piece):
            continue
        f = C.parse_verdict(piece)
        if f.get("detected") is True:
            out.append(f)
    return out

COMPREHENSIVE_FILES = [
    "comprehensive_uaf_analysis_full_pipeline.txt",
    "comprehensive_uaf_analysis_with_satisfiability.txt",
    "comprehensive_uaf_analysis_with_path_constraints.txt",
    "comprehensive_uaf_analysis_with_free_summary.txt",
    "comprehensive_uaf_analysis_baseline.txt",
]


def _comp_path(base):
    for n in COMPREHENSIVE_FILES:
        p = os.path.join(base, n)
        if os.path.exists(p):
            return p
    return None


def _sig(f):
    """Dedup signature for a finding (consistent with create_uaf_signature)."""
    return (
        str(f.get("object", "") or "").strip().strip("`").lower(),
        str(f.get("freed_line", "") or ""),
        str(f.get("used_line", "") or ""),
        str(f.get("freed_at", "") or "")[:80].strip().lower(),
    )


def _classify_finding(f, gt_entries):
    """TP / ALERT-known-object / ALERT-novel for one finding."""
    for gt in gt_entries:
        if C.matches_gt(f, gt):
            return "TP", gt.get("cve")
    for gt in gt_entries:
        if C.object_match(f.get("object"), gt.get("freed_object")) is True:
            return "ALERT-known-object", gt.get("cve")
    return "ALERT-novel", None


def _lib_to_codebase(gt):
    """Map every routed libdir back to its GT codebase key."""
    m = {}
    for cb_key, info in gt.get("codebases", {}).items():
        for cve in info.get("cves", []):
            m.setdefault(C.libdir_for_cve(cb_key, cve.get("cve", "")), cb_key)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--experiment", type=int, default=5)
    ap.add_argument("--config", default="ground_truth_config.json")
    ap.add_argument("--codebase", help="Filter to one GT codebase key")
    ap.add_argument("--results-dir", default="analysis_results",
                    help="Root dir for styled reports, matching the legacy ablation outputs "
                         "(default: analysis_results). Writes tables/alerts.csv + alert_reports/.")
    ap.add_argument("--include-tp", action="store_true",
                    help="Also include TP findings in the CSV (default: alerts only)")
    ap.add_argument("--min-confidence", type=int, default=0,
                    help="Drop findings whose confidence is below this (default: 0)")
    ap.add_argument("--alert-threshold", type=int, default=70,
                    help="Confidence cutoff for the high-confidence novel-alert table (default: 70)")
    args = ap.parse_args()

    gt = json.load(open(args.config))
    lib2cb = _lib_to_codebase(gt)

    rows = []
    # Walk every function dir that actually has output.
    for lib_all in sorted(os.listdir(args.output_dir)):
        if not lib_all.endswith("_all"):
            continue
        lib = lib_all[:-4]
        cb_key = lib2cb.get(lib, lib)
        if args.codebase and cb_key != args.codebase:
            continue
        exp_dir = os.path.join(args.output_dir, lib_all, f"experiment_{args.experiment}")
        if not os.path.isdir(exp_dir):
            continue
        ffile_map = C._func_file_map(lib)
        fbody_map = C._func_body_map(lib)
        for fn in sorted(os.listdir(exp_dir)):
            base = os.path.join(exp_dir, fn)
            if not os.path.isdir(base):
                continue
            gt_entries = C.gt_entries_for(gt, cb_key, fn)
            ffile = ffile_map.get(fn)
            fbody = fbody_map.get(fn)

            # Collect findings from both stages, tag which stage(s) produced each.
            per_sig = {}
            stage_files = {"verification": os.path.join(base, "final_verification_1.txt"),
                           "comprehensive": _comp_path(base)}
            for stage, path in stage_files.items():
                if not path or not os.path.exists(path):
                    continue
                txt = open(path, encoding="utf-8", errors="ignore").read()
                for f in _findings(txt):
                    f["file"], f["_body"] = ffile, fbody
                    s = _sig(f)
                    if s not in per_sig:
                        per_sig[s] = {"finding": f, "stages": set()}
                    per_sig[s]["stages"].add(stage)
                    # keep the finding with a confidence if one stage has it
                    if f.get("confidence") and not per_sig[s]["finding"].get("confidence"):
                        per_sig[s]["finding"] = f

            for s, rec in per_sig.items():
                f = rec["finding"]
                cls, cve = _classify_finding(f, gt_entries)
                _c = f.get("confidence")
                conf = int(_c) if str(_c).strip().isdigit() else None
                if conf is not None and conf < args.min_confidence:
                    continue
                rows.append({
                    "codebase": cb_key,
                    "lib": lib,
                    "function": fn,
                    "file": ffile or "",
                    "stages": "+".join(sorted(rec["stages"])),
                    "classification": cls,
                    "is_gt_target_fn": bool(gt_entries),
                    "object": (f.get("object") or "").strip("` "),
                    "freed_at": (f.get("freed_at") or "").strip("` "),
                    "freed_line": f.get("freed_line") if f.get("freed_line") is not None else "",
                    "used_at": (f.get("used_at") or "").strip("` "),
                    "used_line": f.get("used_line") if f.get("used_line") is not None else "",
                    "confidence": conf if conf is not None else "",
                    "matched_cve": cve or "",
                })

    # Sort: alerts first, then by confidence desc, then codebase/function.
    order = {"ALERT-novel": 0, "ALERT-known-object": 1, "TP": 2}
    rows.sort(key=lambda r: (order.get(r["classification"], 9),
                             -(r["confidence"] if isinstance(r["confidence"], int) else -1),
                             r["codebase"], r["function"]))

    out_rows = rows if args.include_tp else [r for r in rows if r["classification"] != "TP"]

    cols = ["codebase", "lib", "function", "file", "stages", "classification",
            "is_gt_target_fn", "object", "freed_at", "freed_line", "used_at",
            "used_line", "confidence", "matched_cve"]

    # ---- Write into analysis_results/ in the legacy ablation-output style ----
    results_dir = args.results_dir
    tables_dir = os.path.join(results_dir, "tables")
    alert_dir = os.path.join(results_dir, "alert_reports")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(alert_dir, exist_ok=True)

    csv_path = os.path.join(tables_dir, "alerts.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    by_cb = defaultdict(list)        # alerts only (out_rows)
    for r in out_rows:
        by_cb[r["codebase"]].append(r)
    all_by_cb = defaultdict(list)    # all findings incl. TP (for stats)
    for r in rows:
        all_by_cb[r["codebase"]].append(r)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    BAR = "=" * 120

    def _cb_counts(cb):
        cb_all = all_by_cb.get(cb, [])
        cb_al = by_cb.get(cb, [])
        n_tp = sum(1 for r in cb_all if r["classification"] == "TP")
        n_nov = sum(1 for r in cb_al if r["classification"] == "ALERT-novel")
        n_kno = sum(1 for r in cb_al if r["classification"] == "ALERT-known-object")
        n_hi = sum(1 for r in cb_al if r["classification"] == "ALERT-novel"
                   and isinstance(r["confidence"], int) and r["confidence"] >= args.alert_threshold)
        return cb_all, cb_al, n_tp, n_nov, n_kno, n_hi

    # Per-codebase styled report (mirrors false_positive_reports/*.txt).
    for cb in sorted(all_by_cb):
        gtcb = gt.get("codebases", {}).get(cb, {})
        cves = gtcb.get("cves", [])
        vfns = sorted({f for c in cves for f in c.get("functions", [])})
        cb_all, cb_al, n_tp, n_nov, n_kno, _ = _cb_counts(cb)
        with open(os.path.join(alert_dir, f"{cb}_alerts.txt"), "w") as fh:
            fh.write(BAR + "\n")
            fh.write("ALERT ANALYSIS REPORT (consistent scoring vs check_benchmark_results.py)\n")
            fh.write(f"CODEBASE: {cb.upper()}\n")
            fh.write(f"Generated: {ts}\n")
            fh.write(BAR + "\n\n")

            fh.write(BAR + "\nSECTION 1: ALERT DEFINITION AND METHODOLOGY\n" + BAR + "\n\n")
            fh.write("DATA SOURCE: experiment_5 (comprehensive stage-5 + final_verification stage-6)\n")
            fh.write("Scoring is IDENTICAL to check_benchmark_results.py (strict object+line, "
                     "multi-finding, version-routed).\n\n")
            fh.write("An ALERT is a detected Use-After-Free that does NOT match a known CVE:\n")
            fh.write("  TP                 - matches a known CVE (NOT an alert)\n")
            fh.write("  ALERT-known-object - object matches a CVE's freed_object but line/role off "
                     "(likely mis-located known bug)\n")
            fh.write("  ALERT-novel        - different object -> CANDIDATE UNDISCOVERED vulnerability "
                     "(review these first)\n\n")
            fh.write("NOTE: an alert may be a REAL undiscovered vulnerability or a false positive; "
                     "manual review recommended, prioritize high confidence.\n\n")

            fh.write(BAR + "\nSECTION 2: GROUND TRUTH SUMMARY\n" + BAR + "\n\n")
            fh.write(f"Known CVEs: {len(cves)}\n")
            fh.write(f"Vulnerable functions: {vfns}\n\n")

            fh.write(BAR + "\nSECTION 3: ALERT STATISTICS\n" + BAR + "\n\n")
            fh.write(f"Total detections (this codebase):     {len(cb_all)}\n")
            fh.write(f"  - TP (match a known CVE):           {n_tp}\n")
            fh.write(f"  - ALERT-novel:                      {n_nov}\n")
            fh.write(f"  - ALERT-known-object:               {n_kno}\n\n")

            fh.write(BAR + "\nSECTION 4: ALERT DETECTIONS (full detail)\n" + BAR + "\n\n")
            if not cb_al:
                fh.write("(no alerts for this codebase)\n")
            for i, r in enumerate(cb_al, 1):
                fh.write(f"ALERT #{i}  [{r['classification']}]\n")
                fh.write(f"  Function:    {r['function']}\n")
                fh.write(f"  File:        {r['file']}\n")
                fh.write(f"  Stage:       {r['stages']}\n")
                fh.write(f"  Object:      {r['object']}\n")
                fh.write(f"  Freed At:    {r['freed_at']}\n")
                fh.write(f"  Freed Line:  {r['freed_line']}\n")
                fh.write(f"  Used At:     {r['used_at']}\n")
                fh.write(f"  Used Line:   {r['used_line']}\n")
                fh.write(f"  Confidence:  {r['confidence']}\n\n")

    # Aggregate summary (mirrors false_positive_summary.txt).
    BAR100 = "=" * 100
    with open(os.path.join(alert_dir, "alerts_summary.txt"), "w") as fh:
        fh.write(BAR100 + "\nALERT SUMMARY ACROSS ALL CODEBASES (consistent scoring)\n")
        fh.write(f"Generated: {ts}\n" + BAR100 + "\n\n")
        fh.write("An ALERT = detected UAF NOT matching a known CVE (strict scorer, identical to "
                 "check_benchmark_results.py).\nSome alerts may be REAL undiscovered vulnerabilities.\n\n")
        fh.write("SUMMARY BY CODEBASE:\n" + "-" * 90 + "\n")
        fh.write(f"{'Codebase':16}{'GT CVEs':9}{'TP':6}{'Novel':8}{'KnownObj':10}{'Hi-Conf Novel':14}\n")
        fh.write("-" * 90 + "\n")
        tot = [0, 0, 0, 0, 0]
        for cb in sorted(all_by_cb):
            ncve = len(gt.get("codebases", {}).get(cb, {}).get("cves", []))
            _, _, n_tp, n_nov, n_kno, n_hi = _cb_counts(cb)
            for k, v in zip(range(5), (ncve, n_tp, n_nov, n_kno, n_hi)):
                tot[k] += v
            fh.write(f"{cb:16}{ncve:<9}{n_tp:<6}{n_nov:<8}{n_kno:<10}{n_hi:<14}\n")
        fh.write("-" * 90 + "\n")
        fh.write(f"{'TOTAL':16}{tot[0]:<9}{tot[1]:<6}{tot[2]:<8}{tot[3]:<10}{tot[4]:<14}\n\n")
        fh.write("COLUMN DEFINITIONS:\n")
        fh.write("  GT CVEs       = known CVEs for the codebase\n")
        fh.write("  TP            = detections matching a known CVE\n")
        fh.write("  Novel         = ALERT-novel (different object; candidate undiscovered bug)\n")
        fh.write("  KnownObj      = ALERT-known-object (known CVE object, off line/role)\n")
        fh.write(f"  Hi-Conf Novel = ALERT-novel with confidence >= {args.alert_threshold}%\n")

    # Console summary.
    ct = Counter(r["classification"] for r in rows)
    print(f"Scanned output={args.output_dir} experiment={args.experiment}")
    print(f"Total detected findings: {len(rows)}  "
          f"(TP={ct.get('TP',0)}, ALERT-known-object={ct.get('ALERT-known-object',0)}, "
          f"ALERT-novel={ct.get('ALERT-novel',0)})")
    print(f"Wrote {len(out_rows)} alert rows -> {csv_path}")
    print(f"Per-codebase reports + summary -> {alert_dir}/")
    print("\nAlerts per codebase (novel / known-object):")
    cbset = sorted({r['codebase'] for r in rows})
    for cb in cbset:
        nov = sum(1 for r in rows if r['codebase']==cb and r['classification']=='ALERT-novel')
        kno = sum(1 for r in rows if r['codebase']==cb and r['classification']=='ALERT-known-object')
        if nov or kno:
            print(f"  {cb:16s} novel={nov:<4d} known-object={kno}")
    # ---- High-confidence NOVEL alerts table (the prime review candidates) ----
    def _clip(s, n):
        s = str(s or "")
        return s if len(s) <= n else s[: n - 1] + "…"

    novel_hi = [r for r in out_rows
                if r["classification"] == "ALERT-novel"
                and isinstance(r["confidence"], int)
                and r["confidence"] >= args.alert_threshold]
    novel_hi.sort(key=lambda r: (-r["confidence"], r["codebase"], r["function"]))

    print(f"\n{'='*118}")
    print(f"HIGH-CONFIDENCE NOVEL ALERTS  (ALERT-novel, confidence >= {args.alert_threshold}%)  "
          f"-- candidate undiscovered UAFs, manual review recommended")
    print(f"{'='*118}")
    if not novel_hi:
        print(f"(none at >= {args.alert_threshold}%)")
    else:
        print(f"{'conf':>4}  {'codebase':14}  {'function':22}  {'object':18}  "
              f"{'freed_at (line)':30}  {'used_at (line)':30}")
        print("-" * 118)
        for r in novel_hi:
            freed = _clip(f"{r['freed_at']} ({r['freed_line']})", 30)
            used = _clip(f"{r['used_at']} ({r['used_line']})", 30)
            print(f"{r['confidence']:>4}  {_clip(r['codebase'],14):14}  "
                  f"{_clip(r['function'],22):22}  {_clip(r['object'],18):18}  "
                  f"{freed:30}  {used:30}")
        print("-" * 118)
        print(f"{len(novel_hi)} high-confidence novel alert(s). Full detail (all fields) in {csv_path} "
              f"and {alert_dir}/.")


if __name__ == "__main__":
    main()
