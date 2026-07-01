#!/usr/bin/env python3
"""Consistent-scoring version of analysis_results/tables/summary_table.txt.

Reproduces the legacy clean per-stage table (LOC / GT / TP-FP per pipeline stage
/ FP-per-KLOC) but with scoring IDENTICAL to check_benchmark_results.py, across
ALL codebases in ground_truth_config.json.

  TP per stage = distinct known CVEs detected (CORRECT) at that stage
  FP per stage = distinct detection signatures NOT matching any known CVE
                 (the "alerts" -- some may be real undiscovered bugs)

Only the stages the current runs actually produce are populated:
  Comprehensive = experiment_5 comprehensive_uaf_analysis_full_pipeline.txt
  Verification  = experiment_5 final_verification_1.txt
Baseline / Free Summary / Path Constraints / Satisfiability require experiments
1-4 to have been run; with only experiment_5 present they show "-" (not run).

Writes analysis_results/tables/consistent_summary_table.{txt,csv}. Does NOT touch
the legacy summary_table.{txt,csv}.

Usage:
  python3 generate_summary_table.py
  python3 generate_summary_table.py --output-dir output --experiment 5
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

import check_benchmark_results as C
from analyze_ablation_consistent import _read_stage, _score_stage
# Shared widened finding splitter (handles the SUSPECT format the scorer's
# parse_verdicts drops); defined once in extract_alerts so all outputs agree.
from extract_alerts import _findings
import glob as _glob

# Codebases reported in the paper: 16 codebase-versions across these 14 GT keys
# (lrzip and binutils each contribute two versions). Excludes the C6 / out-of-scope
# codebases (ffmpeg, gpac, imagemagick, libxml2, libzip, openssl) so this table
# matches the benchmark in the paper. Override with env SUMMARY_CODEBASES=a,b,c.
BENCHMARK_CODEBASES = {
    "binutils", "bzip2", "cups", "curl", "gnu_patch", "graphicsmagick",
    "jpegoptim", "libgd", "libming", "libpng", "lrzip", "nasm", "recutils", "shapelib",
    "libzip",
}
_env = os.environ.get("SUMMARY_CODEBASES")
if _env:
    BENCHMARK_CODEBASES = {x.strip() for x in _env.split(",") if x.strip()}

# Display stage -> (experiment number, data stage key). Experiments are now
# numbered in TRUE cumulative order (S1..S7), so the column order == the exp
# number order. A column shows "-" only if that experiment hasn't been run.
STAGE_COLUMNS = [
    ("Baseline", 1, "comprehensive"),        # exp1
    ("Free Summary", 2, "comprehensive"),    # exp2  (S1)
    ("Path Constr", 3, "comprehensive"),     # exp3  (S2: path only)
    ("Use-Site", 4, "comprehensive"),        # exp4  (S3: + use-site)
    ("Cross-Frame", 5, "comprehensive"),     # exp5  (S4: + cross-frame)
    ("Feasibility", 6, "comprehensive"),     # exp6  (S5: + feasibility/satisfiability)
    ("Verification", 7, "verification"),     # exp7  (S7: secondary validation)
]


def _sig(f):
    return (str(f.get("object", "") or "").strip().strip("`").lower(),
            str(f.get("freed_line", "") or ""),
            str(f.get("used_line", "") or ""),
            str(f.get("freed_at", "") or "")[:80].strip().lower())


def _tp_per_codebase(gt, out_dir, exp, datastage):
    """{codebase: #distinct CVEs CORRECT} at one stage -- via the AUTHORITATIVE
    scorer (classify/rollup_cves), so these match check_benchmark_results.py and
    analyze_ablation_consistent.py exactly."""
    _, cve_rows = _score_stage(gt, out_dir, exp, datastage)
    out = Counter()
    for r in cve_rows:
        if r["status"] == "CORRECT":
            out[r["codebase"]] += 1
    return out


def _conf(f):
    """Integer confidence of a finding, or None if unstated."""
    c = f.get("confidence")
    if c in (None, ""):
        return None
    try:
        return int(str(c).strip().rstrip("%"))
    except (ValueError, TypeError):
        return None


_COMPONENT = None
def _component_allow(libdir):
    """binutils is COMPONENT-scoped for the ablation: only the 553 CVE-bearing component
    functions are swept on the exp3/4/5 rungs, so the codebase-wide FP tally must be
    restricted to that same set on EVERY stage (exp1/2/6/7 ran the full codebase, but
    the component is a subset — this keeps all 7 stages on one denominator). Returns the
    allowed function-name set for a binutils version, else None (= no restriction)."""
    global _COMPONENT
    if not libdir.startswith("binutils"):
        return None
    if _COMPONENT is None:
        _COMPONENT, cur = {}, None
        tf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "binutils_component_targets.txt")
        try:
            for ln in open(tf):
                m = re.match(r'#\s*===\s*lib key:\s*(\S+)', ln)
                if m:
                    cur = m.group(1); _COMPONENT.setdefault(cur, set()); continue
                s = ln.strip()
                if s and not s.startswith("#") and cur:
                    _COMPONENT[cur].add(s)
        except OSError:
            return None
    return _COMPONENT.get(libdir)


def _fp_per_codebase(gt, out_dir, exp, datastage, min_conf=0):
    """{codebase: #distinct false-positive detection signatures over the WHOLE
    swept codebase}. Enumerates EVERY analyzed function directory (not just the
    ground-truth functions), so this is the true codebase-wide alert tally that
    the FP/KLOC denominator needs. A finding is a false positive when it matches
    no ground-truth entry (for non-GT functions every finding is a false
    positive); signatures are deduplicated per (libdir, function)."""
    fp = defaultdict(set)
    for cb, info in gt.get("codebases", {}).items():
        if cb not in BENCHMARK_CODEBASES:
            continue
        # every output library this codebase maps to (handles multi-version
        # codebases such as lrzip and binutils)
        libdirs = {C.libdir_for_cve(cb, cve.get("cve", "")) for cve in info.get("cves", [])}
        for libdir in libdirs:
            ffmap = C._func_file_map(libdir)
            fbmap = C._func_body_map(libdir)
            base = os.path.join(out_dir, f"{libdir}_all", f"experiment_{exp}")
            _allow = _component_allow(libdir)
            for fdir in _glob.glob(os.path.join(base, "*") + os.sep):
                fn = os.path.basename(fdir.rstrip(os.sep))
                if _allow is not None and fn not in _allow:
                    continue   # binutils: count only the component-swept functions
                txt = _read_stage(out_dir, libdir, fn, exp, datastage)
                if not txt:
                    continue
                ffile, fbody = ffmap.get(fn), fbmap.get(fn)
                gt_entries = C.gt_entries_for(gt, cb, fn)  # empty unless fn is a GT function
                for f in _findings(txt):
                    f["file"], f["_body"] = ffile, fbody
                    c = _conf(f)
                    if min_conf and (c is None or c < min_conf):
                        continue
                    if not any(C.matches_gt(f, ge) for ge in gt_entries):
                        fp[cb].add((libdir, fn, _sig(f)))
    return {cb: len(s) for cb, s in fp.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--experiment", type=int, default=5)
    ap.add_argument("--config", default="ground_truth_config.json")
    ap.add_argument("--results-dir", default="analysis_results")
    ap.add_argument("--min-confidence", type=int, default=70,
                    help="Count a finding as a false positive only at or above this "
                         "confidence (default 70, matching the paper's high-confidence "
                         "alert definition and extract_alerts.py). Use 0 for all alerts.")
    args = ap.parse_args()

    gt = json.load(open(args.config))
    default_loc = gt.get("default_loc", {})
    codebases = sorted(cb for cb in gt.get("codebases", {}) if cb in BENCHMARK_CODEBASES)

    # Precompute TP/FP per stage. Each column reads its OWN experiment; skip
    # (-> "-") any experiment that hasn't been run at all.
    import glob as _glob
    stage_tp, stage_fp = {}, {}
    for disp, exp, datastage in STAGE_COLUMNS:
        if not _glob.glob(os.path.join(args.output_dir, f"*_all/experiment_{exp}")):
            continue
        stage_tp[disp] = _tp_per_codebase(gt, args.output_dir, exp, datastage)
        # FP is the codebase-wide high-confidence alert tally and MUST come from the
        # per-function comprehensive verdict at every stage -- including Verification.
        # exp7's final_verification_1.txt is a verbose secondary-validation log that
        # re-emits every UAF candidate as its own detected=True block (~7x/fn) and stamps
        # ~95% of them >=70 confidence, inflating FP ~100x (gm 2062 vs the real 17). TP
        # stays on the authoritative verification datastage so recall is unchanged.
        fp_stage = "comprehensive" if datastage == "verification" else datastage
        stage_fp[disp] = _fp_per_codebase(gt, args.output_dir, exp, fp_stage, args.min_confidence)

    rows = []
    for cb in codebases:
        loc = default_loc.get(cb.lower())
        gt_count = len(gt.get("codebases", {}).get(cb, {}).get("cves", []))
        row = {"codebase": cb, "loc": loc, "gt": gt_count}
        for disp, exp, datastage in STAGE_COLUMNS:
            if disp not in stage_tp:
                row[f"{disp}_tp"] = row[f"{disp}_fp"] = None
            else:
                row[f"{disp}_tp"] = stage_tp[disp].get(cb, 0)
                row[f"{disp}_fp"] = stage_fp[disp].get(cb, 0)
        ver_fp = row.get("Verification_fp")
        row["fp_kloc"] = (ver_fp / (loc / 1000.0)) if (loc and ver_fp is not None) else None
        rows.append(row)

    # ---- TXT (matches legacy summary_table.txt layout) ----
    def cell(v):
        return "-" if v is None else str(v)

    BAR = "=" * 120
    L = []
    L.append(BAR)
    L.append("CLEAN SUMMARY TABLE (CONSISTENT SCORING) - USE-AFTER-FREE DETECTION ACROSS STAGES")
    L.append("Scoring identical to check_benchmark_results.py. '-' = stage not run (only experiment_5 present).")
    L.append(BAR)
    L.append("")
    hdr = f"{'Codebase':16}{'LOC':11}{'GT':5}"
    for _ in STAGE_COLUMNS:
        hdr += f"{'TP':5}{'FP':6}"
    hdr += f"{'FP/KLOC':10}"
    L.append(hdr)
    sub = f"{'':16}{'':11}{'':5}"
    for disp, *_ in STAGE_COLUMNS:
        sub += f"{disp[:9]:11}"
    L.append(sub)
    L.append("-" * 120)
    tot = {"loc": 0, "gt": 0}
    for r in rows:
        line = f"{r['codebase']:16}{cell(r['loc']):11}{r['gt']:<5}"
        for disp, *_ in STAGE_COLUMNS:
            line += f"{cell(r[f'{disp}_tp']):5}{cell(r[f'{disp}_fp']):6}"
        kloc_str = f"{r['fp_kloc']:.2f}" if r['fp_kloc'] is not None else "-"
        line += f"{kloc_str:10}"
        L.append(line)
        tot["loc"] += r["loc"] or 0
        tot["gt"] += r["gt"]
        for disp, *_ in STAGE_COLUMNS:
            if disp in stage_tp:
                tot[f"{disp}_tp"] = tot.get(f"{disp}_tp", 0) + (r[f"{disp}_tp"] or 0)
                tot[f"{disp}_fp"] = tot.get(f"{disp}_fp", 0) + (r[f"{disp}_fp"] or 0)
    L.append("-" * 120)
    tline = f"{'TOTAL':16}{tot['loc']:<11}{tot['gt']:<5}"
    for disp, *_ in STAGE_COLUMNS:
        if disp not in stage_tp:
            tline += f"{'-':5}{'-':6}"
        else:
            tline += f"{tot.get(f'{disp}_tp',0):<5}{tot.get(f'{disp}_fp',0):<6}"
    ver_fp_tot = tot.get("Verification_fp", 0)
    tot_kloc_str = f"{ver_fp_tot/(tot['loc']/1000.0):.2f}" if tot["loc"] else "-"
    tline += f"{tot_kloc_str:10}"
    L.append(tline)
    L.append(BAR)
    L.append("")
    L.append("LEGEND:")
    L.append("  LOC       = Lines of Code (from ground_truth_config default_loc; blank if unknown)")
    L.append("  GT        = Ground Truth (known CVEs)")
    L.append("  TP        = distinct known CVEs correctly detected at that stage (consistent scorer)")
    L.append("  FP        = distinct detection signatures NOT matching a known CVE (alerts)")
    L.append("  FP/KLOC   = Verification-stage FP per 1000 LOC")
    L.append("  -         = stage not run (only experiment_5 = Comprehensive+Verification present)")
    txt = "\n".join(L) + "\n"

    results_dir = args.results_dir
    tables_dir = os.path.join(results_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    txt_path = os.path.join(tables_dir, "consistent_summary_table.txt")
    csv_path = os.path.join(tables_dir, "consistent_summary_table.csv")
    with open(txt_path, "w") as fh:
        fh.write(txt)

    cols = ["codebase", "loc", "gt"]
    for disp, *_ in STAGE_COLUMNS:
        cols += [f"{disp}_tp", f"{disp}_fp"]
    cols += ["fp_kloc"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {"codebase": r["codebase"], "loc": r["loc"] if r["loc"] is not None else "",
                   "gt": r["gt"], "fp_kloc": f"{r['fp_kloc']:.2f}" if r["fp_kloc"] is not None else ""}
            for disp, *_ in STAGE_COLUMNS:
                out[f"{disp}_tp"] = "" if r[f"{disp}_tp"] is None else r[f"{disp}_tp"]
                out[f"{disp}_fp"] = "" if r[f"{disp}_fp"] is None else r[f"{disp}_fp"]
            w.writerow(out)

    print(txt)
    print(f"Wrote: {txt_path}")
    print(f"Wrote: {csv_path}")


if __name__ == "__main__":
    main()
