#!/usr/bin/env python3
"""Single canonical data-verification & scoring pipeline for the SpaceWarp paper.

Produces every reported number from ONE run, scored against the exact 30-CVE
benchmark (benchmark30), reusing the authoritative scorer (check_benchmark_results)
so nothing diverges. Emits analysis_results/verified_numbers.json (+ .csv) with
per-number provenance and status in {final, partial-pending-sweep, pending}.

Fixes the four integrity defects:
  1. GT-scope     -> score only benchmark30.MEMBER_KEYS (gm 2/2, not 2/4).
  2. FP source    -> ONE FP definition; alerts.csv + the summary FP are views of it.
  3. stage->exp   -> per-libdir OLD/NEW numbering detector (no hard-coded mapping).
  4. completeness -> FP/KLOC only for full-swept libdirs; rest marked pending.

Runnable now on a partial sweep; re-runnable unchanged once the full sweep +
exp3/exp4 + renumber land (per-libdir detector flips pending -> final).

    python3 verify_numbers.py --output-dir output_sweep
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import check_benchmark_results as C
from analyze_ablation_consistent import _read_stage
from extract_alerts import _findings, _sig, _classify_finding
import benchmark30 as B

HERE = os.path.dirname(os.path.abspath(__file__))

# binutils is COMPONENT-scoped for the ablation (553 CVE-bearing fns: 197 demangler +
# 356 readelf). benchmark30 carries its FULL-codebase loc/nfunc; override with the
# component values so the component-restricted alert count (enumerate_findings, below)
# and the FP/KLOC denominator stay consistent -- matching generate_summary_table's
# _component_allow and the paper's component framing.
B.LIBDIR_LOC["binutils_2.27"],   B.LIBDIR_NFUNC["binutils_2.27"]   = 10141, 197
B.LIBDIR_LOC["binutils_2.31.1"], B.LIBDIR_NFUNC["binutils_2.31.1"] = 28383, 356

# Semantic 7-stage pipeline. datastage = which verdict file to read.
STAGES = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
STAGE_LABEL = {
    "S1": "Baseline", "S2": "Free Summary", "S3": "Path Constraints",
    "S4": "Use-Site", "S5": "Cross-Frame", "S6": "Feasibility/Comprehensive",
    "S7": "Secondary Validation",
}
STAGE_DATASTAGE = {s: ("verification" if s == "S7" else "comprehensive") for s in STAGES}

# OLD on-disk numbering (output_sweep today): exp 3=cross-frame(S5), 4=feasibility(S6),
# 5=verification(S7); S3/S4 (path-only, use-site) do not exist yet. NEW (after the
# remote runs exp3/exp4 and renumber_ablation_dirs.sh) is the natural 1:1.
STAGE_TO_EXP = {
    "OLD": {"S1": 1, "S2": 2, "S5": 3, "S6": 4, "S7": 5},
    "NEW": {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5, "S6": 6, "S7": 7},
}

CONF_THRESHOLDS = [0, 50, 70]
# Documented headline threshold. 70 is the recall-preserving operating point:
# full-codebase recall stays 28/28 at conf>=70 while FP density is minimized
# (raising it further begins dropping true positives, which cluster at ~70).
# Alerts without a parsed confidence are retained (disclosed policy).
FP_OPERATING_POINT = 70


# --------------------------------------------------------------------------- #
# numbering detection
# --------------------------------------------------------------------------- #
def _experiments_present(out_dir, libdir):
    base = os.path.join(out_dir, f"{libdir}_all")
    if not os.path.isdir(base):
        return set()
    out = set()
    for d in os.listdir(base):
        if d.startswith("experiment_") and d[len("experiment_"):].isdigit():
            out.add(int(d[len("experiment_"):]))
    return out


def numbering_for(out_dir, libdir):
    exps = _experiments_present(out_dir, libdir)
    return "NEW" if any(e >= 6 for e in exps) else "OLD"


def exp_for(out_dir, libdir, stage):
    """Resolve semantic stage -> on-disk experiment number for this libdir, or
    None if that stage's dir does not exist here yet."""
    scheme = numbering_for(out_dir, libdir)
    exp = STAGE_TO_EXP[scheme].get(stage)
    if exp is None:
        return None
    if exp not in _experiments_present(out_dir, libdir):
        return None
    return exp


def _conf_ok(f, thr):
    """Keep a finding at threshold thr. Unscored findings (no parsed confidence)
    are kept (conservative; matches extract_alerts' min-confidence semantics)."""
    if thr <= 0:
        return True
    c = f.get("confidence")
    c = int(c) if str(c).strip().isdigit() else None
    return c is None or c >= thr


# --------------------------------------------------------------------------- #
# recall over the 30 (fix #1), per-libdir exp resolution, confidence-gated
# --------------------------------------------------------------------------- #
def score_recall(gt, out_dir, stage, conf=0):
    """Return {(cb_key, cve): status} over benchmark30.MEMBER_KEYS for one
    semantic stage, with findings gated at confidence `conf`."""
    datastage = STAGE_DATASTAGE[stage]
    rows = []
    seen = set()
    for cb_key, info in gt.get("codebases", {}).items():
        for cve in info.get("cves", []):
            cve_id = cve.get("cve", "")
            if (cb_key, cve_id) not in B.MEMBER_KEYS:
                continue
            libdir = C.libdir_for_cve(cb_key, cve_id)
            exp = exp_for(out_dir, libdir, stage)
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
                txt = _read_stage(out_dir, libdir, fn, exp, datastage) if exp else ""
                ffile = C._func_file_map(libdir).get(fn)
                fbody = C._func_body_map(libdir).get(fn)
                parsed = C.parse_verdict(txt)
                parsed["file"], parsed["_body"] = ffile, fbody
                findings = [f for f in C.parse_verdicts(txt) if _conf_ok(f, conf)]
                for _f in findings:
                    _f["file"], _f["_body"] = ffile, fbody
                gt_entries = C.gt_entries_for(gt, cb_key, fn)
                if txt and "REASON: SKIPPED — no source body" in txt:
                    status = "NO-BODY"
                else:
                    status, _, _ = C.classify(parsed, gt_entries, findings)
                rows.append({"codebase": cb_key, "function": fn, "lib": libdir,
                             "status": status})
    cve_rows = C.rollup_cves(rows, gt)
    return {(r["codebase"], r["cve"]): r["status"]
            for r in cve_rows if (r["codebase"], r["cve"]) in B.MEMBER_KEYS}


def _recall_counts(status_map, key_set):
    sts = [status_map[k] for k in key_set if k in status_map]
    ct = Counter(sts)
    analyzable = len(sts) - ct.get("MISSING", 0) - ct.get("NO-BODY", 0)
    return ct.get("CORRECT", 0), analyzable, ct


# --------------------------------------------------------------------------- #
# FP enumeration — ONE definition (fix #2)
# --------------------------------------------------------------------------- #
def _root_ident(obj):
    """Leading root identifier of an object expression (curl/`con->http` -> con)."""
    s = str(obj or "").strip().strip("`").lower()
    s = s.split("->", 1)[0].split(".", 1)[0].split("[", 1)[0]
    import re
    m = re.search(r"[a-z_]\w*", s)
    return m.group(0) if m else s


_COMPONENT_VN = None
def _component_allow(libdir):
    """binutils is component-scoped for the ablation: restrict its codebase-wide alert
    tally to the 553 CVE-bearing component functions (same set + rationale as
    generate_summary_table._component_allow). Returns the allowed name set for a
    binutils version, else None (no restriction)."""
    import re
    global _COMPONENT_VN
    if not libdir.startswith("binutils"):
        return None
    if _COMPONENT_VN is None:
        _COMPONENT_VN, cur = {}, None
        tf = os.path.join(HERE, "binutils_component_targets.txt")
        try:
            for ln in open(tf):
                m = re.match(r'#\s*===\s*lib key:\s*(\S+)', ln)
                if m:
                    cur = m.group(1); _COMPONENT_VN.setdefault(cur, set()); continue
                s = ln.strip()
                if s and not s.startswith("#") and cur:
                    _COMPONENT_VN[cur].add(s)
        except OSError:
            return None
    return _COMPONENT_VN.get(libdir)


def enumerate_findings(gt, out_dir, stage, unit="primary"):
    """Detected findings (TP + ALERT) at one semantic stage, per function dir.

    unit="primary" (default, the FP-relevant unit): ONE row per function = its
    FINAL verdict (parse_verdict). This is what a practitioner actually reviews
    ("did the pipeline flag this function"), and avoids over-counting the many
    intermediate "SURFACED CONFIRMED FINDINGS" blocks the verification file
    aggregates. unit="all": every Detected block (the raw finding catalog).

    Each row carries `wellformed` (object + free line + use line all present) and
    `temporal_ok` (free line <= use line + slop) so fp_counts can require a
    localizable, logically-valid free->use pair."""
    datastage = STAGE_DATASTAGE[stage]
    lib2cb = {}
    for cb_key, info in gt.get("codebases", {}).items():
        for cve in info.get("cves", []):
            lib2cb.setdefault(C.libdir_for_cve(cb_key, cve.get("cve", "")), cb_key)

    rows = []
    for lib_all in sorted(os.listdir(out_dir)):
        if not lib_all.endswith("_all"):
            continue
        libdir = lib_all[:-4]
        cb_key = lib2cb.get(libdir, libdir)
        exp = exp_for(out_dir, libdir, stage)
        if exp is None:
            continue
        exp_dir = os.path.join(out_dir, lib_all, f"experiment_{exp}")
        if not os.path.isdir(exp_dir):
            continue
        ffile_map = C._func_file_map(libdir)
        fbody_map = C._func_body_map(libdir)
        _allow = _component_allow(libdir)
        for fn in sorted(os.listdir(exp_dir)):
            base = os.path.join(exp_dir, fn)
            if not os.path.isdir(base):
                continue
            if _allow is not None and fn not in _allow:
                continue   # binutils: count only the 553-component functions
            gt_entries = C.gt_entries_for(gt, cb_key, fn)
            ffile, fbody = ffile_map.get(fn), fbody_map.get(fn)
            # resolve the datastage's verdict file for this function
            if datastage == "verification":
                path = os.path.join(base, "final_verification_1.txt")
            else:
                path = None
                for n in ("comprehensive_uaf_analysis_full_pipeline.txt",
                          "comprehensive_uaf_analysis_with_satisfiability.txt",
                          "comprehensive_uaf_analysis_with_path_constraints.txt",
                          "comprehensive_uaf_analysis_with_free_summary.txt",
                          "comprehensive_uaf_analysis_baseline.txt"):
                    p = os.path.join(base, n)
                    if os.path.exists(p):
                        path = p
                        break
            if not path or not os.path.exists(path):
                continue
            txt = open(path, encoding="utf-8", errors="ignore").read()
            if unit == "primary":
                p = C.parse_verdict(txt)
                if p.get("detected") is not True:
                    continue
                p["file"], p["_body"] = ffile, fbody
                findings = [p]
            else:
                seen = set()
                findings = []
                for f in _findings(txt):
                    f["file"], f["_body"] = ffile, fbody
                    s = _sig(f)
                    if s in seen:
                        continue
                    seen.add(s)
                    findings.append(f)
            for f in findings:
                cls, cve = _classify_finding(f, gt_entries)
                _c = f.get("confidence")
                conf = int(_c) if str(_c).strip().isdigit() else None
                fl, ul = f.get("freed_line"), f.get("used_line")
                obj = (f.get("object") or "").strip("` ")
                wellformed = bool(obj) and fl is not None and ul is not None
                temporal_ok = wellformed and fl <= ul + 5
                rows.append({
                    "codebase": cb_key, "lib": libdir, "function": fn,
                    "file": ffile or "", "stages": datastage,
                    "classification": cls, "is_gt_target_fn": bool(gt_entries),
                    "object": obj,
                    "freed_at": (f.get("freed_at") or "").strip("` "),
                    "freed_line": fl,
                    "used_at": (f.get("used_at") or "").strip("` "),
                    "used_line": ul,
                    "confidence": conf,
                    "matched_cve": cve or "",
                    "wellformed": wellformed, "temporal_ok": temporal_ok,
                    "fp_key_instance": (libdir, fn, _root_ident(obj), fl, ul),
                    "fp_key_rollup": (libdir, _root_ident(obj), fl, ul),
                })
    return rows


def _conf_num(r):
    c = r.get("confidence")
    return c if isinstance(c, int) else None


def _collapse(rows, keyfield):
    """Collapse rows to one representative per dedup key: the highest-confidence
    row (None treated as lowest). Stable, so views built on it agree exactly."""
    best = {}
    for r in rows:
        k = r[keyfield]
        cur = best.get(k)
        if cur is None or (_conf_num(r) or -1) > (_conf_num(cur) or -1):
            best[k] = r
    return best


def _passes(r, conf):
    c = _conf_num(r)
    return conf <= 0 or c is None or c >= conf


def fp_counts(rows, conf, require_wellformed=True):
    """Deduped FP counts at instance and rollup keys, overall and per libdir.
    Collapse-then-filter: dedup to a max-confidence representative, then apply the
    confidence gate, so the count is well-defined and reproducible across views.

    require_wellformed (default True): a FP must localize a free line AND a use
    line in valid temporal order (definition D) -- a malformed detection that
    cites no lines, or "use before free", is not an actionable alert."""
    fp = [r for r in rows if r["classification"] != "TP"]
    if require_wellformed:
        fp = [r for r in fp if r.get("temporal_ok")]
    inst = _collapse(fp, "fp_key_instance")
    roll = _collapse(fp, "fp_key_rollup")
    per_lib_inst, per_lib_roll = defaultdict(set), defaultdict(set)
    for k, r in inst.items():
        if _passes(r, conf):
            per_lib_inst[r["lib"]].add(k)
    for k, r in roll.items():
        if _passes(r, conf):
            per_lib_roll[r["lib"]].add(k)
    return {
        "instance_total": sum(1 for r in inst.values() if _passes(r, conf)),
        "rollup_total": sum(1 for r in roll.values() if _passes(r, conf)),
        "per_lib_instance": {k: len(v) for k, v in per_lib_inst.items()},
        "per_lib_rollup": {k: len(v) for k, v in per_lib_roll.items()},
        "representatives": [r for r in inst.values() if _passes(r, conf)],
    }


# --------------------------------------------------------------------------- #
# completeness (fix #4)
# --------------------------------------------------------------------------- #
def completeness(out_dir, libdir, stage="S7"):
    exp = exp_for(out_dir, libdir, stage)
    nfunc = B.LIBDIR_NFUNC.get(libdir)
    if exp is None:
        return {"experiment": None, "swept": 0, "nfunc": nfunc, "ratio": 0.0, "mode": "absent"}
    exp_dir = os.path.join(out_dir, f"{libdir}_all", f"experiment_{exp}")
    swept = len(glob.glob(os.path.join(exp_dir, "*", "final_verification_1.txt"))) or \
        sum(1 for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d)))
    ratio = (swept / nfunc) if nfunc else 0.0
    return {"experiment": exp, "swept": swept, "nfunc": nfunc,
            "ratio": round(ratio, 4), "mode": "full" if ratio >= 0.8 else "target"}


# --------------------------------------------------------------------------- #
# baselines (agents / web): detection over the 30, parsed with the same parser
# --------------------------------------------------------------------------- #
def parse_prompt_blocks(path):
    """{seq:int -> output_text} from a baseline *_result.txt (Prompt NN ... Output:)."""
    if not os.path.exists(path):
        return {}
    txt = open(path, encoding="utf-8", errors="ignore").read()
    import re
    blocks = {}
    parts = re.split(r"(?im)^[-\s]*Prompt\s+(\d+)\s*$", txt)
    # parts = [pre, seq1, body1, seq2, body2, ...]
    for i in range(1, len(parts) - 1, 2):
        seq = int(parts[i])
        body = parts[i + 1]
        m = re.search(r"(?is)Output:\s*(.*)", body)
        blocks[seq] = (m.group(1) if m else body).strip()
    return blocks


def baseline_recall(path):
    """(#detected over the 30 member seqs, list of detected seqs)."""
    blocks = parse_prompt_blocks(path)
    hits = []
    for seq, cve in B.SEQ_TO_CVE.items():
        out = blocks.get(seq, "")
        if C.parse_verdict(out).get("detected") is True:
            hits.append(seq)
    return len(hits), sorted(hits), len(B.SEQ_TO_CVE)


def baseline_fp(path):
    """#safe functions wrongly flagged as vulnerable, out of the FP-set blocks."""
    blocks = parse_prompt_blocks(path)
    flagged = [s for s, out in blocks.items() if C.parse_verdict(out).get("detected") is True]
    return len(flagged), len(blocks)


# --------------------------------------------------------------------------- #
# assemble verified-numbers
# --------------------------------------------------------------------------- #
def build(out_dir, config):
    gt = json.load(open(config))
    assert B.self_check() == "ok"

    members = B.membership()
    libdirs = sorted({m["libdir"] for m in members})
    comp = {ld: completeness(out_dir, ld, "S7") for ld in libdirs}
    full_libdirs = {ld for ld, c in comp.items() if c["mode"] == "full"}

    numbers = []

    def add(id, label, value, status, prov, **extra):
        row = {"id": id, "label": label, "value": value, "status": status,
               "provenance": prov}
        row.update(extra)
        numbers.append(row)

    # ---- recall over the 30, at each threshold, verification stage ----
    recall_detail = {}
    for thr in CONF_THRESHOLDS:
        sm = score_recall(gt, out_dir, "S7", conf=thr)
        recall_detail[thr] = sm
        c_all, a_all, _ = _recall_counts(sm, B.MEMBER_KEYS)
        c_full, a_full, _ = _recall_counts(sm, B.FULL_KEYS)
        c_ho, a_ho, _ = _recall_counts(sm, B.HELD_OUT_KEYS)
        st = "partial-pending-sweep"  # recall is robust (seeded fn runs) but sweep not 16/16 yet
        prov = {"scorer": "check_benchmark_results.classify/matches_gt/rollup_cves",
                "membership": "benchmark30.MEMBER_KEYS", "stage": "S7",
                "threshold": thr, "line_tolerance": C.LINE_TOLERANCE,
                "inputs": f"{out_dir}/<libdir>_all/experiment_<S7>/<fn>/final_verification_1.txt"}
        add(f"recall_combined@{thr}", f"Detection recall over 30-CVE benchmark (conf>={thr})",
            f"{c_all}/{len(B.MEMBER_KEYS)}", st, prov, numerator=c_all, denominator=len(B.MEMBER_KEYS),
            pct=round(100 * c_all / len(B.MEMBER_KEYS), 1), analyzable=a_all)
        add(f"recall_full@{thr}", f"Recall over 28 full-codebase CVEs (conf>={thr})",
            f"{c_full}/{len(B.FULL_KEYS)}", st, prov, numerator=c_full, denominator=len(B.FULL_KEYS))
        add(f"recall_heldout@{thr}", f"Recall over 2 held-out recency CVEs (conf>={thr})",
            f"{c_ho}/{len(B.HELD_OUT_KEYS)}", st, prov, numerator=c_ho, denominator=len(B.HELD_OUT_KEYS),
            detail={f"{cb}:{cve}": recall_detail[thr].get((cb, cve)) for (cb, cve) in B.HELD_OUT_KEYS})

    # ---- per-stage ablation (TP + FP), per-libdir numbering-aware ----
    # Apples-to-apples denominator: only member CVEs whose libdir is full-swept
    # (has the early-stage experiment dirs). S1-S6 exist only for these; counting
    # them against all 30 (where the rest have only S7) would fabricate a trajectory.
    ablation_keys = {(m["cb_key"], m["cve"]) for m in members if m["libdir"] in full_libdirs}
    n_abl = len(ablation_keys)
    for stage in STAGES:
        avail = {ld for ld in full_libdirs if exp_for(out_dir, ld, stage) is not None}
        if not avail:
            add(f"ablation_{stage}_TP", f"{STAGE_LABEL[stage]} TP (CORRECT/{n_abl} full-sweep CVEs)", "--",
                "pending", {"reason": f"experiment for {stage} not present (OLD numbering / not yet run)"})
            add(f"ablation_{stage}_FP@{FP_OPERATING_POINT}",
                f"{STAGE_LABEL[stage]} FP (conf>={FP_OPERATING_POINT}, full-sweep)", "--",
                "pending", {"reason": f"experiment for {stage} not present"})
            continue
        sm = score_recall(gt, out_dir, stage, conf=0)
        tp, _, _ = _recall_counts(sm, ablation_keys)
        rows = enumerate_findings(gt, out_dir, stage)
        rows_full = [r for r in rows if r["lib"] in full_libdirs]
        fc = fp_counts(rows_full, FP_OPERATING_POINT)
        st = "partial-pending-sweep"
        add(f"ablation_{stage}_TP", f"{STAGE_LABEL[stage]} TP (CORRECT/{n_abl} full-sweep CVEs, conf>=0)",
            f"{tp}/{n_abl}", st,
            {"scorer": "score_recall", "stage": stage, "datastage": STAGE_DATASTAGE[stage],
             "denominator_note": "member CVEs in full-sweep libdirs only (apples-to-apples)",
             "available_libdirs": sorted(avail)}, numerator=tp, denominator=n_abl)
        add(f"ablation_{stage}_FP@{FP_OPERATING_POINT}",
            f"{STAGE_LABEL[stage]} FP instance-deduped (conf>={FP_OPERATING_POINT}, full-sweep libdirs)",
            fc["instance_total"], st,
            {"scorer": "enumerate_findings+fp_counts", "stage": stage,
             "dedup_key": "(codebase,function,root_object,freed_line,used_line)",
             "full_sweep_libdirs": sorted(full_libdirs)})

    # ---- FP density at the verification stage (the paper's FP/KLOC) ----
    rows_v = enumerate_findings(gt, out_dir, "S7")
    fp_rows_for_view = None
    for thr in CONF_THRESHOLDS:
        rows_full = [r for r in rows_v if r["lib"] in full_libdirs]
        fc = fp_counts(rows_full, thr)
        if thr == FP_OPERATING_POINT:
            fp_rows_for_view = fc["representatives"]
        add(f"fp_total_instance@{thr}",
            f"Total FP (instance-deduped, conf>={thr}, {len(full_libdirs)} full-sweep libdirs)",
            fc["instance_total"], "partial-pending-sweep",
            {"dedup_key": "(codebase,function,root_object,freed_line,used_line)",
             "full_sweep_libdirs": sorted(full_libdirs)})
        add(f"fp_total_rollup@{thr}",
            f"Total FP (object-rollup-deduped, conf>={thr}, full-sweep)",
            fc["rollup_total"], "partial-pending-sweep",
            {"dedup_key": "(codebase,root_object,freed_line,used_line)"})
        # per-libdir FP/KLOC and FP/function (full-sweep libdirs only)
        for ld in sorted(full_libdirs):
            n_fp = fc["per_lib_instance"].get(ld, 0)
            loc = B.LIBDIR_LOC.get(ld)
            nfunc = B.LIBDIR_NFUNC.get(ld)
            if thr == FP_OPERATING_POINT:
                add(f"fp_kloc.{ld}@{thr}", f"{ld} FP/KLOC (conf>={thr})",
                    round(n_fp / (loc / 1000), 3) if loc else None, "final" if loc else "pending",
                    {"fp": n_fp, "loc": loc, "dedup": "instance"})
                add(f"fp_per_function.{ld}@{thr}", f"{ld} FP/function (conf>={thr})",
                    round(n_fp / nfunc, 4) if nfunc else None, "final" if nfunc else "pending",
                    {"fp": n_fp, "nfunc": nfunc})
    # aggregate FP/KLOC over the full-sweep libdirs (at operating point)
    rows_full_op = [r for r in rows_v if r["lib"] in full_libdirs]
    fc_op = fp_counts(rows_full_op, FP_OPERATING_POINT)
    agg_loc = sum(B.LIBDIR_LOC.get(ld, 0) for ld in full_libdirs)
    add(f"fp_kloc_aggregate@{FP_OPERATING_POINT}",
        f"Aggregate FP/KLOC over {len(full_libdirs)} full-sweep libdirs (conf>={FP_OPERATING_POINT})",
        round(fc_op["instance_total"] / (agg_loc / 1000), 3) if agg_loc else None,
        "partial-pending-sweep", {"fp": fc_op["instance_total"], "loc": agg_loc,
                                  "note": "full 16-codebase aggregate pending remote sweep"})

    # ---- completeness ----
    for ld in libdirs:
        c = comp[ld]
        add(f"completeness.{ld}.S7", f"{ld} sweep completeness (verification stage)",
            f"{c['swept']}/{c['nfunc']}" if c['nfunc'] else f"{c['swept']}/?",
            "final", {"ratio": c["ratio"], "mode": c["mode"], "experiment": c["experiment"]},
            mode=c["mode"])

    # ---- baselines ----
    base = os.path.join(HERE, "baselines", "llm_results")
    agent_files = {"claude_code": "ai_coding_agents/claude_code_tp_result.txt",
                   "cursor": "ai_coding_agents/cursor_tp_results.txt",
                   "codex": "ai_coding_agents/codex_tp_result.txt"}
    web_files = {"chatgpt": "web_based_llms/chatgpt_tp_results.txt",
                 "claude_sonnet": "web_based_llms/claude_tp_results.txt",
                 "gemini": "web_based_llms/gemini_tp_results.txt"}
    for grp, files in (("agent", agent_files), ("web", web_files)):
        for tool, rel in files.items():
            p = os.path.join(base, rel)
            n, hits, denom = baseline_recall(p)
            add(f"baseline_{grp}.{tool}_recall", f"{tool} recall over 30",
                f"{n}/{len(B.MEMBER_KEYS)}", "final" if os.path.exists(p) else "pending",
                {"detected_seqs": hits, "parser": "parse_prompt_blocks+parse_verdict",
                 "input": rel}, numerator=n)
    # FP-acceptance (negative-control 20) for web + agents
    for grp, files in (("agent", {"claude_code": "ai_coding_agents/claude_code_fp_result.txt",
                                  "cursor": "ai_coding_agents/cursor_fp_result.txt",
                                  "codex": "ai_coding_agents/codex_fp_result.txt"}),
                       ("web", {"chatgpt": "web_based_llms/chatgpt_fp_results.txt",
                                "claude_sonnet": "web_based_llms/claude_fp_results.txt",
                                "gemini": "web_based_llms/gemini_fp_results.txt"})):
        for tool, rel in files.items():
            p = os.path.join(base, rel)
            flagged, total = baseline_fp(p)
            add(f"baseline_{grp}.{tool}_negctrl_fp", f"{tool} false-positive acceptance (neg-control)",
                f"{flagged}/{total}" if total else "n/a", "final" if total else "pending",
                {"input": rel})

    meta = {
        "output_dir": out_dir, "config": os.path.basename(config),
        "membership_source": "tp/index.csv - excluded{2,3,4,7,8} + libzip; extension{curl-2026, libzip}",
        "membership_self_check": B.self_check(),
        "n_members": len(B.MEMBER_KEYS), "n_full": len(B.FULL_KEYS), "n_heldout": len(B.HELD_OUT_KEYS),
        "line_tolerance": C.LINE_TOLERANCE,
        "fp_dedup_keys": ["instance:(cb,fn,root_object,freed_line,used_line)",
                          "rollup:(cb,root_object,freed_line,used_line)"],
        "fp_operating_point_confidence": FP_OPERATING_POINT,
        "numbering_per_libdir": {ld: numbering_for(out_dir, ld) for ld in libdirs},
        "full_sweep_libdirs": sorted(full_libdirs),
    }
    return {"meta": meta, "numbers": numbers, "_fp_view_rows": fp_rows_for_view, "_all_fp_rows": rows_v}


# --------------------------------------------------------------------------- #
# derived views (fix #2): alerts.csv from the SAME computation
# --------------------------------------------------------------------------- #
def write_alerts_view(all_fp_rows, op_point, results_dir, full_libdirs):
    """alerts.csv = the full alert catalog (all libdirs). Returns (path, count of
    full-sweep representatives at >=op_point) so it can be asserted == the summary
    FP total (which is full-sweep scoped) — proving the two views are one computation."""
    tables = os.path.join(results_dir, "tables")
    os.makedirs(tables, exist_ok=True)
    cols = ["codebase", "lib", "function", "file", "stages", "classification",
            "is_gt_target_fn", "object", "freed_at", "freed_line", "used_at",
            "used_line", "confidence", "wellformed", "temporal_ok", "matched_cve",
            "fp_key_instance", "dedup_representative"]
    # Same definition-D gate as fp_counts: well-formed, temporally valid alerts only.
    fp = [r for r in all_fp_rows if r["classification"] != "TP" and r.get("temporal_ok")]
    reps = set(id(r) for r in _collapse(fp, "fp_key_instance").values())  # same collapse as fp_counts
    out = []
    for r in sorted(fp, key=lambda r: (r["classification"] != "ALERT-novel",
                                       -(_conf_num(r) or -1), r["codebase"], r["function"])):
        rep = id(r) in reps
        out.append({**{k: r.get(k) for k in cols if k in r}, "_lib": r["lib"],
                    "fp_key_instance": "|".join(str(x) for x in r["fp_key_instance"]),
                    "dedup_representative": rep})
    path = os.path.join(tables, "alerts.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    full_reps = sum(1 for r in out if r["dedup_representative"] and r["_lib"] in full_libdirs
                    and (r["confidence"] is None or (isinstance(r["confidence"], int) and r["confidence"] >= op_point)))
    return path, full_reps


def write_summary_view(gt, out_dir, all_fp_rows, full_libdirs, op_point, results_dir):
    """Regenerate consistent_summary_table.csv as a CANONICAL view (supersedes the
    stale ~5,127-FP file): per benchmark libdir, verification-stage TP over its
    member CVEs + deduped FP@op + LOC + FP/KLOC, with completeness mode. Target-mode
    libdirs show FP/KLOC = pending (not a fabricated full-codebase density)."""
    tables = os.path.join(results_dir, "tables")
    os.makedirs(tables, exist_ok=True)
    sm0 = score_recall(gt, out_dir, "S7", conf=0)
    # member CVEs per libdir
    lib_members = defaultdict(list)
    for m in B.membership():
        lib_members[m["libdir"]].append((m["cb_key"], m["cve"]))
    fc = fp_counts([r for r in all_fp_rows if r["lib"] in full_libdirs], op_point)
    rows = []
    for ld in sorted(lib_members):
        keys = lib_members[ld]
        tp = sum(1 for k in keys if sm0.get(k) == "CORRECT")
        is_full = ld in full_libdirs
        fp = fc["per_lib_instance"].get(ld, 0) if is_full else None
        loc = B.LIBDIR_LOC.get(ld)
        rows.append({
            "libdir": ld, "gt": len(keys), "verification_tp": tp,
            "verification_fp": fp if fp is not None else "pending",
            "loc": loc,
            "fp_kloc": (round(fp / (loc / 1000), 3) if (is_full and loc) else "pending"),
            "mode": "full" if is_full else "target",
        })
    path = os.path.join(tables, "consistent_summary_table.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["libdir", "gt", "verification_tp",
                           "verification_fp", "loc", "fp_kloc", "mode"])
        w.writeheader()
        w.writerows(rows)
    return path


def flatten_csv(numbers, path):
    cols = ["id", "label", "value", "numerator", "denominator", "pct", "status"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for n in numbers:
            w.writerow(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="output_sweep")
    ap.add_argument("--config", default="ground_truth_config.json")
    ap.add_argument("--results-dir", default="analysis_results")
    args = ap.parse_args()

    res = build(args.output_dir, args.config)
    tables = os.path.join(args.results_dir, "tables")
    os.makedirs(tables, exist_ok=True)
    jpath = os.path.join(args.results_dir, "verified_numbers.json")
    with open(jpath, "w") as fh:
        json.dump({"meta": res["meta"], "numbers": res["numbers"]}, fh, indent=2)
    flatten_csv(res["numbers"], os.path.join(tables, "verified_numbers.csv"))
    apath, alerts_fp_at_op = write_alerts_view(res["_all_fp_rows"], FP_OPERATING_POINT,
                                               args.results_dir, set(res["meta"]["full_sweep_libdirs"]))
    gt_obj = json.load(open(args.config))
    spath = write_summary_view(gt_obj, args.output_dir, res["_all_fp_rows"],
                               set(res["meta"]["full_sweep_libdirs"]), FP_OPERATING_POINT, args.results_dir)

    by_id = {n["id"]: n for n in res["numbers"]}

    # ---- console summary + sanity asserts ----
    print(f"output_dir={args.output_dir}  membership self_check={res['meta']['membership_self_check']}")
    print(f"numbering per libdir: "
          + ", ".join(f"{k}={v}" for k, v in res["meta"]["numbering_per_libdir"].items()))
    print(f"full-sweep libdirs ({len(res['meta']['full_sweep_libdirs'])}): "
          + ", ".join(res["meta"]["full_sweep_libdirs"]))
    print()
    print("RECALL (verification stage):")
    for thr in CONF_THRESHOLDS:
        print(f"  conf>={thr:2d}: combined {by_id[f'recall_combined@{thr}']['value']}"
              f"  full {by_id[f'recall_full@{thr}']['value']}"
              f"  held-out {by_id[f'recall_heldout@{thr}']['value']}")
    print("  held-out detail @0 :", by_id["recall_heldout@0"].get("detail"))
    print(f"  held-out detail @{FP_OPERATING_POINT}:", by_id[f"recall_heldout@{FP_OPERATING_POINT}"].get("detail"))
    print()
    print("ABLATION (per-stage TP / FP@%d, '--'=pending):" % FP_OPERATING_POINT)
    for s in STAGES:
        print(f"  {s} {STAGE_LABEL[s]:26} TP={by_id[f'ablation_{s}_TP']['value']:>7}"
              f"  FP={by_id[f'ablation_{s}_FP@{FP_OPERATING_POINT}']['value']}")
    print()
    print(f"FP totals (verification, full-sweep, conf>={FP_OPERATING_POINT}): "
          f"instance={by_id[f'fp_total_instance@{FP_OPERATING_POINT}']['value']}  "
          f"rollup={by_id[f'fp_total_rollup@{FP_OPERATING_POINT}']['value']}  "
          f"aggregate FP/KLOC={by_id[f'fp_kloc_aggregate@{FP_OPERATING_POINT}']['value']}")
    print()
    print("BASELINES (recall/30):")
    for k in sorted(by_id):
        if k.startswith("baseline_") and k.endswith("_recall"):
            print(f"  {k.split('.')[1]:16} {by_id[k]['value']}  detected={by_id[k]['provenance'].get('detected_seqs')}")
    print("BASELINES (neg-control FP):")
    for k in sorted(by_id):
        if k.endswith("_negctrl_fp"):
            print(f"  {k.split('.')[1]:16} {by_id[k]['value']}")
    print()

    # asserts (fail loud). Recall is 29/30 at every threshold: the curl-2026
    # extension is detected, the libzip extension is a clean miss (det=False,
    # an honest hard case), so there is no threshold-dependent drop.
    held0 = by_id["recall_heldout@0"].get("detail", {})
    assert held0.get("curl:CVE-2026-3805") == "CORRECT", f"curl-2026 expected CORRECT@0, got {held0}"
    assert held0.get("libzip:CVE-2017-12858") != "CORRECT", \
        f"libzip-2017 expected MISS (honest hard case), got {held0}"
    assert by_id["recall_combined@0"]["value"] == "29/30", by_id["recall_combined@0"]["value"]
    assert by_id[f"recall_combined@{FP_OPERATING_POINT}"]["value"] == "29/30", \
        by_id[f"recall_combined@{FP_OPERATING_POINT}"]["value"]
    print(f"recall asserts OK: 29/30 at all thresholds (curl-2026 detected, libzip the single miss)")
    fp_alerts = alerts_fp_at_op
    fp_summary = by_id[f"fp_total_instance@{FP_OPERATING_POINT}"]["value"]
    assert fp_alerts == fp_summary, \
        f"FP-consistency FAILED: alerts.csv reps@{FP_OPERATING_POINT}={fp_alerts} != summary={fp_summary}"
    print(f"FP-consistency OK: alerts.csv representatives@{FP_OPERATING_POINT} == summary == {fp_summary}")
    print(f"\nWrote: {jpath}")
    print(f"Wrote: {os.path.join(tables, 'verified_numbers.csv')}")
    print(f"Wrote (derived view): {apath}")
    print(f"Wrote (derived view): {spath}")


if __name__ == "__main__":
    main()
