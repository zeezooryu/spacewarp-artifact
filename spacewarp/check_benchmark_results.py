#!/usr/bin/env python3
"""Post-run summary for the SpaceWarp UAF/DF gate.

Reads `ground_truth_config.json` and walks `output/<library>_all/experiment_N/<fn>/`
to assess every CVE target.

Counting unit: ONE CVE = ONE GROUND TRUTH. All summary counts and recall
percentages are per-CVE; a CVE is CORRECT when ANY of its target functions
matches GT (see rollup_cves). The per-function table at the top is
diagnostic detail only.

Usage:
    python3 check_benchmark_results.py                  # default: output/, exp 5
    python3 check_benchmark_results.py --output-dir output --experiment 5
    python3 check_benchmark_results.py --codebase gm     # filter to one codebase
    python3 check_benchmark_results.py --json            # machine-readable output

Output classifications:
    CORRECT     — flagged the right object at the right free location (with line tolerance)
    WRONG-OBJ   — detected an UAF/DF but on a different object than GT
    MISSED      — verdict says no vulnerability (false negative)
    MISSING     — no verdict file (run didn't get there or crashed early)

The script is intentionally lenient on line numbers (±50 line tolerance, common in
analyze_ablation_study.py) and tolerant of double-free verdicts that frame the
second free as the "use" location — that's a valid framing for DF detection.
"""
import argparse
import csv
import json
import os
import re
import sys

# Map ground_truth_config codebase key -> default output-dir library key.
# Used when there's no per-CVE override in CVE_TO_LIBDIR below.
GT_TO_LIBDIR = {
    "graphicsmagick": "graphicsmagick",
    "libzip":      "libzip",
    "libgd":       "libgd",
    "libpng":      "libpng",
    "curl":        "curl",
    "cups":        "cups_2.4.5",   # only CVE (CVE-2023-34241) is 2.4.5 (< 2.4.6 fix)
    "ffmpeg":      "ffmpeg_n6.1.1",
    "gpac":        "gpac_11067ea92",
    "libxml2":     "libxml2_2.9.3",   # default -> 2.9.3 (covers 4/5 CVEs); per-CVE overrides below
    "shapelib":    "shapelib_1.5.0",   # only CVE (CVE-2022-0699) is 1.5.0
    "libming":     "libming_0.4.8",
    "lrzip":       "lrzip_0.631",   # 5 of 6 CVEs are 0.631; 0.641 override below
    "imagemagick": "imagemagick_7.1.2-8",
    # sqlite intentionally absent: its only CVE (CVE-2015-3415) is CWE-763 (invalid free), not UAF/DF.
    "openssl":     "openssl_1.1.0a",
    "bzip2":       "bzip2_1.0.6",
    "binutils":    "binutils_2.27",   # CVE-2016-4487 is 2.27; CVE-2018-20623 → 2.31.1 override below
    "nasm":        "nasm_2.14rc0",
    "jpegoptim":   "jpegoptim_1.4.5",
    "recutils":    "recutils_1.8",
    "gnu_patch":   "gnu_patch_2.7.6",
}

# Per-CVE override of the output-dir library. Used when a CVE's required version
# differs from its codebase's default (multi-version codebases like lrzip,
# binutils, libxml2, imagemagick, etc.). Lookup falls back to GT_TO_LIBDIR.
CVE_TO_LIBDIR = {
    # lrzip — most CVEs are 0.631; CVE-2022-26291 only reproduces in 0.641.
    "CVE-2022-26291":  "lrzip_0.641",
    # binutils — CVE-2016-4487 is libiberty in 2.27; CVE-2018-20623 is readelf in 2.31.1.
    "CVE-2018-20623":  "binutils_2.31.1",
    # libxml2 — minimized to 2 versions (verified 2026-06-11 vs NVD + the 2.9.3
    # source): 4 of 5 CVEs reproduce on 2.9.3; only CVE-2023-45322's free path is
    # absent in 2.9.3 (it leaks there), so it stays on its NVD "through 2.11.5".
    "CVE-2024-25062":  "libxml2_2.9.3",    # verified: XInclude+backtrack UAF present in 2.9.3
    "CVE-2024-56171":  "libxml2_2.9.3",    # verified: xmlSchemaItemListAdd UAF present in 2.9.3
    "CVE-2023-45322":  "libxml2_2.11.5",   # "through 2.11.5"; free path absent in 2.9.3 (disputed)
    "CVE-2016-1836":   "libxml2_2.9.3",    # "2.9.3 and earlier"
    "CVE-2016-1837":   "libxml2_2.9.3",
    # imagemagick — 3 CVEs across 3 versions.
    "CVE-2025-65955":  "imagemagick_7.1.2-8",   # default; explicit for clarity
    "CVE-2026-25983":  "imagemagick_7.1.2-14",  # "before 7.1.2-15"
    "CVE-2026-28687":  "imagemagick_7.1.2-15",  # "before 7.1.2-16"
    # curl — CVE-2018-16840 is paper-era 7.6x; CVE-2026-3805 is 8.18.0.
    "CVE-2026-3805":   "curl_8.18.0",
    # ffmpeg — 3 CVEs in 3 versions.
    "CVE-2024-35365":  "ffmpeg_n6.1.1",   # default; explicit for clarity
    "CVE-2024-35368":  "ffmpeg_n7.0",
    "CVE-2025-59734":  "ffmpeg_n7.1.2",
}


def libdir_for_cve(cb_key, cve_id):
    """Pick the output-dir library key for a (codebase, CVE) pair.

    CVE_TO_LIBDIR overrides win when present; otherwise falls back to the
    codebase-wide default in GT_TO_LIBDIR.
    """
    return CVE_TO_LIBDIR.get(cve_id) or GT_TO_LIBDIR.get(cb_key, cb_key)

# Verdict parsing regexes — match both final_verification_*.txt and
# comprehensive_uaf_analysis_full_pipeline.txt formats.
OBJ_RE   = re.compile(r"Object:\s*([^\n\r]+)", re.IGNORECASE)
FREED_RE = re.compile(r"Freed at:\s*([^\n\r]+)", re.IGNORECASE)
USED_RE  = re.compile(r"Used after free at:\s*([^\n\r]+)", re.IGNORECASE)
CONF_RE  = re.compile(r"(?:Final Confidence|Confidence(?:\s*Level)?)\s*:?\s*(\d+)\s*%", re.IGNORECASE)
# DET must NOT be preceded by "NO " or "not " — those flip the meaning. The
# (?<!NO )(?<!not )(?<!No ) lookbehinds prevent "NO use-after-free detected"
# from matching as a positive detection.
DET_RE   = re.compile(r"(?<!NO )(?<!not )(?<!No )(?<!no )(?:Use[- ]After[- ]Free Detected|Double[- ]Free Detected)|Final Verdict:\s*CONFIRMED", re.IGNORECASE)
NEG_RE   = re.compile(r"NO use[- ]after[- ]free detected|NO double[- ]free detected|does not contain.*(?:use-after-free|double-free)|NOT a (?:use-after-free|double-free|vulnerability)|Final Verdict:\s*(?:NOT\s+CONFIRMED|REJECTED)", re.IGNORECASE)
LINE_RE  = re.compile(r"\(?\s*Line\s+(\d+)", re.IGNORECASE)

# Line-number tolerance for matching a verdict's cited line against ground truth.
# The model is given line-numbered source, so a genuinely-correct finding cites
# the bug's near-exact line; small slop (a multi-line statement, or the call line
# vs the statement line) is the only legitimate reason to differ. The old value
# (200) was a 400-line acceptance window — it scored "same call, different
# occurrence 172 lines away" as CORRECT (e.g. ThrowException's
# MagickFreeMemory(exception->reason) at line 859 vs the GT bug at 1031), which
# inflates recall by accepting the wrong bug site. With the ground truth enriched
# to precise freed_line/used_line/freed_object, a tight tolerance is the faithful
# choice. Override via SPACEWARP_LINE_TOLERANCE if a specific GT entry needs slack.
LINE_TOLERANCE = int(os.environ.get("SPACEWARP_LINE_TOLERANCE", "50"))

# Largest plausible "used before freed" gap in linear code. UAFs in loops can
# have used_line textually before freed_line by a few lines (loop body); but
# a model-output used_line >this much< before freed_line is a hallucination
# (the model claimed free at line N and "use after free" at a line FAR before N,
# which is logically impossible in straight-line execution).
MAX_USE_BEFORE_FREE_GAP = 20

# ANSI colour codes (terminal only).
RED    = "\033[31m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
DIM    = "\033[2m"
RESET  = "\033[0m"

def colour(s, c, enable=True):
    return f"{c}{s}{RESET}" if enable else s


def read_verdict(out_dir, lib, fn, experiment):
    """Return (source, text) where source is 'verif' | 'compr' | 'MISSING'."""
    base = os.path.join(out_dir, f"{lib}_all", f"experiment_{experiment}", fn)
    verif = os.path.join(base, "final_verification_1.txt")
    # Variant filenames the comprehensive stage writes — try them all in order.
    compr_candidates = [
        os.path.join(base, "comprehensive_uaf_analysis_full_pipeline.txt"),
        os.path.join(base, "comprehensive_uaf_analysis_with_satisfiability.txt"),
        os.path.join(base, "comprehensive_uaf_analysis_with_path_constraints.txt"),
        os.path.join(base, "comprehensive_uaf_analysis_with_free_summary.txt"),
        os.path.join(base, "comprehensive_uaf_analysis_baseline.txt"),
    ]
    if os.path.exists(verif):
        return "verif", open(verif).read()
    for p in compr_candidates:
        if os.path.exists(p):
            return "compr", open(p).read()
    return "MISSING", ""


def parse_verdicts(txt):
    """Extract ALL findings from a verdict file (multi-verdict aware).

    Verdicts can now contain multiple "Use-After-Free Detected (Finding K of M):"
    blocks when chunked analysis ties at top confidence. Returns a list of dicts
    (one per finding). Each dict has the same fields as parse_verdict's return.
    """
    if not txt:
        return []
    # Split on each Detected marker. The first split-segment is the preamble
    # (everything before any finding), which we discard. The optional parenthetical
    # after "Detected" accepts ANY annotation -- "(Finding K of M)", "(SUSPECT #N)",
    # "(Suspect 2)" -- so a multi-suspect comprehensive verdict splits into one
    # finding per block (each block's object/lines parsed from THAT block), instead
    # of collapsing into a single finding that mis-attributes to a distractor. This
    # only affects how findings are SEPARATED; the strict object+line match in
    # matches_gt is unchanged (no leniency added).
    pieces = re.split(
        r'(?=(?:Use[- ]After[- ]Free|Double[- ]Free)\s+Detected(?:\s*\([^)\n]*\))?\s*:)',
        txt,
        flags=re.IGNORECASE,
    )
    findings = []
    for piece in pieces:
        if not re.match(
            r'(?:Use[- ]After[- ]Free|Double[- ]Free)\s+Detected',
            piece, re.IGNORECASE
        ):
            continue
        # Run parse_verdict's tail-only single-finding parse over JUST this block.
        f = parse_verdict(piece)
        if f.get("detected") is True:
            findings.append(f)
    return findings


def parse_verdict(txt):
    """Extract detection-state, flagged object/freed_at/used_at/confidence from a verdict file.

    The verification stage often quotes BOTH "Use-After-Free Detected:" (from the
    rubric or the comprehensive verdict being reviewed) AND "NO use-after-free
    detected" (the final answer) in the same file. So a simple regex match is
    too noisy. We look at the FINAL 800 chars only — that's where the final
    answer / summary lives.
    """
    if not txt:
        return {"detected": None}
    tail = txt[-800:]
    last_det = list(DET_RE.finditer(tail))
    last_neg = list(NEG_RE.finditer(tail))
    if last_det and last_neg:
        # Whichever is closer to the end wins.
        detected = last_det[-1].start() > last_neg[-1].start()
        negated  = not detected
    elif last_det:
        detected, negated = True, False
    elif last_neg:
        detected, negated = False, True
    else:
        # No clear signal in the tail — fall back to a whole-file scan and
        # respect a "Final Verdict: CONFIRMED" if present.
        if re.search(r"Final\s+Verdict:\s*CONFIRMED", txt, re.IGNORECASE):
            detected, negated = True, False
        elif re.search(r"Final\s+Verdict:\s*(NOT\s+CONFIRMED|REJECTED)", txt, re.IGNORECASE):
            detected, negated = False, True
        else:
            detected = bool(DET_RE.search(txt))
            negated  = bool(NEG_RE.search(txt))

    def first(rx):
        m = rx.search(txt)
        return m.group(1).strip() if m else ""

    obj   = first(OBJ_RE)[:64]
    freed = first(FREED_RE)[:128]
    used  = first(USED_RE)[:128]
    conf  = first(CONF_RE)

    # Try to parse a line number out of the "Freed at" or "Used after free at" strings.
    def line_of(s):
        m = LINE_RE.search(s)
        return int(m.group(1)) if m else None
    return {
        "detected": True if detected else (False if negated else None),
        "object": obj, "freed_at": freed, "used_at": used,
        "confidence": conf,
        "freed_line": line_of(freed),
        "used_line":  line_of(used),
    }


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _file_in(s):
    """Extract a source-file basename from a freed_at/used_at annotation such as
    'parseSWF_DOACTION realloc (util/parser.c:2435)' -> 'parser.c'. None if absent."""
    m = re.search(r'([\w./+-]+\.[A-Za-z]\w*):\d+', s or "")
    return os.path.basename(m.group(1)).lower() if m else None


_FUNC_FILE_CACHE = {}
# libdir (output-dir / routing key) -> graph-file stem, when they differ.
_GRAPH_ALIAS = {"graphicsmagick": "gm"}


def _func_file_map(libdir):
    """function-name -> source-file basename, from the codebase graph (cached).

    Lets the matcher know which file the model's reported lines belong to: the
    model analyses one function body at a time, so every line it cites is in that
    function's file. Used to recognise cross-file UAFs (free and use in different
    files) and to surface the file in the report; same-file matching is unaffected.

    Falls back to a graph-name alias (graphicsmagick -> gm). Returns {} when the
    graph is missing OR predates the `file` field (older graphs carry only
    label/id/func) — in that case the file column is simply blank for that
    codebase until it is re-preprocessed."""
    if libdir in _FUNC_FILE_CACHE:
        return _FUNC_FILE_CACHE[libdir]
    m = {}
    for cand in (libdir, _GRAPH_ALIAS.get(libdir)):
        if not cand:
            continue
        path = os.path.join(SCRIPT_DIR, "preprocessing", "results", f"{cand}_final_output.json")
        try:
            with open(path, encoding="ISO-8859-1") as fh:
                g = json.load(fh)
            for n in g.get("nodes", []):
                fid, f = n.get("id"), n.get("file")
                if fid and f:
                    m[fid] = os.path.basename(f).lower()
            if m:
                break
        except Exception:
            continue
    _FUNC_FILE_CACHE[libdir] = m
    return m


_FUNC_BODY_CACHE = {}
# Set from --credit-subsequent-uses; when True, a right-object/wrong-line finding
# that is a genuine LATER use of the same freed object (no intervening safeguard)
# is credited as CORRECT instead of WRONG-LINE.
_CREDIT_SUBSEQUENT = False


def _func_body_map(libdir):
    """function-name -> numbered source body ('NNN: code' lines), from the graph
    (cached). Same alias/fallback behaviour as _func_file_map. Used by the B3
    subsequent-use safeguard check."""
    if libdir in _FUNC_BODY_CACHE:
        return _FUNC_BODY_CACHE[libdir]
    m = {}
    for cand in (libdir, _GRAPH_ALIAS.get(libdir)):
        if not cand:
            continue
        path = os.path.join(SCRIPT_DIR, "preprocessing", "results", f"{cand}_final_output.json")
        try:
            with open(path, encoding="ISO-8859-1") as fh:
                g = json.load(fh)
            for n in g.get("nodes", []):
                fid, body = n.get("id"), n.get("func")
                if fid and body:
                    m[fid] = body
            if m:
                break
        except Exception:
            continue
    _FUNC_BODY_CACHE[libdir] = m
    return m


def _is_valid_subsequent_use(finding, gt, func_body):
    """B3: is a right-object / wrong-line finding a genuine LATER use-after-free of
    the same freed object?

    True only when, in the function body strictly BETWEEN the GT free line and the
    model's reported use line, the object is neither REASSIGNED (`obj = ...`, which
    would make it point somewhere live) nor NULL-guarded (`obj == NULL` / `!obj`,
    the safeguard the analyst named) — i.e. nothing reset or checked the dangling
    pointer, so the later access is still a UAF. Conservative by design: any
    potential safeguard, a missing body, or a non-later use => not credited (the
    finding stays WRONG-LINE). A freed pointer that is reassigned is no longer the
    freed object; a null-check only helps when paired with such a reset, so the
    presence of either is treated as "possibly safe -> do not credit"."""
    if not func_body:
        return False
    obj_raw = (finding.get("object") or "").strip().strip("`")
    m = re.search(r'[A-Za-z_][A-Za-z0-9_]*', obj_raw)
    if not m:
        return False
    obj = m.group(0)
    free_line = gt.get("freed_line")
    use_line = finding.get("used_line")
    if use_line is None:            # model may label the 2nd free as "freed"
        use_line = finding.get("freed_line")
    if free_line is None or use_line is None or use_line <= free_line:
        return False
    window = []
    for ln in func_body.splitlines():
        mm = re.match(r'\s*(\d+):(.*)', ln)
        if mm and free_line < int(mm.group(1)) <= use_line:
            window.append(mm.group(2))
    if not window:
        return False
    text = "\n".join(window)
    e = re.escape(obj)
    # safeguard 1: reassignment of obj (obj = ... ; not ==, !=, <=, >=)
    if re.search(r'(?<![=!<>])\b' + e + r'\b\s*=\s*[^=]', text):
        return False
    # safeguard 2: null-check / guard on obj
    if re.search(r'\b' + e + r'\b\s*(==|!=)\s*NULL', text) or \
       re.search(r'if\s*\(\s*!\s*' + e + r'\b', text):
        return False
    return True


def gt_entries_for(gt, cb_key, fn):
    """Return list of GT dicts whose function-set includes `fn`. Includes
    additional_locations (per-variant entries inside a single CVE).

    Each entry forwards `freed_object` (when present) so the matcher can
    enforce the strict-object-name check. Legacy GT entries without a
    `freed_object` field round-trip None; the matcher skips the object
    check for those.
    """
    out = []
    for c in gt.get("codebases", {}).get(cb_key, {}).get("cves", []):
        if fn in c.get("functions", []):
            out.append({
                "cve": c["cve"],
                "freed_at": c.get("freed_at", ""),
                "freed_line": c.get("freed_line"),
                "used_line": c.get("used_line"),
                "freed_object": c.get("freed_object"),
                "freed_file": c.get("freed_file") or _file_in(c.get("freed_at", "")),
                "used_file": c.get("used_file") or _file_in(c.get("used_at", "")),
            })
        for al in c.get("additional_locations", []):
            if al.get("function") == fn:
                out.append({
                    "cve": c["cve"],
                    "freed_at": al.get("freed_at", ""),
                    "freed_line": al.get("freed_line"),
                    "used_line": al.get("used_line"),
                    "freed_object": al.get("freed_object") or c.get("freed_object"),
                    "freed_file": (al.get("freed_file") or _file_in(al.get("freed_at", ""))
                                   or c.get("freed_file") or _file_in(c.get("freed_at", ""))),
                    "used_file": (al.get("used_file") or _file_in(al.get("used_at", ""))
                                  or c.get("used_file") or _file_in(c.get("used_at", ""))),
                })
    return out


def normalize_call(s):
    """Strip whitespace + drop arg list — for substring matching."""
    return re.sub(r"\s+", "", s.lower()).split("(", 1)[0]


def matches_gt(parsed, gt):
    """Strict: True only when the detection identifies the SAME buggy region as GT.

    A finding counts as a real match when:
      - EVERY parsed line (freed_line, used_line) is within LINE_TOLERANCE of some
        GT line (freed_line or used_line). This catches the case where the model
        identified the right free site but fabricated a far-away "use" line
        (the ReadMNGImage Finding 1 hallucination — free at 5143, "use" at 5050).
      - The verdict's lines collectively cover every GT line that has a known
        position. For DF where GT's freed/used are 1 line apart, this is
        trivially satisfied; the real bite is the "all lines near GT" rule.

    Framing swap (DF where model labels one free as "freed" and the other as
    "used after free") is preserved: each parsed line just needs to be near
    EITHER GT line, not specifically its same-role GT counterpart.

    If GT has no line info (used_line is None), falls back to free-call substring
    presence in either parsed_freed_at or parsed_used_at.
    """
    if not parsed.get("detected"):
        return False

    # Temporal sanity: a finding that claims "use after free" at a line FAR before
    # the free line is logically impossible in linear execution. Small reversals
    # (loop body) are OK; large ones are hallucinations (e.g., ReadMNGImage's
    # Finding 1: freed at line 5143, claimed "used after free" at line 5050).
    p_freed_line = parsed.get("freed_line")
    p_used_line = parsed.get("used_line")
    # EXCEPTION: when the GT itself records used_line < freed_line, the bug is
    # inherently non-linear (a DOUBLE-FREE whose second free is at an earlier line,
    # or a loop-carried UAF). Line order is not execution order there, so do NOT
    # apply the temporal guard — it would reject the model for correctly matching GT.
    _gt_nonlinear = (gt.get("used_line") is not None and gt.get("freed_line") is not None
                     and gt.get("used_line") < gt.get("freed_line"))
    if (not _gt_nonlinear and p_freed_line is not None and p_used_line is not None
            and p_used_line < p_freed_line - MAX_USE_BEFORE_FREE_GAP):
        return False

    gt_freed_call = normalize_call(gt.get("freed_at", "") or "")
    parsed_freed_call = normalize_call(parsed.get("freed_at", "") or "")
    parsed_used_call = normalize_call(parsed.get("used_at", "") or "")

    # ---- Cross-file UAF: the free and the canonical use live in DIFFERENT source
    # files (and usually different frames — e.g. libming frees `Actions` in
    # parser.c but the stale reads are in decompile.c's getString/getName, reached
    # from the decompile* frames that actually get analysed). The model analyses
    # one function at a time, so NEITHER the free line (other file) nor the
    # canonical use line (other frame) is citable from the analysed function.
    # Credit on FILE + OBJECT instead of line: the analysed function must live in
    # the used-file (where the dangling reads happen) and must name the freed
    # object. object_match (case-insensitive, member<->bare) keeps it honest, and
    # gt_entries_for's function->CVE scoping stops cross-CVE leakage. Same-file
    # bugs skip this branch entirely, so single-file codebases are unaffected. ----
    gt_ff = (gt.get("freed_file") or "").lower() or None
    gt_uf = (gt.get("used_file") or "").lower() or None
    pf = (parsed.get("file") or "").lower() or None
    if gt_ff and gt_uf and gt_ff != gt_uf:
        # The analysed function must be in EITHER the free-file or the use-file — it
        # found one side of the inter-procedural bug (e.g. clear_rulist in the free
        # file runzip.c, or zpaq_decompress_buf in the use file stream.c). Object
        # must still match.
        if pf is not None and pf != gt_ff and pf != gt_uf:
            return False   # analysing an unrelated file
        om = object_match(parsed.get("object"), gt.get("freed_object"))
        if om is None:    # no object on either side -> fall back to free-call substring
            return bool(gt_freed_call) and (
                gt_freed_call in parsed_freed_call or gt_freed_call in parsed_used_call)
        return om is True

    gt_lines = [l for l in (gt.get("freed_line"), gt.get("used_line")) if l is not None]
    parsed_lines = [l for l in (parsed.get("freed_line"), parsed.get("used_line")) if l is not None]

    # Fallback: GT has no line info — accept based on the freed-call substring alone.
    if not gt_lines:
        return bool(gt_freed_call) and (
            gt_freed_call in parsed_freed_call or
            gt_freed_call in parsed_used_call
        )

    # If the verdict has no line numbers we can compare, fall back to substring presence.
    if not parsed_lines:
        return bool(gt_freed_call) and (
            gt_freed_call in parsed_freed_call or
            gt_freed_call in parsed_used_call
        )

    # ---- Same-file cross-FUNCTION UAF: the free and the use sit in DIFFERENT
    # functions of the SAME file (e.g. lrzip frees s->buf in fill_buffer @1574 but
    # the dangling read is in read_stream @1747). The model analyses one function at
    # a time, so it can only observe the GT site inside the body it was given. Using
    # that body's line span: if one GT line is inside it and another is outside (a
    # different function), credit on OBJECT + coverage of the in-body site(s) and
    # exempt the out-of-body site. Same-function bugs (both GT lines in the body)
    # have no out-of-body site, so they fall through to the strict check below. ----
    _bn = []
    for _ln in (parsed.get("_body") or "").splitlines():
        _mm = re.match(r'\s*(\d+):', _ln)
        if _mm:
            _bn.append(int(_mm.group(1)))
    if _bn:
        _lo, _hi = min(_bn), max(_bn)
        _gpts = [l for l in (gt.get("freed_line"), gt.get("used_line")) if l is not None]
        _inrange = [l for l in _gpts if _lo <= l <= _hi]
        _outrange = [l for l in _gpts if not (_lo <= l <= _hi)]
        if _inrange and _outrange:
            if object_match(parsed.get("object"), gt.get("freed_object")) is False:
                return False
            return any(abs(pl - gl) <= LINE_TOLERANCE
                       for gl in _inrange for pl in parsed_lines)

    # Strict spatial check: every parsed line must be near at least one GT line.
    def near_some_gt(line):
        return any(abs(line - gl) <= LINE_TOLERANCE for gl in gt_lines)

    # EXCEPTION: when GT records only the free site (used_line is None), do not
    # require the parsed USE line to be near a GT line. A real use-after-free can
    # legitimately use the freed object many lines after the free (e.g. Curl_close
    # freed at 337, used at 355), and GT here only pins the free. Penalizing the
    # far use line would falsely reject a finding whose free site exactly matches
    # GT. The free line still must match, the temporal-sanity check still applies,
    # and a hallucinated far use is still caught whenever GT *does* give a used
    # line (e.g. ReadMNGImage's 5143/5144).
    gt_has_used = gt.get("used_line") is not None
    p_freed = parsed.get("freed_line")
    p_used = parsed.get("used_line")
    lines_to_check = [l for l in (p_freed, p_used) if l is not None]
    if not gt_has_used and p_used is not None and p_freed is not None:
        lines_to_check = [p_freed]   # exempt the parsed use line
    if not all(near_some_gt(line) for line in lines_to_check):
        return False

    # Object identity, computed first so coverage can depend on it.
    _om = object_match(parsed.get("object"), gt.get("freed_object"))
    if _om is False:
        return False

    # Collective coverage. Normally every GT line must be reached by a parsed line.
    # BUT when the OBJECT matches (a confirmed freed_object), a multi-site bug — a
    # DOUBLE-FREE or a UAF with two GT lines in the SAME function — is a real
    # detection even if the model cited only ONE of the two sites. So require >=1 GT
    # line covered when the object is confirmed; keep strict all-lines coverage for
    # legacy GT with no object to match against (object_match -> None). The spatial
    # check above already rejects hallucinated parsed lines, so this can't credit a
    # model that cited a far-off line.
    def covered_by_parsed(gl):
        return any(abs(line - gl) <= LINE_TOLERANCE for line in parsed_lines)
    _need = any if _om is True else all
    if not _need(covered_by_parsed(gl) for gl in gt_lines):
        return False

    # Strict object-name match: when GT specifies a freed_object, the parsed
    # finding's Object must share its base identifier. This catches the
    # "right line, hallucinated object" failure mode where the model cited
    # the correct line number but invented a different pointer name than
    # the one actually freed at that line (e.g. ReadMNGImage Finding 2:
    # Object=`image` at line 5143 where the source says `previous`).
    #
    # Base identifier = leading run of identifier characters. So
    # `previous->blob` matches `previous`, but `image` does not match
    # `previous`. Member accesses on the right pointer count; aliasing to
    # a different pointer does not.
    #
    # Legacy GT entries without `freed_object` skip this check (no
    # regression vs the prior behavior).
    if object_match(parsed.get("object"), gt.get("freed_object")) is False:
        return False

    return True


def object_match(parsed_obj, gt_obj):
    """Tri-state object-identity check, shared by matches_gt and the object grade.

    Returns None when either side is empty (not gradeable — legacy GT without a
    freed_object, or a verdict that named no object). Otherwise True/False:
      - the root identifier must match (catches "image" vs "previous"), and
      - when BOTH name a specific struct member, the leaf field must match
        (data->multi_easy vs data->state.range are different objects); a verdict
        naming only the root container is still accepted (less specific).
    """
    gt_obj_raw = (gt_obj or "").strip()
    parsed_obj_raw = (parsed_obj or "").strip()
    if not (gt_obj_raw and parsed_obj_raw):
        return None

    # GT freed_object often carries a human DESCRIPTION, e.g.
    # "t->text (token text buffer)" or "bsWr (per-block output ... outFile)" or
    # "comment (the comment string strdup'd in ...)". That trailing "(...)" is
    # prose, NOT part of the object's access path -- if left in, _parts pulls its
    # words into the path and the leaf-field check below compares against the
    # description's last word ("buffer" / "outFile") instead of the real leaf
    # ("text" / "bsWr"), spuriously failing a CORRECT object. Strip a
    # whitespace-preceded trailing parenthetical from both sides before comparing
    # (a leading "(*p)" with no preceding space is left intact). This only makes
    # the comparison more faithful -- it cannot create a false match.
    _desc = re.compile(r'\s+\([^)]*\)\s*$')
    gt_obj_raw = _desc.sub('', gt_obj_raw).strip()
    parsed_obj_raw = _desc.sub('', parsed_obj_raw).strip()
    if not (gt_obj_raw and parsed_obj_raw):
        return None

    # Strip a leading C-style cast, e.g. "(char *) work->btypevec" -> "work->btypevec"
    # or "(struct foo *)bar" -> "bar". The cast type is NOT part of the freed object's
    # identity, but _base_ident/_parts below would otherwise read the cast's type name
    # ("char") as the root identifier and spuriously fail the match. The pattern
    # requires a leading TYPE identifier and at least one '*', so a pointer
    # dereference like "(*p)" (no leading letter) is left untouched. General and
    # cannot create a false match (it only removes a type annotation).
    _cast = re.compile(r'^\(\s*[A-Za-z_][\w\s]*?\*+\s*\)\s*')
    gt_obj_raw = _cast.sub('', gt_obj_raw.strip('`').strip()).strip()
    parsed_obj_raw = _cast.sub('', parsed_obj_raw.strip('`').strip()).strip()
    if not (gt_obj_raw and parsed_obj_raw):
        return None

    def _base_ident(s):
        m = re.search(r'[A-Za-z_][A-Za-z0-9_]*', s.strip().strip('`').strip())
        return m.group(0).lower() if m else ""

    def _parts(s):
        return [p.lower() for p in re.split(r'->|\.|\[|\]|\(|\)|\s', s.strip().strip('`'))
                if re.match(r'[A-Za-z_]', p)]

    gp, pp = _parts(gt_obj_raw), _parts(parsed_obj_raw)

    # Primary rule: root identifier must match (case-insensitive — the model writes
    # `actions` where GT records the field `Actions`). When BOTH name a specific
    # struct member, the leaf field must also match (data->multi_easy vs
    # data->state.range are different objects); naming only the root is accepted.
    pb, gb = _base_ident(parsed_obj_raw), _base_ident(gt_obj_raw)
    if pb and gb and pb == gb:
        if len(gp) > 1 and len(pp) > 1 and gp[-1] != pp[-1]:
            return False
        return True

    # Member<->bare aliasing: the model frequently names just the field or a
    # parameter alias (e.g. `actions`) while GT names the full container path
    # (e.g. `parserrec->Actions`), or vice-versa. Accept when exactly one side is a
    # bare identifier and it equals the other side's leaf field (case-insensitive).
    if gp and pp and (len(gp) == 1) != (len(pp) == 1):
        bare = gp[0] if len(gp) == 1 else pp[0]
        leaf = pp[-1] if len(gp) == 1 else gp[-1]
        if bare == leaf:
            return True

    return False


def grade_object(findings, gt_entries):
    """Object-only grade, independent of line correctness.

    'OK'  — some finding's object matches a GT freed_object (root + leaf rules)
    'x'   — GT names an object but no finding's object matches it
    '?'   — GT names an object but no finding named one
    '-'   — GT records no freed_object (nothing to grade against)
    """
    gt_objs = [g.get("freed_object") for g in gt_entries if g.get("freed_object")]
    if not gt_objs:
        return "-"
    objs = [f.get("object") for f in findings if (f.get("object") or "").strip()]
    if not objs:
        return "?"
    for o in objs:
        if any(object_match(o, g) for g in gt_objs):
            return "OK"
    return "x"


def grade_line(findings, gt_entries):
    """Line-only grade, independent of object correctness.

    Reports the smallest distance between any line the model cited (freed/used)
    and any GT line (freed/used):
      'OK'   — a cited line lands exactly on a GT line
      '~N'   — closest cited line is N within LINE_TOLERANCE of a GT line
      'xN'   — closest cited line is N>tolerance away (right bug? wrong line)
      '?'    — GT has line info but the model cited no line
      '-'    — GT has no line info to grade against
    """
    gt_lines = sorted({l for g in gt_entries
                       for l in (g.get("freed_line"), g.get("used_line"))
                       if l is not None})
    if not gt_lines:
        return "-"
    deltas = []
    for f in findings:
        if not f.get("detected"):
            continue
        for p in (f.get("freed_line"), f.get("used_line")):
            if p is not None:
                deltas.append(min(abs(p - g) for g in gt_lines))
    if not deltas:
        return "?"
    best = min(deltas)
    if best == 0:
        return "OK"
    if best <= LINE_TOLERANCE:
        return f"~{best}"
    return f"x{best}"


def classify(parsed, gt_entries, parsed_findings=None):
    """Return (status, gt_match) where status ∈ {CORRECT, WRONG-OBJ, MISSED, MISSING, NO-GT}.

    Backward-compat: `parsed` is the single-finding dict (from tail parse). If
    `parsed_findings` is provided (multi-finding aware), CORRECT is returned when
    ANY finding matches the GT.
    """
    if parsed.get("detected") is None:
        return "MISSING", None, None
    if not gt_entries:
        return "NO-GT", None, None
    if parsed["detected"] is False:
        return "MISSED", None, None
    # Multi-finding path: scan every finding for a GT match. Return the matched
    # finding too, so callers can display the object that actually matched GT
    # (not whichever finding happens to be first in the verdict).
    candidates = parsed_findings if parsed_findings else [parsed]
    for f in candidates:
        for gt in gt_entries:
            if matches_gt(f, gt):
                return "CORRECT", gt, f
    # No full match. Separate the two failure modes the analyst cares about:
    #   WRONG-LINE — the model named the CORRECT freed object but cited a line the
    #                gates rejected. This is often a LATER, still-valid use of the
    #                same freed object (a genuine subsequent UAF when nothing
    #                between the free and that access reset/guarded the pointer),
    #                NOT a wrong detection.
    #   WRONG-OBJ  — object_match is False for every GT entry: the model named a
    #                different pointer than the one GT says was freed.
    obj_match_found = False
    for f in candidates:
        for gt in gt_entries:
            if object_match(f.get("object"), gt.get("freed_object")) is True:
                obj_match_found = True
                # B3 (opt-in): a later use of the same freed object with no
                # intervening safeguard is a genuine subsequent UAF -> CORRECT.
                if _CREDIT_SUBSEQUENT and _is_valid_subsequent_use(f, gt, f.get("_body")):
                    return "CORRECT", gt, f
    if obj_match_found:
        return "WRONG-LINE", None, None
    return "WRONG-OBJ", None, None


# Status priority for rolling per-function rows up to one status per CVE:
# any CORRECT function detects the CVE; otherwise a WRONG-OBJ verdict
# outranks MISSED (the model at least fired somewhere); NO-BODY/MISSING
# only apply when EVERY function of the CVE was a preprocessing/run gap.
CVE_STATUS_PRIORITY = ["CORRECT", "WRONG-LINE", "WRONG-OBJ", "MISSED", "NO-BODY", "MISSING"]


def rollup_cves(rows, gt, codebase_filter=None):
    """One row per (codebase, CVE) — the research counting unit.

    A CVE's status is the highest-priority status among its functions' rows.
    A function's row status is matched against ALL of that function's GT
    entries, so a function shared across CVEs (gnu_patch's another_hunk under
    two CVEs, libming's parseSWF_DOACTION under five) credits EVERY CVE it
    belongs to: each CVE ID is its own ground truth, and one finding that
    lands on the shared bug satisfies all of them. Multi-function CVEs roll
    up on the ANY-function rule (per-function counting would punish one
    architectural miss several times).
    """
    fn_status = {(r["codebase"], r["function"], r["lib"]): r["status"]
                 for r in rows}
    out = []
    for cb_key, info in gt.get("codebases", {}).items():
        if codebase_filter and cb_key != codebase_filter:
            continue
        for cve in info.get("cves", []):
            cve_id = cve.get("cve", "")
            libdir = libdir_for_cve(cb_key, cve_id)
            fns = []
            for f in cve.get("functions", []):
                if f not in fns:
                    fns.append(f)
            for al in cve.get("additional_locations", []):
                f = al.get("function")
                if f and f not in fns:
                    fns.append(f)
            sts = {fn: fn_status.get((cb_key, fn, libdir), "MISSING")
                   for fn in fns}
            status = next((s for s in CVE_STATUS_PRIORITY if s in sts.values()),
                          "MISSING")
            out.append({"codebase": cb_key, "cve": cve_id, "lib": libdir,
                        "status": status, "functions": sts})
    return out


def _signed(detected, gt):
    """Signed offset 'detected - gt' as '+10' / '-2' / '0'; '' if either is None."""
    if detected is None or gt is None:
        return ""
    d = detected - gt
    return f"+{d}" if d > 0 else str(d)


def _cve_entries_for_fn(cve, fn):
    """GT entries for one function WITHIN one CVE: its per-function
    additional_locations override (own file/lines) plus the top-level entry if
    the function is in the CVE's `functions` list. A CVE like libgd's
    CVE-2019-6978 pins gdImageWBMPPtr at 275/276 via additional_locations while
    its top-level is 135/136 — grading/reporting must use the per-fn lines."""
    entries = []
    for al in cve.get("additional_locations", []):
        if al.get("function") == fn:
            entries.append({
                "freed_at": al.get("freed_at", cve.get("freed_at", "")),
                "freed_line": al.get("freed_line"),
                "used_line": al.get("used_line"),
                "freed_object": al.get("freed_object") or cve.get("freed_object"),
                "freed_file": (al.get("freed_file") or _file_in(al.get("freed_at", ""))
                               or cve.get("freed_file") or _file_in(cve.get("freed_at", ""))),
                "used_file": (al.get("used_file") or _file_in(al.get("used_at", ""))
                              or cve.get("used_file") or _file_in(cve.get("used_at", ""))),
            })
    if fn in cve.get("functions", []):
        entries.append({
            "freed_at": cve.get("freed_at", ""),
            "freed_line": cve.get("freed_line"),
            "used_line": cve.get("used_line"),
            "freed_object": cve.get("freed_object"),
            "freed_file": cve.get("freed_file") or _file_in(cve.get("freed_at", "")),
            "used_file": cve.get("used_file") or _file_in(cve.get("used_at", "")),
        })
    return entries


def _entry_lines(e):
    return [l for l in (e.get("freed_line"), e.get("used_line")) if l is not None]


def _best_finding(findings, entries):
    """Detected finding whose cited lines are closest to ANY GT entry line."""
    det = [f for f in findings if f.get("detected")]
    if not det:
        return None
    gt_lines = [l for e in entries for l in _entry_lines(e)]
    if not gt_lines:
        return det[0]

    def dist(f):
        pl = [l for l in (f.get("freed_line"), f.get("used_line")) if l is not None]
        return min((abs(p - g) for p in pl for g in gt_lines), default=10**9)
    return min(det, key=dist)


def _closest_entry(entries, finding):
    """The GT entry whose lines best match the finding — used to report the
    'correct' line the finding was actually aiming at (avoids comparing a
    gdImageWBMPPtr finding at 276 against the top-level 135)."""
    if not entries:
        return {}
    if not finding:
        return entries[0]
    pl = [l for l in (finding.get("freed_line"), finding.get("used_line")) if l is not None]
    if not pl:
        return entries[0]

    def dist(e):
        el = _entry_lines(e)
        return min((abs(p - g) for p in pl for g in el), default=10**9)
    return min(entries, key=dist)


CSV_COLUMNS = [
    "codebase", "cve", "function", "file", "lib", "status", "src",
    "obj_grade", "correct_object", "detected_object", "wrong_object",
    "line_grade",
    "gt_freed_file", "correct_freed_line", "detected_freed_line", "freed_line_delta",
    "gt_used_file", "correct_used_line", "detected_used_line", "used_line_delta",
    "line_only_off", "confidence",
]


def write_csv(path, gt, output_dir, experiment, codebase_filter=None, only_ran=False):
    """Per-(codebase, CVE, function) CSV report.

    Columns separate the two failure axes the user cares about:
      * object:  correct_object (GT) vs detected_object; wrong_object is filled
        only when the model named an object that does NOT match GT.
      * lines:   correct_(freed|used)_line (GT) vs detected_(freed|used)_line,
        plus a SIGNED delta (e.g. +10 / -2) of how far the model's line is.
      * line_only_off: populated only when the object is right (or GT has none
        to grade) but a line is off — i.e. the model found the right bug/object
        and the *only* error is the line number. Holds the signed deltas.
    """
    verdict_cache = {}  # (lib, fn) -> (src, findings, primary)
    rows_out = []
    for cb_key, info in gt.get("codebases", {}).items():
        if codebase_filter and cb_key != codebase_filter:
            continue
        for cve in info.get("cves", []):
            cve_id = cve.get("cve", "")
            libdir = libdir_for_cve(cb_key, cve_id)
            fns = []
            for f in cve.get("functions", []):
                if f not in fns:
                    fns.append(f)
            for al in cve.get("additional_locations", []):
                f = al.get("function")
                if f and f not in fns:
                    fns.append(f)
            for fn in fns:
                ck = (libdir, fn)
                if ck not in verdict_cache:
                    src, txt = read_verdict(output_dir, libdir, fn, experiment)
                    _ffile = _func_file_map(libdir).get(fn)
                    _fbody = _func_body_map(libdir).get(fn)
                    findings = parse_verdicts(txt)
                    primary = parse_verdict(txt)
                    for _f in findings:
                        _f["file"] = _ffile
                        _f["_body"] = _fbody
                    primary["file"] = _ffile
                    primary["_body"] = _fbody
                    verdict_cache[ck] = (src, findings, primary)
                src, findings, primary = verdict_cache[ck]

                # only_ran: skip functions with no verdict (never executed).
                if only_ran and (src == "MISSING" or primary.get("detected") is None):
                    continue

                entries = _cve_entries_for_fn(cve, fn)
                grade_findings = findings if findings else [primary]
                og = grade_object(grade_findings, entries)
                lg = grade_line(grade_findings, entries)
                status, _, matched = classify(primary, gt_entries_for(gt, cb_key, fn),
                                               findings)
                best = matched or _best_finding(findings, entries) or primary
                best_gt = _closest_entry(entries, best)
                det_obj = (best.get("object") or "").strip()
                det_freed = best.get("freed_line")
                det_used = best.get("used_line")
                gt_freed = best_gt.get("freed_line")
                gt_used = best_gt.get("used_line")
                fd = _signed(det_freed, gt_freed)
                ud = _signed(det_used, gt_used)

                # "object correct (or no object in GT) but a line is off"
                obj_ok = og in ("OK", "-")
                line_off = lg.startswith("x") or lg.startswith("~")
                line_only = ""
                if obj_ok and line_off and best.get("detected"):
                    parts = []
                    if fd not in ("", "0"):
                        parts.append(f"free{fd}")
                    if ud not in ("", "0"):
                        parts.append(f"use{ud}")
                    line_only = " ".join(parts)

                rows_out.append({
                    "codebase": cb_key, "cve": cve_id, "function": fn,
                    "file": best.get("file") or primary.get("file") or "",
                    "lib": libdir,
                    "status": status, "src": src,
                    "obj_grade": og,
                    "correct_object": best_gt.get("freed_object") or cve.get("freed_object", "") or "",
                    "detected_object": det_obj,
                    "wrong_object": det_obj if og == "x" else "",
                    "line_grade": lg,
                    "gt_freed_file": best_gt.get("freed_file") or "",
                    "correct_freed_line": gt_freed if gt_freed is not None else "",
                    "detected_freed_line": det_freed if det_freed is not None else "",
                    "freed_line_delta": fd,
                    "gt_used_file": best_gt.get("used_file") or "",
                    "correct_used_line": gt_used if gt_used is not None else "",
                    "detected_used_line": det_used if det_used is not None else "",
                    "used_line_delta": ud,
                    "line_only_off": line_only,
                    "confidence": best.get("confidence", "") if best else "",
                })

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows_out)
    return len(rows_out)


def annotate_uaf_csv(cve_rows, filename="SpaceWarp UAF - uaf_data.csv"):
    """Add/update a 'verdict' column (correct/incorrect) on the SpaceWarp UAF CSV
    from the per-CVE rollup. 'correct' iff that CVE's status is CORRECT; every other
    status (WRONG-OBJ / WRONG-LINE / MISSED / MISSING / NO-BODY, or a CVE not yet
    run) is 'incorrect'. Matched by the CSV's 'CVE ID' column. No-op if the file is
    absent. Preserves all existing columns/rows; only the verdict column changes."""
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        return
    status = {r["cve"]: r["status"] for r in cve_rows}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header = rows[0]
    if "verdict" not in header:
        header.append("verdict")
    vidx = header.index("verdict")
    cidx = header.index("CVE ID") if "CVE ID" in header else 2
    n_correct = 0
    for r in rows[1:]:
        while len(r) < len(header):
            r.append("")
        st = status.get(r[cidx].strip())
        v = "correct" if st == "CORRECT" else "incorrect"
        r[vidx] = v
        n_correct += (v == "correct")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"Annotated {filename}: verdict column ({n_correct}/{len(rows) - 1} correct)",
          file=sys.stderr)


def _benchmark_map(filename="SpaceWarp UAF - uaf_data.csv"):
    """Map CVE ID -> provenance benchmark ('SpaceWarp' / 'Magma Benchmark' /
    'UAFBench') from the curated CSV's 'Benchmark' column. Empty if file absent."""
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        return {}
    m = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            cve = (row.get("CVE ID") or "").strip()
            bench = (row.get("Benchmark") or "").strip()
            if cve and bench:
                m[cve] = bench
    return m


def print_benchmark_breakdown(cve_rows):
    """Per-provenance-benchmark recall (SpaceWarp / Magma / UAFBench), keyed by the
    curated CSV's 'Benchmark' column. Same counting as the per-codebase table: a CVE
    is CORRECT iff its rollup status is CORRECT; 'analyzable' excludes MISSING/NO-BODY
    (preprocessing/extraction gaps, not model failures). No-op if the CSV is absent."""
    bmap = _benchmark_map()
    if not bmap:
        return
    from collections import Counter, OrderedDict
    order = ["SpaceWarp", "Magma Benchmark", "UAFBench"]
    by_bench = OrderedDict((b, []) for b in order)
    unknown = 0
    for r in cve_rows:
        b = bmap.get(r["cve"])
        if b is None:
            unknown += 1
            continue
        by_bench.setdefault(b, []).append(r["status"])
    print()
    print("By benchmark (provenance):")
    print(f"  {'benchmark':16s} {'correct':>7s} {'analyzable':>10s} {'all':>4s} {'recall':>16s}")
    print("  " + "-" * 58)
    for b, statuses in by_bench.items():
        if not statuses:
            continue
        ct = Counter(statuses)
        correct = ct.get("CORRECT", 0)
        allc = len(statuses)
        analyzable = allc - ct.get("MISSING", 0) - ct.get("NO-BODY", 0)
        pct = 100 * correct / max(analyzable, 1)
        print(f"  {b:16s} {correct:>7d} {analyzable:>10d} {allc:>4d} "
              f"{f'{correct}/{analyzable} ({pct:.0f}%)':>16s}")
    if unknown:
        print(f"  ({unknown} CVE(s) not found in the benchmark CSV — not attributed)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", default="output",
                    help="Root output dir produced by main_process_all.py (default: output)")
    ap.add_argument("--experiment", type=int, default=5,
                    help="Experiment number to inspect (default: 5)")
    ap.add_argument("--config", default="ground_truth_config.json",
                    help="Path to ground_truth_config.json")
    ap.add_argument("--codebase", help="Filter to a single GT codebase key (e.g. 'gm')")
    ap.add_argument("--csv", nargs="?", const="benchmark_report.csv", default=None,
                    metavar="PATH",
                    help="Write a per-(codebase,CVE,function) CSV report (object vs "
                         "detected, GT vs detected freed/used lines, signed line "
                         "deltas). Default path: benchmark_report.csv")
    ap.add_argument("--csv-only-ran", action="store_true",
                    help="In the CSV, include only functions that actually ran "
                         "(have a verdict); drop never-run MISSING rows.")
    ap.add_argument("--json", action="store_true",
                    help="Emit machine-readable JSON to stdout")
    ap.add_argument("--no-color", action="store_true",
                    help="Disable ANSI colour")
    ap.add_argument("--credit-subsequent-uses", action="store_true",
                    help="Credit a right-object/wrong-line finding as CORRECT when "
                         "it is a genuine LATER use of the same freed object with no "
                         "intervening safeguard (reassignment / null-check) between "
                         "the free and the cited use. Off by default (strict).")
    args = ap.parse_args()

    global _CREDIT_SUBSEQUENT
    _CREDIT_SUBSEQUENT = args.credit_subsequent_uses

    use_color = sys.stdout.isatty() and not args.no_color
    gt = json.load(open(args.config))

    rows = []
    # Iterate per (codebase, CVE, function) so the output-dir lookup can pick
    # the version-correct library per CVE via libdir_for_cve(). Display rows
    # are de-duped per (codebase, fn, libdir); the per-CVE roll-up credits a
    # CORRECT function to every CVE that lists it (see rollup_cves).
    seen_per_row = set()  # de-dup display rows when (codebase, fn, libdir) repeats across CVEs
    for cb_key, info in gt.get("codebases", {}).items():
        if args.codebase and cb_key != args.codebase:
            continue
        for cve in info.get("cves", []):
            cve_id = cve.get("cve", "")
            libdir = libdir_for_cve(cb_key, cve_id)
            fns = []
            for f in cve.get("functions", []):
                if f not in fns: fns.append(f)
            for al in cve.get("additional_locations", []):
                f = al.get("function")
                if f and f not in fns: fns.append(f)
            for fn in fns:
                key = (cb_key, fn, libdir)
                if key in seen_per_row:
                    continue
                seen_per_row.add(key)
                src, txt = read_verdict(args.output_dir, libdir, fn, args.experiment)
                _ffile = _func_file_map(libdir).get(fn)
                _fbody = _func_body_map(libdir).get(fn)
                parsed = parse_verdict(txt)
                parsed_findings = parse_verdicts(txt)
                parsed["file"] = _ffile
                parsed["_body"] = _fbody
                for _f in parsed_findings:
                    _f["file"] = _ffile
                    _f["_body"] = _fbody
                gt_entries = gt_entries_for(gt, cb_key, fn)
                # NO-BODY: the runner skipped this function because its source
                # body wasn't extracted by preprocessing. This is a data gap,
                # NOT a model failure — bucket it separately from MISSED so the
                # recall denominator isn't unfairly penalized.
                if txt and "REASON: SKIPPED — no source body" in txt:
                    status, gt_match, matched = "NO-BODY", None, None
                else:
                    status, gt_match, matched = classify(parsed, gt_entries, parsed_findings)
                # Object / line grades — independent of pass/fail, so a finding
                # that names the right object but cites the wrong line shows up
                # as obj=OK line=xN (rather than just WRONG-OBJ/MISSED).
                grade_findings = parsed_findings if parsed_findings else [parsed]
                obj_grade = grade_object(grade_findings, gt_entries)
                line_grade = grade_line(grade_findings, gt_entries)
                rows.append({
                    "codebase": cb_key, "lib": libdir, "function": fn,
                    "file": _ffile or "",
                    "cve_id": cve_id,
                    "obj_grade": obj_grade, "line_grade": line_grade,
                    # De-dup: a function listed both in a CVE's `functions`
                    # and its `additional_locations` (libgd CVE-2019-6978)
                    # yields two gt_entries for the same CVE id.
                    "cves": list(dict.fromkeys(g["cve"] for g in gt_entries)),
                    "source": src, "status": status,
                    # Show the object of the finding that actually matched GT
                    # (CORRECT); fall back to the primary parse otherwise.
                    "detected_object": (matched or parsed).get("object", ""),
                    "detected_freed_at": parsed.get("freed_at", ""),
                    "detected_used_at": parsed.get("used_at", ""),
                    "confidence": parsed.get("confidence", ""),
                    "gt_freed_at": (gt_match or {}).get("freed_at", ""),
                })

    cve_rows = rollup_cves(rows, gt, args.codebase)

    if args.csv:
        n = write_csv(args.csv, gt, args.output_dir, args.experiment, args.codebase,
                      only_ran=args.csv_only_ran)
        print(f"Wrote CSV report: {args.csv} ({n} rows)", file=sys.stderr)

    # Always emit the analyzable-CVE report to ran_report.csv on every run — ALL
    # codebases regardless of --codebase (so a per-codebase invocation still
    # regenerates the full file), only_ran=True to drop preprocessing/run gaps.
    try:
        rr = os.path.join(SCRIPT_DIR, "ran_report.csv")
        n_rr = write_csv(rr, gt, args.output_dir, args.experiment,
                         codebase_filter=None, only_ran=True)
        print(f"Wrote analyzable-CVE report: ran_report.csv ({n_rr} rows)", file=sys.stderr)
    except Exception as e:
        print(f"[!] could not write ran_report.csv: {e}", file=sys.stderr)

    # Annotate the SpaceWarp UAF CSV with a per-CVE verdict (correct/incorrect).
    # Only from a FULL run (no --codebase), so the full CSV is never written with
    # partial results.
    if not args.codebase:
        try:
            annotate_uaf_csv(cve_rows)
        except Exception as e:
            print(f"[!] could not annotate uaf_data.csv: {e}", file=sys.stderr)

    if args.json:
        # "cves" is the headline (one CVE = one ground truth);
        # "functions" is the per-function diagnostic detail.
        print(json.dumps({"cves": cve_rows, "functions": rows}, indent=2))
        return

    # Pretty table (per-function diagnostic detail). `obj`/`line` are the
    # independent grades: obj = did the model name the right freed object,
    # line = how close its cited line is to ground truth (see grade_object /
    # grade_line). They let you tell "right bug, wrong line" (obj=OK line=xN)
    # apart from "wrong object entirely".
    print(f"{'codebase':14s} {'function':30s} {'file':16s} {'src':6s} {'status':9s} "
          f"{'obj':4s} {'line':6s} {'object':22s} {'CVE'}")
    print("-" * 150)
    for r in rows:
        st = r["status"]
        c = {"CORRECT": GREEN, "WRONG-LINE": YELLOW, "WRONG-OBJ": YELLOW,
             "MISSED": RED, "MISSING": DIM, "NO-GT": DIM}.get(st, "")
        lg = r["line_grade"]
        lc = GREEN if lg == "OK" else (YELLOW if lg.startswith("~") else
                                       (RED if lg.startswith("x") else DIM))
        og = r["obj_grade"]
        oc = GREEN if og == "OK" else (RED if og == "x" else DIM)
        print(f"{r['codebase']:14s} {r['function']:30s} {(r.get('file') or '')[:16]:16s} {r['source']:6s} "
              f"{colour(st, c, use_color):9s} "
              f"{colour(og, oc, use_color):4s} "
              f"{colour(lg, lc, use_color):6s} "
              f"{r['detected_object'][:22]:22s} "
              f"{', '.join(r['cves'])}")
    print("-" * 150)

    # Per-codebase summary — counted in CVEs (one CVE = one ground truth).
    # A CVE's status is the ANY-function rollup from rollup_cves(): CORRECT
    # if any of its functions matched GT, else the highest-priority status
    # among its functions (WRONG-OBJ > MISSED > NO-BODY > MISSING).
    from collections import Counter
    print()
    print(f"{'codebase':14s} {'correct':>9s} {'wrong-obj':>9s} {'wrong-ln':>9s} "
          f"{'missed':>7s} {'missing':>8s} {'nobody':>7s} {'cves':>6s}")
    grand = {"CORRECT": 0, "WRONG-OBJ": 0, "WRONG-LINE": 0, "MISSED": 0,
             "MISSING": 0, "NO-BODY": 0}
    by_cb_cve = {}
    for r in cve_rows:
        by_cb_cve.setdefault(r["codebase"], []).append(r["status"])
    for cb, statuses in by_cb_cve.items():
        ct = Counter(statuses)
        for k in grand: grand[k] += ct.get(k, 0)
        print(f"{cb:14s} {ct.get('CORRECT', 0):>9d} {ct.get('WRONG-OBJ', 0):>9d} "
              f"{ct.get('WRONG-LINE', 0):>9d} {ct.get('MISSED', 0):>7d} "
              f"{ct.get('MISSING', 0):>8d} {ct.get('NO-BODY', 0):>7d} {len(statuses):>6d}")
    print("-" * 77)
    n_cves = len(cve_rows)
    print(f"{'TOTAL':14s} {grand['CORRECT']:>9d} {grand['WRONG-OBJ']:>9d} "
          f"{grand['WRONG-LINE']:>9d} {grand['MISSED']:>7d} {grand['MISSING']:>8d} "
          f"{grand['NO-BODY']:>7d} {n_cves:>6d}")
    if _CREDIT_SUBSEQUENT:
        print("\n*** --credit-subsequent-uses ON: right-object/wrong-line findings "
              "that are\n    genuine later uses of the same freed object (no "
              "intervening safeguard) are\n    counted as CORRECT. Numbers below are "
              "NOT the strict baseline. ***")
    if n_cves:
        # "analyzable" excludes CVEs where EVERY function was MISSING (never
        # ran) or NO-BODY (preprocessing gap) — those aren't model failures.
        analyzable = n_cves - grand["MISSING"] - grand["NO-BODY"]
        print(f"\nRecall (correct / analyzable CVEs): "
              f"{grand['CORRECT']}/{analyzable}  "
              f"({100*grand['CORRECT']/max(analyzable,1):.0f}%)")
        print(f"Recall (correct / all CVEs):        "
              f"{grand['CORRECT']}/{n_cves}  ({100*grand['CORRECT']/n_cves:.0f}%)")
        if grand["NO-BODY"] or grand["MISSING"]:
            print(f"\nNote: {grand['NO-BODY']} NO-BODY + {grand['MISSING']} MISSING "
                  f"CVEs are preprocessing/extraction gaps (not model failures); "
                  f"excluded from the analyzable denominator.")
        missed_cves = sorted(f"{r['codebase']}:{r['cve']}" for r in cve_rows
                             if r["status"] in ("WRONG-OBJ", "WRONG-LINE", "MISSED"))
        if missed_cves:
            print(f"Undetected analyzable CVEs ({len(missed_cves)}): "
                  + ", ".join(missed_cves))
        # Recall split by the dataset's provenance benchmark (SpaceWarp / Magma /
        # UAFBench) from the curated CSV — the "by benchmark" view for the paper.
        print_benchmark_breakdown(cve_rows)
        # Function-level numbers retained as a diagnostic only — the
        # research counting unit is the CVE.
        fn_ct = Counter(r["status"] for r in rows)
        fn_runnable = len(rows) - fn_ct.get("MISSING", 0) - fn_ct.get("NO-BODY", 0)
        print(f"\n[diagnostic] function-level: "
              f"{fn_ct.get('CORRECT', 0)}/{fn_runnable} analyzable function "
              f"rows CORRECT ({len(rows)} rows total)")


if __name__ == "__main__":
    main()
