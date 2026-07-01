#!/usr/bin/env python3
"""Canonical membership + denominator oracle for the final 30-CVE benchmark.

The paper's benchmark is 30 CVEs = 28 full-codebase core + 2 full-codebase
extension (curl 8.18 / CVE-2026-3805, libzip / CVE-2017-12858). All 30 are
analyzed at full-codebase scale (binutils component-scoped). This module is the
SINGLE source of that membership, derived at runtime from the baseline TP index
(the same prompt list every tool was scored on) plus the libzip extension row
(libzip is a known miss, never in the detected TP index), so it cannot drift
from a hand-maintained list:

    membership = tp/index.csv - EXCLUDED_SEQ {2,3,4,7,8}  (target-only/dropped)
                 + EXTRA_ROWS (libzip, the hard-case extension miss)
                 (extension = EXTENSION_SEQ {10,99} = curl 8.18 + libzip)

Per-CVE LOC / nfunc / libdir denominators come from doc/benchmark_table.json
(38 records, each carries loc+nfunc+libdir), which is far richer than
ground_truth_config.json's 5-entry default_loc.

No scoring lives here. self_check() fails loud on any drift (count, held-out,
gm-resolves-to-its-2-CVEs, libdir agreement with the scorer's router), so the
GT-scope bug that scored graphicsmagick 2/4 instead of 2/2 can never silently
return.

    python3 benchmark30.py            # print the 30 + run self_check
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_CSV = os.path.join(HERE, "baselines", "web_test_functions", "tp", "index.csv")
BENCH_TABLE = os.path.join(HERE, "doc", "benchmark_table.json")

# --- the only hardcoded provenance (each commented with its index seq) ---
# Excluded from the final benchmark: target-only / too large for full-codebase
# scale (fail C6). seq 2 ffmpeg new_stream_audio, seq 3 ffmpeg rkmpp_retrieve_frame,
# seq 4 ffmpeg process_frame_obj (CVE-2025-59734, dropped: ffmpeg too large to
# sweep), seq 7 imagemagick Magick::Options::fontFamily, seq 8 openssl state_machine.
EXCLUDED_SEQ = {2, 3, 4, 7, 8}
# Full-codebase extension (the "+2" beyond the 28 core). Both are swept at
# full-codebase scale, not target-mode. seq 10 curl smb_parse_url_path
# (CVE-2026-3805, post-Dec-2023 cutoff -> contamination probe, DETECTED); seq 99
# libzip _zip_dirent_read (CVE-2017-12858, an honest double-free MISS).
EXTENSION_SEQ = {10, 99}
# libzip is a known miss and was never in the detected TP index, so it is supplied
# here as a synthetic index row (seq 99) processed identically to a real one.
EXTRA_ROWS = [{
    "seq": "99", "codebase": "libzip", "cve": "CVE-2017-12858",
    "function": "_zip_dirent_read", "type": "Double-free",
    "freed_line": "572", "used_line": "583",
}]

# index.csv codebase label -> ground_truth_config.json codebase key.
INDEX_CB_TO_GTKEY = {
    "CUPS": "cups",
    "FFmpeg": "ffmpeg",
    "GraphicsMagick": "graphicsmagick",
    "ImageMagick": "imagemagick",
    "OpenSSL": "openssl",
    "curl": "curl",
    "libgd": "libgd",
    "libming": "libming",
    "libpng": "libpng",
    "lrzip": "lrzip",
    "shapelib": "shapelib",
    "GNU Recutils": "recutils",
    "GNU patch": "gnu_patch",
    "NASM": "nasm",
    "binutils": "binutils",
    "bzip2": "bzip2",
    "jpegoptim": "jpegoptim",
    "libzip": "libzip",
}


def _bench_records():
    """cve -> {libdir, loc, nfunc, det} from doc/benchmark_table.json."""
    recs = json.load(open(BENCH_TABLE))["records"]
    return {r["cve"]: r for r in recs}


def _index_rows():
    with open(INDEX_CSV, newline="") as fh:
        return list(csv.DictReader(fh))


def membership():
    """Ordered list of the 30 benchmark members.

    Each dict: seq, cb_key, cve, function, type, freed_line, used_line,
    held_out (bool), full_codebase (bool), libdir, loc, nfunc.
    """
    recs = _bench_records()
    out = []
    for r in _index_rows() + EXTRA_ROWS:
        seq = int(r["seq"])
        if seq in EXCLUDED_SEQ:
            continue
        cve = r["cve"].strip()
        cb_key = INDEX_CB_TO_GTKEY.get(r["codebase"].strip(), r["codebase"].strip())
        br = recs.get(cve, {})

        def _int(v):
            v = str(v).strip()
            return int(v) if v.lstrip("-").isdigit() else None

        out.append({
            "seq": seq,
            "cb_key": cb_key,
            "cve": cve,
            "function": r["function"].strip(),
            "type": r["type"].strip(),
            "freed_line": _int(r.get("freed_line", "")),
            "used_line": _int(r.get("used_line", "")),
            "held_out": seq in EXTENSION_SEQ,
            "full_codebase": seq not in EXTENSION_SEQ,
            "libdir": br.get("libdir"),
            "loc": br.get("loc"),
            "nfunc": br.get("nfunc"),
        })
    return out


_MEM = membership()

MEMBER_KEYS = {(m["cb_key"], m["cve"]) for m in _MEM}
FULL_KEYS = {(m["cb_key"], m["cve"]) for m in _MEM if m["full_codebase"]}
HELD_OUT_KEYS = {(m["cb_key"], m["cve"]) for m in _MEM if m["held_out"]}
SEQ_TO_CVE = {m["seq"]: m["cve"] for m in _MEM}
CVE_TO_SEQ = {m["cve"]: m["seq"] for m in _MEM}

# libdir -> loc / nfunc (per the libdir actually swept; multi-version codebases
# carry one entry per version that appears in the benchmark).
LIBDIR_LOC = {m["libdir"]: m["loc"] for m in _MEM if m["libdir"]}
LIBDIR_NFUNC = {m["libdir"]: m["nfunc"] for m in _MEM if m["libdir"]}


def self_check():
    """Fail loud on any drift. Returns 'ok' or raises AssertionError."""
    import check_benchmark_results as C
    n = len(_MEM)
    assert n == 30, f"expected 30 members, got {n}"
    assert len(FULL_KEYS) == 28, f"expected 28 core, got {len(FULL_KEYS)}"
    assert len(HELD_OUT_KEYS) == 2, f"expected 2 extension, got {len(HELD_OUT_KEYS)}"
    # The classic GT-scope bug: graphicsmagick has 4 GT CVEs but only 2 belong.
    gm = {cve for (cb, cve) in MEMBER_KEYS if cb == "graphicsmagick"}
    assert gm == {"CVE-2017-11403", "CVE-2019-19950"}, f"gm membership wrong: {gm}"
    recs = _bench_records()
    for m in _MEM:
        assert m["cve"] in recs, f"{m['cve']} missing from benchmark_table.json"
        assert m["libdir"], f"{m['cve']} has no libdir"
        # Cross-check libdir against the scorer's router so the two never diverge.
        routed = C.libdir_for_cve(m["cb_key"], m["cve"])
        assert routed == m["libdir"], (
            f"libdir disagreement for {m['cve']}: table={m['libdir']} router={routed}")
        assert m["loc"] and m["nfunc"], f"{m['cve']} missing loc/nfunc"
    # the extension must be exactly curl 8.18 (detected) + libzip (missed)
    assert HELD_OUT_KEYS == {("libzip", "CVE-2017-12858"), ("curl", "CVE-2026-3805")}, \
        f"extension wrong: {HELD_OUT_KEYS}"
    return "ok"


def _summary():
    from collections import Counter
    by_cb = Counter(m["cb_key"] for m in _MEM)
    n_uaf = sum(1 for m in _MEM if m["type"].upper().startswith("UAF"))
    n_df = sum(1 for m in _MEM if "double" in m["type"].lower())
    return by_cb, n_uaf, n_df


if __name__ == "__main__":
    print(f"Final benchmark: {len(_MEM)} CVEs "
          f"({len(FULL_KEYS)} full-codebase + {len(HELD_OUT_KEYS)} held-out)")
    print(f"{'seq':>3} {'cb_key':14} {'cve':18} {'type':12} {'libdir':18} "
          f"{'loc':>8} {'nfunc':>6} mode")
    for m in _MEM:
        mode = "HELD-OUT" if m["held_out"] else "full"
        print(f"{m['seq']:>3} {m['cb_key']:14} {m['cve']:18} {m['type']:12} "
              f"{str(m['libdir']):18} {str(m['loc']):>8} {str(m['nfunc']):>6} {mode}")
    by_cb, n_uaf, n_df = _summary()
    print(f"\nBy type: {n_uaf} UAF, {n_df} double-free")
    print(f"Distinct GT codebases: {len(by_cb)}")
    print(f"self_check: {self_check()}")
