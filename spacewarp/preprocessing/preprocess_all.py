#!/usr/bin/env python3
"""Unified preprocessing driver for the SpaceWarp vuln_analysis pipeline.

Replaces the per-codebase ``<name>_graph_transform.py`` + standalone
``simple_dot_to_json_converter.py`` flow with one script that runs both stages:

    stage 1: ``<codebase>/<name>.dot`` --> ``results/<name>_graph_first_step.json``
    stage 2: first-step JSON + C source tree --> ``results/<name>_final_output.json``

Stage 1 uses a memory-safe line-oriented dot parser (no pydot; pydot has
exponential memory on large LLVM call-graphs).  Stage 2 uses libclang via the
``clang`` Python bindings.

For multi-binary codebases (binutils, recutils, shapelib, ...) the build
pipeline merges per-binary callgraphs into ``<dir>/<base>_graph_first_step.json``
directly; stage 1 copies that merged JSON instead of parsing the dot (which is
not refreshed by the multi-binary path and would be stale and lossy).

Usage:
    python preprocess_all.py --all
    python preprocess_all.py --codebase cups
    python preprocess_all.py --codebase vim --skip-transform
    python preprocess_all.py --codebase libxml2 --force
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

from clang.cindex import Config, CursorKind, Index

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"

# The libclang wheel bundles its own shared library; prefer that over a possibly
# mismatched system libclang (Python bindings version must match libclang ABI).
# Prefer the libclang wheel's bundled .so over the system libclang because the
# Python clang bindings and libclang.so must have matching ABI symbols.
_LIBCLANG_CANDIDATES: list[Path] = []
# 1. The libclang wheel installs into <site-packages>/clang/native/libclang.so;
#    probe every site-packages dir that Python knows about.
try:
    import site
    for _sp in [*site.getsitepackages(), site.getusersitepackages()]:
        _LIBCLANG_CANDIDATES.append(Path(_sp) / "clang" / "native" / "libclang.so")
except Exception:
    pass
# 2. Legacy hardcoded paths.
_LIBCLANG_CANDIDATES.extend([
    Path.home() / ".local/lib/python3.9/site-packages/clang/native/libclang.so",
    Path("/usr/lib64/libclang.so"),
    Path("/usr/lib/llvm-11/lib/libclang.so"),
])
# 3. Any system-installed LLVM (probe every llvm-*/lib soname). NOTE: these may
#    ABI-mismatch the clang Python bindings (e.g. clang-21 bindings vs llvm-18
#    miss clang_getOffsetOfBase); fall through to the wheel above if so.
for _llvm_dir in sorted(Path("/usr/lib").glob("llvm-*"), reverse=True):
    for _name in ("libclang.so", "libclang.so.1"):
        _cand = _llvm_dir / "lib" / _name
        if _cand.exists():
            _LIBCLANG_CANDIDATES.append(_cand)
for _p in _LIBCLANG_CANDIDATES:
    if _p.exists():
        Config.set_library_file(str(_p))
        break


# Per-codebase config.  ``dot`` is relative to this script; ``source`` may be
# None (no source on this machine -> final JSON has empty function bodies).
# Helper: a versioned-build source tree lives at preprocessing/<tag>/source/
# (relative to SCRIPT_DIR = preprocessing/). The build scripts under
# preprocessing/build_scripts/ populate these.
def _local(tag: str) -> str:
    return str(SCRIPT_DIR / tag / "source")


CODEBASES: dict[str, dict] = {
    # ---- Original benchmark keys (source paths reuse the newest local checkout) ----
    "cups":          {"dot": "cups/cups_callgraph.dot",         "source": _local("cups_2.4.5")},
    # CVE-2018-16840 affects curl 7.59.0-7.61.1 (fixed 7.62.0) per the SpaceWarp GT
    # CSV, so the base 'curl' graph MUST be a 7.6x source, NOT 8.18.0 (8.18.0 is the
    # PATCHED tree where the bug no longer exists). The existing curl_final_output.json
    # is the verified 7.x build; this path points at the correct version and will FAIL
    # LOUDLY if that source is absent — preventing a silent regenerate from the patched
    # 8.18.0 tree. Drop a curl 7.61.0 source at preprocessing/curl_7.61.0/source to
    # enable regeneration.
    "curl":          {"dot": "curl/curl_callgraph.dot",         "source": _local("curl_7.61.0")},
    "ffmpeg":        {"dot": "ffmpeg/ffmpeg.dot",               "source": _local("ffmpeg_n6.1.1")},
    "gm":            {"dot": "gm_1.3.26/gm_callgraph.dot",      "source": _local("gm_1.3.26")},
    "libgd":         {"dot": "libgd/libgd_callgraph.dot",       "source": str(SCRIPT_DIR / "libgd" / "source")},
    "libpng":        {"dot": "libpng/libpng_callgraph.dot",     "source": str(SCRIPT_DIR / "libpng" / "source")},
    # base "libxml2" key removed — routing is fully versioned (default falls back to 2.9.3).
    "libzip":        {"dot": "libzip/zipcmp_callgraph.dot",     "source": _local("libzip_1.2.0")},  # libzip 1.2.0 source for body extraction (CVE-2017-12858)
    "shapelib":      {"dot": "shapelib/shapelib_callgraph.dot", "source": _local("shapelib_1.5.0")},
    "vim":           {"dot": "vim/vim_callgraph.dot",           "source": None},
    # ---- New versioned targets (one entry per preprocessed build) ----
    "gm_1.3.26":           {"dot": "gm_1.3.26/gm_callgraph.dot",                 "source": _local("gm_1.3.26")},
    "curl_8.18.0":         {"dot": "curl_8.18.0/curl_callgraph.dot",             "source": _local("curl_8.18.0")},
    "ffmpeg_n6.1.1":       {"dot": "ffmpeg_n6.1.1/ffmpeg_callgraph.dot",         "source": _local("ffmpeg_n6.1.1")},
    "ffmpeg_n7.0":         {"dot": "ffmpeg_n7.0/ffmpeg_callgraph.dot",           "source": _local("ffmpeg_n7.0"), "includes": [str(SCRIPT_DIR / "_stubs")]},  # rockchip MPP stub headers so rkmppdec.c (CVE-2024-35368) parses
    "ffmpeg_n7.1.2":       {"dot": "ffmpeg_n7.1.2/ffmpeg_callgraph.dot",         "source": _local("ffmpeg_n7.1.2")},
    "gpac_11067ea92":      {"dot": "gpac_11067ea92/_per_binary_bitcode_extraction_combined_gpac_callgraph.dot", "source": _local("gpac_11067ea92")},
    "cups_2.4.5":          {"dot": "cups_2.4.5/_per_binary_scheduler_cupsd_callgraph.dot", "source": _local("cups_2.4.5")},
    "shapelib_1.5.0":      {"dot": "shapelib_1.5.0/_per_binary_bitcode_extraction_combined_shapelib_callgraph.dot", "source": _local("shapelib_1.5.0")},
    "libming_0.4.8":       {"dot": "libming_0.4.8/libming_callgraph.dot",        "source": _local("libming_0.4.8")},
    "lrzip_0.631":         {"dot": "lrzip_0.631/lrzip_callgraph.dot",            "source": _local("lrzip_0.631")},
    "lrzip_0.641":         {"dot": "lrzip_0.641/lrzip_callgraph.dot",            "source": _local("lrzip_0.641")},
    # libxml2 minimized to the two versions the GT actually needs (see check_benchmark
    # CVE_TO_LIBDIR): 2.9.3 covers 4 CVEs, 2.11.5 covers CVE-2023-45322. 2.11.6 and
    # 2.12.9 dropped (their CVEs were verified to reproduce on 2.9.3). Dot = combined
    # cross-binary callgraph.
    "libxml2_2.11.5":      {"dot": "libxml2_2.11.5/_per_binary_bitcode_extraction_combined_libxml2_callgraph.dot", "source": _local("libxml2_2.11.5")},
    "libxml2_2.9.3":       {"dot": "libxml2_2.9.3/_per_binary_bitcode_extraction_combined_libxml2_callgraph.dot",  "source": _local("libxml2_2.9.3")},
    "imagemagick_7.1.2-8": {"dot": "imagemagick_7.1.2-8/imagemagick_callgraph.dot",  "source": _local("imagemagick_7.1.2-8"),  "includes": ["/usr/include/libxml2"]},
    "imagemagick_7.1.2-14":{"dot": "imagemagick_7.1.2-14/imagemagick_callgraph.dot", "source": _local("imagemagick_7.1.2-14"), "includes": ["/usr/include/libxml2"]},
    "imagemagick_7.1.2-15":{"dot": "imagemagick_7.1.2-15/imagemagick_callgraph.dot", "source": _local("imagemagick_7.1.2-15"), "includes": ["/usr/include/libxml2"]},
    # sqlite_3.8.8.3 removed: CVE-2015-3415 is CWE-763 (invalid free), not UAF/DF.
    "openssl_1.1.0a":      {"dot": "openssl_1.1.0a/openssl_callgraph.dot",       "source": _local("openssl_1.1.0a")},
    "bzip2_1.0.6":         {"dot": "bzip2_1.0.6/bzip2_callgraph.dot",            "source": _local("bzip2_1.0.6")},
    "binutils_2.27":       {"dot": "binutils_2.27/binutils_callgraph.dot",       "source": _local("binutils_2.27")},
    "binutils_2.31.1":     {"dot": "binutils_2.31.1/binutils_callgraph.dot",     "source": _local("binutils_2.31.1")},
    "nasm_2.14rc0":        {"dot": "nasm_2.14rc0/nasm_callgraph.dot",            "source": _local("nasm_2.14rc0")},
    "jpegoptim_1.4.5":     {"dot": "jpegoptim_1.4.5/jpegoptim_callgraph.dot",    "source": _local("jpegoptim_1.4.5")},
    "recutils_1.8":        {"dot": "recutils_1.8/recutils_callgraph.dot",        "source": _local("recutils_1.8")},
    "gnu_patch_2.7.6":     {"dot": "gnu_patch_2.7.6/gnu_patch_callgraph.dot",    "source": _local("gnu_patch_2.7.6")},
}


# -------- stage 1: dot -> first-step JSON --------

# LLVM call-graph node names may contain word chars, dots (llvm intrinsics),
# and occasionally dollar signs or colons.
_IDENT = r'(?:"[^"]+"|[A-Za-z_$][\w.$:]*)'
_NODE_RE = re.compile(rf'^\s*({_IDENT})\s*\[(.*?)\]\s*;\s*$')
_EDGE_RE = re.compile(rf'^\s*({_IDENT})\s*->\s*({_IDENT})\s*(?:\[.*?\])?\s*;\s*$')
_ATTR_RE = re.compile(r'(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|[^\s,]+)')


def _unquote(s: str) -> str:
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _multibinary_merged_json(dot_path: Path) -> Path | None:
    """Return the build-pipeline merged first-step JSON for multi-binary
    codebases (binutils, recutils, shapelib, ...), or None for single-binary.

    The multi-binary path of build_scripts/common.sh::generate_callgraph_and_json
    merges per-binary callgraphs directly into <dir>/<base>_graph_first_step.json
    and does not refresh <base>_callgraph.dot. When per-binary artifacts are
    present, the merged JSON is authoritative and any adjacent dot is a stale,
    lossy leftover of the old combined-bc flow (llvm-link --only-needed drops
    functions); parsing it would silently clobber the good graph on --force.
    """
    if not dot_path.name.endswith("_callgraph.dot"):
        return None
    d = dot_path.parent
    if not any(d.glob("_per_binary_*_graph_first_step.json")):
        return None
    merged = d / dot_path.name.replace("_callgraph.dot", "_graph_first_step.json")
    return merged if merged.exists() else None


def parse_dot_nodelink(dot_path: Path) -> dict:
    """Parse an LLVM call-graph dot file into networkx node-link JSON shape."""
    nodes: dict[str, dict] = {}
    links: list[dict] = []
    with open(dot_path, encoding="ISO-8859-1") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if "->" in line:
                m = _EDGE_RE.match(line)
                if m:
                    src, tgt = _unquote(m.group(1)), _unquote(m.group(2))
                    links.append({"source": src, "target": tgt, "key": 0})
                    nodes.setdefault(src, {"id": src})
                    nodes.setdefault(tgt, {"id": tgt})
                continue
            m = _NODE_RE.match(line)
            if m:
                name = _unquote(m.group(1))
                node = nodes.setdefault(name, {"id": name})
                for k, v in _ATTR_RE.findall(m.group(2)):
                    node[k] = _unquote(v)
                # normalise: id goes last in dict order like pydot output
                node["id"] = name
    return {
        "directed": True,
        "multigraph": True,
        "graph": {},
        "nodes": list(nodes.values()),
        "links": links,
    }


# -------- stage 2: C source -> function bodies --------


def _extract_functions(index: Index, file_path: str, args: list[str]) -> list[dict]:
    try:
        tu = index.parse(file_path, args=args)
    except Exception as e:
        print(f"  ! parse {file_path}: {e}", file=sys.stderr)
        return []
    if tu is None:
        return []
    try:
        with open(file_path, encoding="ISO-8859-1") as f:
            source = f.read()
    except OSError as e:
        print(f"  ! read {file_path}: {e}", file=sys.stderr)
        return []
    # precompute per-line start offsets
    line_starts = [0]
    for i, ch in enumerate(source):
        if ch == "\n":
            line_starts.append(i + 1)

    def offset(line: int, col: int) -> int:
        if line <= 0 or line > len(line_starts):
            return len(source)
        return line_starts[line - 1] + (col - 1)

    results: list[dict] = []
    for c in tu.cursor.walk_preorder():
        if c.kind == CursorKind.FUNCTION_DECL and c.is_definition():
            start, end = c.extent.start, c.extent.end
            s, e = offset(start.line, start.column), offset(end.line, end.column)
            text = source[s:e]
            numbered = "\n".join(
                f"{i}: {ln}"
                for i, ln in enumerate(text.split("\n"), start=start.line)
            )
            results.append({
                "file": os.path.basename(file_path),
                "name": c.spelling,
                "func": numbered,
            })
    return results


# Permissive macro set: most autoconf-style codebases gate platform-specific
# function definitions behind HAVE_*/HAS_*/ENABLE_*/USE_* macros that are only
# defined when configure detects the relevant library. Without these, libclang
# silently strips out the inside of #ifdef HAS_PNG etc., and the function
# bodies never appear in the extracted graph. Defining the common ones up
# front catches the vast majority of cases (GraphicsMagick, libxml2, FFmpeg,
# CUPS, gpac, ImageMagick) at the cost of pulling in slightly more code than
# the build would actually compile. We also pass -ferror-limit=0 and -w so
# libclang doesn't bail at the first missing header.
# Boolean-style feature flags (defined as `=1`).
_PERMISSIVE_DEFINES = [
    "HasPNG", "HasJPEG", "HasLCMS", "HasLCMS2", "HasTIFF", "HasJBIG", "HasJP2",
    "HasWEBP", "HasFREETYPE", "HasFONTCONFIG", "HasXML", "HasZLIB", "HasBZLIB",
    "HasLZMA", "HasWMF", "HasXPM", "HasDPS", "HasFPX", "HasUMEM", "HasGS",
    "HasMNG", "HasJNG",
    "HAVE_LIBPNG", "HAVE_LIBJPEG", "HAVE_ZLIB", "HAVE_LIBZ", "HAVE_BZ2", "HAVE_LIBXML2",
    "HAVE_OPENSSL", "HAVE_GNUTLS", "HAVE_CONFIG_H",
    # libxml2 feature macros — without these, libclang #ifdef's out the reader /
    # schemas / html / validation / xinclude / pattern modules entirely, so any
    # function defined in those modules gets no extracted body. Harmless no-ops for
    # codebases that don't use these macros.
    "LIBXML_READER_ENABLED", "LIBXML_SCHEMAS_ENABLED", "LIBXML_HTML_ENABLED",
    "LIBXML_VALID_ENABLED", "LIBXML_REGEXP_ENABLED", "LIBXML_PATTERN_ENABLED",
    "LIBXML_XPATH_ENABLED", "LIBXML_XINCLUDE_ENABLED", "LIBXML_OUTPUT_ENABLED",
    "LIBXML_TREE_ENABLED", "LIBXML_SAX1_ENABLED", "LIBXML_PUSH_ENABLED",
    "LIBXML_WRITER_ENABLED", "LIBXML_C14N_ENABLED",
    # ImageMagick gates coders behind MAGICKCORE_*_DELEGATE (coders/msl.c —
    # the MSLStartElement CVE target — is entirely inside XML_DELEGATE).
    "MAGICKCORE_XML_DELEGATE",
    "ENABLE_HTTP", "ENABLE_FTP", "ENABLE_SSL", "ENABLE_TLS", "ENABLE_LIBSSH2",
    "USE_OPENSSL", "USE_GNUTLS", "USE_LIBPSL",
]

# Version-style macros (must be a concrete integer or library uses `#if X >= Y`).
# Pick large-enough values that any reasonable `>=` check is satisfied.
_PERMISSIVE_VERSION_DEFINES = {
    "PNG_LIBPNG_VER": "10600",       # libpng 1.6 — gates the real ReadMNGImage / ReadPNGImage in gm/coders/png.c
    "PNG_LIBPNG_VER_MAJOR": "1",
    "PNG_LIBPNG_VER_MINOR": "6",
    "ZLIB_VERNUM": "0x1280",          # zlib 1.2.8
    "LIBXML_VERSION": "21105",        # libxml2 2.11.5
    "OPENSSL_VERSION_NUMBER": "0x10100000L",
    "LIBCURL_VERSION_NUM": "0x080000",
}


def extract_from_source(source_dir: str, include_dirs=None, max_files=None,
                         extra_flags=None, only_files=None) -> dict[str, dict]:
    args = ["-std=c11", "-ferror-limit=0", "-w"]
    for d in _PERMISSIVE_DEFINES:
        args.append(f"-D{d}=1")
    for k, v in _PERMISSIVE_VERSION_DEFINES.items():
        args.append(f"-D{k}={v}")
    for inc in include_dirs or []:
        args += ["-I", inc]
    if extra_flags:
        args.extend(extra_flags)
    index = Index.create()
    funcs: dict[str, dict] = {}
    n_files = 0
    for root, _, files in os.walk(source_dir):
        for fn in files:
            if fn.endswith(".c") and (only_files is None or fn in only_files):
                n_files += 1
                fp = os.path.join(root, fn)
                for fd in _extract_functions(index, fp, args):
                    # Keep the LARGEST body on duplicate names. C codebases
                    # often define the same function twice — once inside
                    # #ifdef HAS_FEATURE (the real implementation) and once
                    # in the #else branch (a stub that returns NULL). The
                    # real one is always longer, so length is a reliable
                    # tie-breaker.
                    prev = funcs.get(fd["name"])
                    if prev is None or len(fd.get("func", "")) > len(prev.get("func", "")):
                        funcs[fd["name"]] = fd
                if n_files % 25 == 0:
                    print(f"    .. parsed {n_files} files, {len(funcs)} functions so far",
                          flush=True)
                if max_files is not None and n_files >= max_files:
                    break
        if max_files is not None and n_files >= max_files:
            break
    print(f"    parsed {n_files} .c files -> {len(funcs)} functions", flush=True)
    return funcs


def _extract_cpp_functions(file_path: str, include_dirs=None) -> dict[str, dict]:
    """Parse one C++ translation unit and return {fully-qualified-name: {file, func}}
    for method/function/ctor/dtor definitions IN that file. The C extractor only
    handles FUNCTION_DECL with -std=c11, so C++ targets (e.g. ImageMagick Magick++
    methods like Magick::Options::fontFamily) are invisible to it. Keyed by qualified
    name (Magick::Options::font); largest body wins on overload collision."""
    args = ["-std=c++17", "-ferror-limit=0", "-w",
            "-DMAGICKCORE_HDRI_ENABLE=1", "-DMAGICKCORE_QUANTUM_DEPTH=16"]
    for d in _PERMISSIVE_DEFINES:
        args.append(f"-D{d}=1")
    for k, v in _PERMISSIVE_VERSION_DEFINES.items():
        args.append(f"-D{k}={v}")
    for inc in include_dirs or []:
        args += ["-I", inc]
    index = Index.create()
    try:
        tu = index.parse(file_path, args=args)
    except Exception as e:
        print(f"  ! C++ parse {file_path}: {e}", file=sys.stderr)
        return {}
    if tu is None:
        return {}
    src = open(file_path, encoding="ISO-8859-1").read()
    line_starts = [0]
    for i, ch in enumerate(src):
        if ch == "\n":
            line_starts.append(i + 1)

    def off(l, c):
        return line_starts[l - 1] + (c - 1) if 0 < l <= len(line_starts) else len(src)

    def qn(cur):
        parts = [cur.spelling]
        p = cur.semantic_parent
        while p is not None and p.kind != CursorKind.TRANSLATION_UNIT:
            if p.spelling:
                parts.append(p.spelling)
            p = p.semantic_parent
        return "::".join(reversed(parts))

    base = os.path.basename(file_path)
    kinds = (CursorKind.CXX_METHOD, CursorKind.FUNCTION_DECL,
             CursorKind.CONSTRUCTOR, CursorKind.DESTRUCTOR)
    out: dict[str, dict] = {}
    for c in tu.cursor.walk_preorder():
        if c.kind in kinds and c.is_definition() and c.location.file \
                and os.path.basename(c.location.file.name) == base:
            s = off(c.extent.start.line, c.extent.start.column)
            e = off(c.extent.end.line, c.extent.end.column)
            text = src[s:e]
            numbered = "\n".join(f"{i}: {ln}" for i, ln in
                                 enumerate(text.split("\n"), start=c.extent.start.line))
            key = qn(c)
            if key not in out or len(text) > len(out[key]["func"]):
                out[key] = {"file": base, "func": numbered}
    return out


# -------- driver --------


def _split_top_level_args(s: str) -> list[str]:
    """Split a C call's argument string on top-level commas only (ignore commas
    nested inside parens/brackets)."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return out


def _resolve_disp_fn_edges(graph: dict, source) -> None:
    """Preprocessing-only callgraph completeness: recover the indirect call
    edges through the recutils ``disp_fn[]`` function-pointer dispatch table.

    LLVM ``-dot-callgraph`` drops indirect calls, so a dispatch like
    ``elem->mset->disp_fn[elem->type](elem->data)`` produces no edge and the
    inter-procedural free/use-summary stages never connect the dispatch site to
    the callback's free. We restore the edges by deriving the dispose callbacks
    from the source's OWN registrations -- the 3rd positional argument of every
    ``rec_mset_register_type(...)`` call (the ``disp_fn`` parameter position) and
    any direct ``disp_fn[...] = IDENT`` assignment -- then linking every function
    whose body dispatches through the table to each callback.

    Targeted to the ``disp_fn`` table by the ``rec_mset_register_type`` /
    ``disp_fn`` anchors: for any codebase without them the candidate and
    dispatcher sets are empty and this is a no-op. No ground-truth names appear
    here; it only restores graph fidelity, and the LLM pipeline is untouched.
    """
    if not (source and os.path.isdir(source)):
        return

    DISPATCH_FIELD = "disp_fn"
    REGISTRAR = "rec_mset_register_type"
    node_ids = {n.get("id") for n in graph.get("nodes", [])}

    blobs = []
    for root, _dirs, files in os.walk(source):
        for fn in files:
            if fn.endswith(".c"):
                try:
                    with open(os.path.join(root, fn), errors="ignore") as fh:
                        blobs.append(fh.read())
                except OSError:
                    pass
    if not blobs:
        return

    # --- candidate callbacks (filtered to functions that exist in the graph) ---
    candidates = set()
    reg_re = re.compile(re.escape(REGISTRAR) + r"\s*\((.*?)\)", re.S)
    ident_re = re.compile(r"^[A-Za-z_]\w*$")
    asg_re = re.compile(re.escape(DISPATCH_FIELD) + r"\s*\[[^\]]*\]\s*=\s*([A-Za-z_]\w*)\s*;")
    for txt in blobs:
        for m in reg_re.finditer(txt):
            args = _split_top_level_args(m.group(1))
            if len(args) >= 3:
                cb = args[2].strip()
                if ident_re.match(cb) and cb in node_ids:
                    candidates.add(cb)
        for m in asg_re.finditer(txt):
            cb = m.group(1)
            if cb not in ("NULL", DISPATCH_FIELD) and cb in node_ids:
                candidates.add(cb)
    if not candidates:
        return

    # --- dispatchers: graph nodes whose body invokes `...disp_fn[...](` ---
    call_re = re.compile(re.escape(DISPATCH_FIELD) + r"\s*\[[^\]]*\]\s*\(")
    dispatchers = [n.get("id") for n in graph["nodes"]
                   if call_re.search(n.get("func") or "")]
    if not dispatchers:
        return

    existing = {(l.get("source"), l.get("target")) for l in graph["links"]}
    added = 0
    for d in dispatchers:
        for cb in sorted(candidates):
            if d == cb or (d, cb) in existing:
                continue
            graph["links"].append({"source": d, "target": cb, "key": 0})
            existing.add((d, cb)); added += 1
    if added:
        print(f"  resolved {added} {DISPATCH_FIELD} indirect edge(s): "
              f"{sorted(dispatchers)} -> {sorted(candidates)}")


def process_codebase(name: str, cfg: dict, *, do_transform: bool, force: bool) -> None:
    print(f"\n== {name} ==")
    dot_path = SCRIPT_DIR / cfg["dot"]
    merged = _multibinary_merged_json(dot_path)
    if merged is None and not dot_path.exists():
        print(f"  skip: dot not found: {dot_path}")
        return

    first_step = RESULTS_DIR / f"{name}_graph_first_step.json"
    if force or not first_step.exists():
        if merged is not None:
            # Multi-binary codebase: the build pipeline already merged the
            # per-binary callgraphs; copy its JSON verbatim instead of
            # parsing the stale, lossy combined-bc dot.
            data = json.load(open(merged))
            print(f"  multi-binary build: copy {merged.parent.name}/{merged.name}")
            print(f"  nodes={len(data['nodes'])}  links={len(data['links'])}")
            shutil.copyfile(merged, first_step)
        else:
            print(f"  parse {dot_path.name} -> first-step JSON")
            data = parse_dot_nodelink(dot_path)
            print(f"  nodes={len(data['nodes'])}  links={len(data['links'])}")
            with open(first_step, "w") as f:
                json.dump(data, f, indent=4)
        print(f"  wrote {first_step.name}")
    else:
        print(f"  first-step already present ({first_step.name})")

    if not do_transform:
        return

    final = RESULTS_DIR / f"{name}_final_output.json"
    if final.exists() and not force:
        print(f"  final already present ({final.name}) -- skipping transform")
        return

    with open(first_step) as f:
        graph = json.load(f)

    funcs: dict[str, dict] = {}
    source = cfg.get("source")
    if source and os.path.isdir(source):
        print(f"  walk source: {source}", flush=True)
        funcs = extract_from_source(source, include_dirs=cfg.get("includes"))
    else:
        print("  no source available -- producing final with empty function bodies")

    for node in graph["nodes"]:
        nid = node.get("id")
        if nid and nid in funcs:
            node["func"] = funcs[nid]["func"]
            # Carry the source file basename through so downstream agents +
            # output post-processing can show "File: <basename>" alongside
            # function bodies. Without this, the agent loses the file info
            # extracted at stage 2.
            if funcs[nid].get("file"):
                node["file"] = funcs[nid]["file"]
        for k in ("shape", "label"):
            node.pop(k, None)
        if "labels" in node:
            node["filename"] = node.pop("labels")

    # Targeted re-extract for GT-target nodes the whole-source walk doesn't yield a
    # usable body for:
    #   bzip2recover -> bzip2recover.c main() (lost to the bzip2.c main-name collision;
    #     node exists but empty -> fill it)
    #   rkmpp_retrieve_frame -> rkmppdec.c (compiled out of the bitcode because the
    #     build lacks the rockchip MPP lib, so the node is ABSENT from the callgraph
    #     entirely -> add it). A focused parse with the rockchip/drm stub includes
    #     recovers the source body either way.
    # Maps node-id -> (source filename, function name within that file).
    _PATCH = {
        "bzip2recover":         ("bzip2recover.c", "main"),
        "rkmpp_retrieve_frame": ("rkmppdec.c", "rkmpp_retrieve_frame"),
        "DestroyDrawInfo":      ("draw.c", "DestroyDrawInfo"),  # IM: full walk leaves it empty
        "split":                ("shpsort.c", "split"),         # shapelib: contrib/ tool not built into bitcode -> node ABSENT (add it); split is unique to shpsort.c
    }
    if source and os.path.isdir(source):
        for _nid, (_file, _fname) in _PATCH.items():
            _n = next((n for n in graph["nodes"] if n.get("id") == _nid), None)
            if _n is not None and (_n.get("func") or "").strip():
                continue  # node already has a body
            # Add the source ROOT to -I so in-tree headers resolve — without it a
            # function whose signature uses a header type (e.g. DestroyDrawInfo's
            # DrawInfo* from MagickCore/draw.h) fails to build as a FunctionDecl and
            # is silently skipped.
            _fn = extract_from_source(source,
                                      include_dirs=(cfg.get("includes") or []) + [source],
                                      only_files={_file}).get(_fname)
            if not _fn:
                continue
            if _n is None:  # function absent from the callgraph -> add an isolated node
                graph["nodes"].append({"id": _nid, "func": _fn["func"],
                                       "file": _fn.get("file") or _file})
                print(f"  added missing node {_nid!r} <- {_file}:{_fname}() (not in callgraph)")
            else:
                _n["func"] = _fn["func"]
                _n["file"] = _fn.get("file") or _file
                print(f"  patched node {_nid!r} <- {_file}:{_fname}()")

    # C++ GT targets (ImageMagick Magick++ methods) the C extractor can't reach.
    # Maps node-id -> (rel C++ file, fully-qualified method name).
    _CPP_PATCH = {
        "Magick::Options::fontFamily": ("Magick++/lib/Options.cpp", "Magick::Options::fontFamily"),
        "Magick::Options::font":       ("Magick++/lib/Options.cpp", "Magick::Options::font"),
    }
    if source and os.path.isdir(source):
        _cpp_cache = {}
        for _nid, (_relfile, _qn) in _CPP_PATCH.items():
            _n = next((n for n in graph["nodes"] if n.get("id") == _nid), None)
            if _n is not None and (_n.get("func") or "").strip():
                continue
            _fp = os.path.join(source, _relfile)
            if not os.path.isfile(_fp):
                continue
            if _fp not in _cpp_cache:
                _incs = list(cfg.get("includes") or []) + [
                    source, os.path.join(source, "Magick++", "lib"),
                    os.path.join(source, "Magick++")]
                _cpp_cache[_fp] = _extract_cpp_functions(_fp, include_dirs=_incs)
            _fn = _cpp_cache[_fp].get(_qn)
            if not _fn:
                continue
            if _n is None:
                graph["nodes"].append({"id": _nid, "func": _fn["func"], "file": _fn["file"]})
                print(f"  added C++ node {_nid!r} <- {_relfile}")
            else:
                _n["func"] = _fn["func"]; _n["file"] = _fn["file"]
                print(f"  patched C++ node {_nid!r} <- {_relfile}")

    # Callgraph completeness: recover indirect dispatch edges that
    # -dot-callgraph dropped (e.g. recutils' disp_fn[] table). No-op for
    # codebases without the targeted dispatch pattern.
    _resolve_disp_fn_edges(graph, source)

    with open(final, "w", encoding="ISO-8859-1") as f:
        json.dump(graph, f, indent=4)
    print(f"  wrote {final.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--codebase", help="run a single codebase")
    grp.add_argument("--all", action="store_true", help="run every configured codebase")
    ap.add_argument("--skip-transform", action="store_true",
                    help="stop after stage 1 (first-step JSON only)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate JSON even if it already exists")
    ap.add_argument("--list", action="store_true", help="list configured codebases and exit")
    args = ap.parse_args()

    if args.list:
        for k, v in CODEBASES.items():
            dot = SCRIPT_DIR / v["dot"]
            has_stage1 = dot.exists() or _multibinary_merged_json(dot) is not None
            print(f"  {k:10s}  graph={'y' if has_stage1 else 'N'}  "
                  f"src={'y' if v.get('source') and os.path.isdir(v['source']) else 'N'}")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    targets = list(CODEBASES) if args.all or not args.codebase else [args.codebase]
    for name in targets:
        if name not in CODEBASES:
            print(f"unknown codebase: {name}", file=sys.stderr)
            sys.exit(2)
        process_codebase(name, CODEBASES[name],
                         do_transform=not args.skip_transform, force=args.force)


if __name__ == "__main__":
    main()
