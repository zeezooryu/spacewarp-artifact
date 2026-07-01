#!/usr/bin/env python3
"""
Multi-Library Function Processing Tool - Ablation Study for UAF Analysis

This script processes functions from call graphs for vulnerability analysis with ablation study support.
It supports processing GraphicsMagick, libzip, libgd, libpng, curl, cups, ffmpeg, gpac, libxml2,
shapelib, vim, or any combination of these libraries.

Usage Examples (run from anywhere, but typically from vuln_analysis/ directory):
    # Run experiment 1 (baseline) on GraphicsMagick
    python3 main_process_all.py --library graphicsmagick --experiment 1

    # Run experiment 3 on all libraries
    python3 main_process_all.py --library all --experiment 3

    # Run experiment 5 (full pipeline) with 3 verification runs
    python3 main_process_all.py --library libgd --experiment 5 --verification-runs 3

    # Interactive mode (will prompt for library selection and experiment options)
    python3 main_process_all.py --interactive

    # Run all experiments sequentially on libzip
    python3 main_process_all.py --library libzip --experiment all

ABLATION STUDY EXPERIMENTS:
Experiment 1: Baseline - Function code only + ask UAF/DF
Experiment 2: Function code + free summary + ask UAF/DF
Experiment 3: Function code + free summary + path constraint + ask UAF/DF
Experiment 4: Function code + free summary + path constraint + satisfiability + ask UAF/DF
Experiment 5: Function code + free summary + path constraint + satisfiability + ask UAF/DF + final verification

Output directories (relative to script location):
- GraphicsMagick results: output/gm_all/experiment_X/
- libzip results: output/libzip_all/experiment_X/
- libgd results: output/libgd_all/experiment_X/
- libpng results: output/libpng_all/experiment_X/
- curl results: output/curl_all/experiment_X/

Log files are saved to: logs/

UNIFIED ABLATION CONFIG APPROACH:
This script uses the new unified ablation config approach implemented in llama3_agent_gm.py.
Instead of checking which files exist, we pass explicit configurations to analyze_use_after_free():

    # Get predefined configuration
    config = Agent.get_ablation_config('baseline')  # or 'with_free_summary', etc.
    
    # Run analysis with explicit config
    agent.analyze_use_after_free(function_name, llm, output_dir, ablation_config=config)

Available configurations (matching Table 3):
- 'baseline': Function code only
- 'with_free_summary': Function code + free summary
- 'with_path_constraints': + path constraints
- 'with_satisfiability': + satisfiability analysis
- 'full_pipeline': All components + verification

Benefits of this approach:
- Explicit configuration - no ambiguity about what's included
- Predefined configs match Table 3 exactly
- Variant-specific output files (no overwrites)
- Easy to reproduce experimental conditions
- Cleaner, more maintainable code
"""

from agents.llama3_agent_gm import Agent as GmAgent
from agents.llama3_agent_libzip import Agent as LibzipAgent
from agents.llama3_agent_libgd import Agent as LibgdAgent
from agents.llama3_agent_libpng import Agent as LibpngAgent
from agents.llama3_agent_curl import Agent as CurlAgent
from agents.llama3_agent_cups import Agent as CupsAgent
from agents.llama3_agent_ffmpeg import Agent as FfmpegAgent
from agents.llama3_agent_gpac import Agent as GpacAgent
from agents.llama3_agent_libxml2 import Agent as Libxml2Agent
from agents.llama3_agent_shapelib import Agent as ShapelibAgent
from agents.llama3_agent_vim import Agent as VimAgent
# Agents for the 11 newly-preprocessed codebases
from agents.llama3_agent_libming import Agent as LibmingAgent
from agents.llama3_agent_lrzip import Agent as LrzipAgent
from agents.llama3_agent_imagemagick import Agent as ImageMagickAgent
from agents.llama3_agent_openssl import Agent as OpensslAgent
from agents.llama3_agent_bzip2 import Agent as Bzip2Agent
from agents.llama3_agent_binutils import Agent as BinutilsAgent
from agents.llama3_agent_nasm import Agent as NasmAgent
from agents.llama3_agent_jpegoptim import Agent as JpegoptimAgent
from agents.llama3_agent_recutils import Agent as RecutilsAgent
from agents.llama3_agent_gnu_patch import Agent as GnuPatchAgent
import os
if os.environ.get("LLM_BACKEND", "ollama").lower() == "vllm":
    from client_vllm import LLMClient
else:
    from client import LLMClient
from metrics_tracker import MetricsTracker
import json
import re
import networkx as nx
from networkx.readwrite import json_graph
import time
import traceback
import logging
import datetime
import argparse
import concurrent.futures
import multiprocessing
import threading
import sys
import contextlib
import shutil
from collections import deque

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Global configuration for number of final verification runs
FINAL_VERIFICATION_RUNS = 1

# Per-process cached LLM client. Created lazily so that each worker process
# (or the main process when running sequentially) constructs at most one client,
# avoiding repeated _verify_connection round-trips on the ollama backend.
_WORKER_LLM_CLIENT = None

# Per-process status queue for live-UI events. Set by _init_worker.
_STATUS_QUEUE = None

# Crash-recovery resume policy. When True, a function whose output dir exists but
# has NO complete final_verification marker (in flight when a prior job died) is
# WIPED and redone from scratch, so no truncated stage cache is ever reused. Set
# in main() from --clean-incomplete; propagated to workers via _init_worker.
_CLEAN_INCOMPLETE = False


def _emit_status(event):
    """Worker-side: best-effort send a status event to the live UI."""
    if _STATUS_QUEUE is None:
        return
    try:
        _STATUS_QUEUE.put_nowait(event)
    except Exception:
        pass


def _fmt_secs(seconds):
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _pretty_stage(stage):
    return stage.replace('_', ' ')


class _UIState:
    """Thread-safe state for the live status panel."""

    def __init__(self, total, experiment_label=""):
        # Run-wide state: a single dashboard spans every library/experiment in
        # the run. `total` is the grand total of functions across all of them.
        self.experiment_label = experiment_label
        self.total = total
        self.current_library = "—"
        self.current_experiment = None
        self.completed = 0
        self.failed = 0
        self.active = {}  # pid -> {"function": str, "stage": str, "started_at": float}
        # Failures are persistent (never rotate out); OKs rotate via maxlen.
        self.recent_oks = deque(maxlen=8)  # newest first: (function, elapsed)
        self.failures = []  # newest last: (function, elapsed, error)
        self.lock = threading.Lock()
        self.start_ts = time.time()

    def set_context(self, library_name, experiment_num):
        """Update which library/experiment the dashboard header shows."""
        with self.lock:
            self.current_library = library_name
            self.current_experiment = experiment_num

    def on_event(self, event):
        with self.lock:
            t = event.get('type')
            pid = event.get('pid')
            if t == 'started':
                # Pool now spans every (lib, exp); header tracks the most
                # recently started worker so users see what's currently flowing.
                lib = event.get('library')
                exp = event.get('experiment')
                if lib is not None:
                    self.current_library = lib
                if exp is not None:
                    self.current_experiment = exp
                self.active[pid] = {
                    'function': event['function'],
                    'library': lib or '—',
                    'stage': 'starting',
                    'started_at': time.time(),
                    'stage_started_at': time.time(),
                    'stages_seen': [],          # order of stages this worker entered
                    'stage_durations': {},      # stage -> seconds (final, when next stage starts)
                    'substage': None,           # dict with current/total/label/detail
                }
            elif t == 'stage':
                if pid in self.active:
                    w = self.active[pid]
                    # Close out the previous stage's duration when a new one starts.
                    prev = w.get('stage')
                    if prev and prev != 'starting' and prev != event['stage']:
                        w['stage_durations'][prev] = time.time() - w.get('stage_started_at', time.time())
                    w['stage'] = event['stage']
                    w['stage_started_at'] = time.time()
                    w['substage'] = None  # substage resets when stage changes
                    if event['stage'] not in w['stages_seen']:
                        w['stages_seen'].append(event['stage'])
            elif t == 'substage':
                if pid in self.active:
                    self.active[pid]['substage'] = {
                        'current': event.get('current', 0),
                        'total': event.get('total', 0),
                        'label': event.get('label', ''),
                        'detail': event.get('detail', ''),
                    }
            elif t == 'completed':
                self.active.pop(pid, None)
                ok = event.get('ok', False)
                fn = event.get('function', '?')
                el = event.get('elapsed', 0.0)
                err = event.get('error')
                if ok:
                    self.completed += 1
                    self.recent_oks.appendleft((fn, el))
                else:
                    self.failed += 1
                    self.failures.append((fn, el, err))

    def build(self):
        with self.lock:
            done = self.completed + self.failed
            elapsed = time.time() - self.start_ts
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (self.total - done) / rate if rate > 0 else 0.0

            header_left = (
                f"[bold]{self.current_library.upper()}[/]  "
                f"Experiment [cyan]{self.current_experiment}[/]"
            )
            header_right = (
                f"[green]{self.completed} OK[/]  "
                f"[red]{self.failed} FAIL[/]  "
                f"{done}/{self.total}  "
                f"elapsed [yellow]{_fmt_secs(elapsed)}[/]  "
                f"ETA [yellow]{_fmt_secs(eta)}[/]"
            )
            header = Text.from_markup(f"{header_left}    {header_right}")

            bar_width = 40
            filled = int(bar_width * (done / self.total)) if self.total else 0
            bar = "[bright_blue]" + "█" * filled + "[/]" + "░" * (bar_width - filled)
            progress_line = Text.from_markup(f"{bar}  {(100 * done / self.total) if self.total else 0:5.1f}%")

            # Stages the pipeline runs in order for experiment 5 (full pipeline).
            # Used to compute "stages-done" per worker for the progress indicator.
            _STAGES_E5 = [
                'free_summary',
                'path_constraints',
                'constraint_satisfiability',
                'satisfiability_filtering',
                'comprehensive_uaf_analysis',
                'final_verification',
            ]

            def _stage_progress_str(info, now):
                """Render: 'comp_uaf_analysis  chunks 4/8  lines 4410-4746  ████░░░░ 50%' """
                stage_name = _pretty_stage(info.get('stage', '—'))
                sub = info.get('substage')
                if sub and sub.get('total'):
                    cur, tot = sub['current'], sub['total']
                    pct = (cur / tot) if tot else 0.0
                    bar_w = 12
                    filled = int(bar_w * pct)
                    bar = "[bright_blue]" + "█" * filled + "[/]" + "░" * (bar_w - filled)
                    label = sub.get('label') or ""
                    detail = sub.get('detail') or ""
                    parts = [f"[yellow]{stage_name}[/]"]
                    if label:
                        parts.append(f"[dim]{label}[/]")
                    parts.append(f"[bold]{cur}/{tot}[/]")
                    parts.append(bar)
                    parts.append(f"{int(pct*100)}%")
                    if detail:
                        parts.append(f"[dim]({detail})[/]")
                    return "  ".join(parts)
                return f"[yellow]{stage_name}[/]"

            def _stages_done_str(info, total_stages=6):
                """Render: '3/6 ✓✓✓▶◯◯'"""
                seen = info.get('stages_seen', [])
                # Only count stages that are in our known set (avoid counting "starting")
                current = info.get('stage', '')
                done_idx = -1
                for i, s in enumerate(_STAGES_E5):
                    if s in seen and s != current:
                        done_idx = i
                # How many stages are FULLY done (current stage is in-progress)
                done_count = sum(1 for s in _STAGES_E5 if s in seen and s != current)
                # Current stage index
                cur_idx = _STAGES_E5.index(current) if current in _STAGES_E5 else -1
                glyphs = []
                for i, s in enumerate(_STAGES_E5):
                    if i < cur_idx and s in seen:
                        glyphs.append("[green]✓[/]")
                    elif i == cur_idx:
                        glyphs.append("[bright_yellow]▶[/]")
                    elif s in seen:  # finished out of order (shouldn't usually)
                        glyphs.append("[green]✓[/]")
                    else:
                        glyphs.append("[dim]◯[/]")
                return f"[bold]{done_count}/{total_stages}[/] " + "".join(glyphs)

            active_table = Table(title="Active workers", expand=True, title_style="bold")
            active_table.add_column("PID", style="dim", no_wrap=True, width=7)
            active_table.add_column("Lib", style="cyan", no_wrap=True, width=14)
            active_table.add_column("Function", style="white", no_wrap=True)
            active_table.add_column("Stages", no_wrap=True, width=14)
            active_table.add_column("Current stage  /  substage", overflow="fold")
            active_table.add_column("Elapsed", style="green", no_wrap=True, width=10)
            now = time.time()
            for pid, info in sorted(self.active.items()):
                active_table.add_row(
                    str(pid),
                    info.get('library', '—'),
                    info['function'],
                    Text.from_markup(_stages_done_str(info)),
                    Text.from_markup(_stage_progress_str(info, now)),
                    _fmt_secs(now - info['started_at']),
                )
            if not self.active:
                active_table.add_row("—", "—", "—", "—", "—", "—")

            MAX_FAIL_ROWS, MAX_OK_ROWS = 5, 6
            n_fail = len(self.failures)
            recent_title = f"Recent completions  (failures: {n_fail})"
            recent_table = Table(title=recent_title, expand=True, title_style="bold")
            recent_table.add_column("Status", no_wrap=True, width=6)
            recent_table.add_column("Function", style="white", no_wrap=True)
            recent_table.add_column("Elapsed", style="green", no_wrap=True, width=10)
            # One line only (no_wrap + ellipsis). A folded multi-line error (e.g. a
            # 400 JSON blob) would balloon the panel past the terminal height, which
            # is what makes rich.Live stack/overlap on redraw.
            recent_table.add_column("Error", style="red", no_wrap=True, overflow="ellipsis")

            # Newest failures first; cap rows so the panel height stays bounded
            # regardless of how many failures accumulate.
            if n_fail > MAX_FAIL_ROWS:
                recent_table.add_row("[red]…[/]", f"(+{n_fail - MAX_FAIL_ROWS} earlier failures)", "", "")
            for fn, el, err in reversed(self.failures[-MAX_FAIL_ROWS:]):
                first_line = (err or "").splitlines()[0] if err else ""
                if len(first_line) > 80:
                    first_line = first_line[:79] + "…"
                recent_table.add_row("[red]FAIL[/]", fn, _fmt_secs(el), first_line)
            for fn, el in list(self.recent_oks)[:MAX_OK_ROWS]:
                recent_table.add_row("[green]OK[/]", fn, _fmt_secs(el), "")
            if not self.failures and not self.recent_oks:
                recent_table.add_row("—", "—", "—", "")

            return Panel(
                Group(header, progress_line, active_table, recent_table),
                title="vuln_analysis",
                border_style="bright_blue",
            )


class _UIRenderable:
    """Adapter so rich.live calls into our state on every refresh."""

    def __init__(self, state):
        self._state = state

    def __rich__(self):
        return self._state.build()


def _drain_status_queue(state, queue, stop_event):
    while not stop_event.is_set():
        try:
            event = queue.get(timeout=0.2)
        except Exception:
            continue
        if event is None:
            break
        state.on_event(event)


@contextlib.contextmanager
def _suppress_console_log_handlers():
    """Temporarily detach non-FileHandler StreamHandlers from the root logger so
    they don't fight with rich.Live for the terminal. File handlers stay."""
    root = logging.getLogger()
    detached = []
    for h in list(root.handlers):
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            detached.append(h)
    try:
        yield
    finally:
        for h in detached:
            root.addHandler(h)


def _get_llm_client():
    global _WORKER_LLM_CLIENT
    if _WORKER_LLM_CLIENT is None:
        _WORKER_LLM_CLIENT = LLMClient()
    return _WORKER_LLM_CLIENT


# Bare prompt for the RQ2 naive-LLM baseline. Keep IDENTICAL to
# baselines/bare_llm_baseline.py (BARE_PROMPT) so the standalone and in-pipeline
# baselines are the same experiment.
_BASELINE_PROMPT = """Detect use-after-free or double-free in the following C function.

Function Code:
{code}


STRICT OUTPUT REQUIREMENTS:
1. If a use-after-free or double-free vulnerability exists, strictly adhere to this format:

Use-After-Free Detected:
 Object: [object name]
 Freed at: [code snippet]
 Used after free at: [code snippet]
 Confidence level: [percentage]
(For a double-free, write "Double-Free Detected:" as the first line instead of "Use-After-Free Detected:".)
2. If NO vulnerability exists, respond exactly:

NO use-after-free detected

No explanation or additional comments are needed. Just provide the results.
"""


def _run_bare_baseline(agent, function_name, llm_client, output_dir):
    """RQ2 baseline #1: one LLM call with ONLY the function body + a bare prompt
    (no free summary, no path constraints, no inter-procedural join, no
    verification). Writes the verdict to output_baseline_bare/<...>/
    final_verification_1.txt -- mirroring the function's pipeline path's last
    three components -- so check_benchmark_results.py --output-dir
    output_baseline_bare scores it identically. Best-effort: never breaks the run."""
    try:
        base_root = os.environ.get("BASELINE_OUT", "output_baseline_bare")
        rel = os.path.join(*os.path.normpath(output_dir).split(os.sep)[-3:])
        bdir = os.path.join(base_root, rel)
        vf = os.path.join(bdir, "final_verification_1.txt")
        if os.path.exists(vf):
            return
        if function_name not in agent.graph:
            return
        body = agent.graph.nodes[function_name].get("func")
        if not body:
            return
        os.makedirs(bdir, exist_ok=True)
        msgs = [{"role": "user", "content": _BASELINE_PROMPT.format(code=body)}]
        resp = llm_client.send_oneshot(msgs, max_tokens=2048)
        with open(vf, "w") as f:
            f.write(resp or "")
    except Exception as e:
        logging.warning(f"[baseline] {function_name}: bare baseline failed: {e}")


def _init_worker(log_file_path, status_queue=None, suppress_console=False,
                 clean_incomplete=False):
    """ProcessPoolExecutor initializer: configure logging in each worker so log
    output still lands in the shared run log file. When the live UI is active
    we also suppress the worker's console handler and redirect raw stdout/stderr
    to the log file so plain print() calls inside agent code don't fight the
    rich panel for the terminal. The worker also receives a status queue for
    publishing progress events to the live UI, plus the crash-recovery resume
    policy (honored under both the fork and spawn start methods)."""
    global _STATUS_QUEUE, _CLEAN_INCOMPLETE
    _STATUS_QUEUE = status_queue
    _CLEAN_INCOMPLETE = clean_incomplete

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - [pid %(process)d] - %(message)s')

    if suppress_console:
        for h in list(root.handlers):
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                root.removeHandler(h)

        # Redirect raw stdout/stderr so plain print() calls inside the agents
        # (tracker.print_summary, save_graph_to_json, etc.) don't corrupt the
        # rich live panel. They still get captured to the run log file.
        try:
            if log_file_path:
                redir = open(log_file_path, 'a', buffering=1)
            else:
                redir = open(os.devnull, 'w')
            sys.stdout = redir
            sys.stderr = redir
        except Exception:
            devnull = open(os.devnull, 'w')
            sys.stdout = devnull
            sys.stderr = devnull

    if log_file_path:
        already = any(
            isinstance(h, logging.FileHandler)
            and getattr(h, 'baseFilename', None) == os.path.abspath(log_file_path)
            for h in root.handlers
        )
        if not already:
            fh = logging.FileHandler(log_file_path)
            fh.setFormatter(fmt)
            root.addHandler(fh)

    if not suppress_console and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    ):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _process_one_function(
    library_name,
    agent_class,
    call_graph_path,
    function_name,
    function_idx,
    total_functions,
    experiment_num,
    config,
    verification_runs,
    output_dir,
):
    """Worker: run the full per-function pipeline for a single function.

    Designed to run either inline in the main process (parallelism=1) or in a
    ProcessPoolExecutor worker. Each worker process has its own copy of the
    Agent class (so the class-level hasFreeVisited memoization set is
    naturally isolated) and its own cached LLMClient.
    """
    pid = os.getpid()
    start_time = time.time()
    _emit_status({
        'type': 'started',
        'pid': pid,
        'library': library_name,
        'experiment': experiment_num,
        'function': function_name,
        'idx': function_idx,
        'total': total_functions,
    })

    def _stage(name):
        _emit_status({'type': 'stage', 'pid': pid, 'stage': name})

    def _substage(current=0, total=0, label="", detail=""):
        _emit_status({
            'type': 'substage',
            'pid': pid,
            'current': current,
            'total': total,
            'label': label,
            'detail': detail,
        })

    # Register the substage callback so agent code (e.g. chunked analysis,
    # satisfiability batches) can emit fine-grained progress to the live UI.
    try:
        from agents._progress import set_progress_callback
        set_progress_callback(_substage)
    except Exception:
        pass

    try:
        # Resume mode: skip a function whose LAST stage for THIS experiment is
        # already on disk. exp7 ends at final_verification; exp1-6 end at the
        # comprehensive verdict (no verification runs there) -- so the marker is
        # per-experiment, otherwise a timed-out exp3-6 would redo every function
        # from scratch. NO-BODY functions write final_verification for EVERY
        # experiment, so accept that too.
        _verif = os.path.join(output_dir, f"final_verification_{verification_runs}.txt")
        _cfg = EXP_CONFIG_NAMES.get(experiment_num, "full_pipeline")
        _comp = os.path.join(output_dir, f"comprehensive_uaf_analysis_{_cfg}.txt")
        def _nonempty(p):
            return os.path.exists(p) and os.path.getsize(p) > 0
        done_marker = _verif if experiment_num == 7 else _comp
        _complete = _nonempty(_verif) or (experiment_num != 7 and _nonempty(_comp))
        if _complete:
            logging.info(f"\n[{library_name}] {function_name}: SKIP (already complete: {os.path.basename(done_marker)})")
            _emit_status({
                'type': 'completed', 'pid': pid, 'library': library_name,
                'experiment': experiment_num, 'function': function_name,
                'elapsed': 0.0, 'skipped': True,
            })
            # Must match the (function_name, ok, err) contract the parallel
            # caller unpacks from fut.result() — a bare None raises
            # "cannot unpack non-iterable NoneType object" there.
            return (function_name, True, None)

        # Incomplete-but-started (dir exists, no complete marker): with
        # --clean-incomplete, wipe it so this function is redone from the first
        # stage with zero overlap — no half-written stage cache from a dead run.
        if _CLEAN_INCOMPLETE and os.path.isdir(output_dir):
            logging.info(f"\n[{library_name}] {function_name}: CLEAN-REDO "
                         f"(incomplete prior run — wiping {output_dir})")
            try:
                shutil.rmtree(output_dir)
            except OSError as e:
                logging.warning(f"[{library_name}] {function_name}: could not wipe "
                                f"partial dir {output_dir}: {e}")

        logging.info(f"\n[{library_name}] Processing function {function_idx+1}/{total_functions}: {function_name}")
        os.makedirs(output_dir, exist_ok=True)

        agent = agent_class(call_graph_path)
        agent_class.hasFreeVisited = set()

        # Empty-body guard: if the target function has no source body in the
        # graph (preprocessing didn't extract it — e.g. JNG_SUPPORTED-gated
        # code, separate-binary entry points, or macro-only symbols), the
        # whole pipeline would run on nothing and emit a meaningless "0/20 —
        # no UAF" verdict in seconds. Skip it with an explicit NO-BODY marker
        # so it's reported honestly (as a preprocessing gap) rather than as a
        # genuine negative. Generic — applies to every codebase.
        _body = ""
        try:
            _node = agent.graph.nodes.get(function_name, {}) or {}
            _body = (_node.get("func", "") or "").strip()
        except Exception:
            _body = ""
        if not _body:
            logging.warning(
                f"[{library_name}] {function_name}: NO BODY in graph — "
                f"skipping (preprocessing did not extract this function's "
                f"source). Not a genuine 'no UAF' result."
            )
            os.makedirs(output_dir, exist_ok=True)
            marker = (
                f"NO use-after-free analysis performed for {function_name}.\n\n"
                f"REASON: SKIPPED — no source body for this function was present "
                f"in the call graph ({os.path.basename(call_graph_path)}). The "
                f"preprocessing stage did not extract its body (commonly: "
                f"conditionally-compiled code, a separate-binary entry point, or "
                f"a macro-only symbol). This is a PREPROCESSING GAP, not a "
                f"verdict — do not count it as a true negative.\n"
            )
            for _fn in (f"final_verification_{verification_runs}.txt",
                        "comprehensive_uaf_analysis_full_pipeline.txt"):
                try:
                    with open(os.path.join(output_dir, _fn), "w") as _f:
                        _f.write(marker)
                except OSError:
                    pass
            _emit_status({
                'type': 'completed', 'pid': pid, 'library': library_name,
                'experiment': experiment_num, 'function': function_name,
                'elapsed': 0.0, 'skipped': True, 'reason': 'no-body',
            })
            # Same (function_name, ok, err) contract as the success path.
            return (function_name, True, None)

        tracker = MetricsTracker(function_name, output_dir)
        llm_client = _get_llm_client()
        llm_client.set_metrics_tracker(tracker)

        # RQ2 baseline #1 (naive single-prompt LLM): runs FIRST, for every function,
        # before any pipeline stage. It feeds nothing downstream -- it just records
        # what the same model says given ONLY the function body and a bare prompt,
        # into a parallel tree the scorer can grade. Gate off with SPACEWARP_BASELINE=0.
        if os.environ.get("SPACEWARP_BASELINE", "1") != "0":
            _run_bare_baseline(agent, function_name, llm_client, output_dir)

        # --- SHARED PREPROCESSING REUSE -------------------------------------
        # The free-summary / path-constraint / use-site / interproc / satisfiability
        # stages are IDENTICAL across experiments (only the final detection prompt
        # differs). Compute them ONCE per function into <lib>_all/shared_preprocessing/
        # <fn>/ and reuse them in every experiment. A function's cache counts as
        # COMPLETE only if `.preproc_done` exists (written LAST), so a stage cut off
        # by a crash mid-generation is never reused. Gate off: SPACEWARP_SHARED_PREPROC=0.
        # Per-stage groups. An experiment must receive ONLY the artifacts of the
        # stages it uses, or a lower-rung ablation gets contaminated (interproc is
        # read whenever its file is present, so it must NOT land in baseline/
        # free-summary-only dirs). Matches v5's per-experiment copy set.
        _FS_FILES  = ["fs_updated_graph.json", "free_summary_log.txt"]
        _PC_FILES  = ["path_constraints_analysis.txt", "filtered_path_constraints.txt",
                      "path_constraints_prompt.txt", "path_constraints_validation.txt",
                      "use_sites_analysis.txt", "use_sites_prompt.txt", "interproc_uaf_analysis.txt"]
        _SAT_FILES = ["constraint_satisfiability_analysis.txt", "filtered_satisfiability_analysis.txt",
                      "batch_prompts.txt"]
        _PREPROC_FILES = _FS_FILES + _PC_FILES + _SAT_FILES   # full set stored in the cache
        _reuse_set = list(_FS_FILES)                           # exp>=2 uses free summary
        if experiment_num >= 3:
            _reuse_set += _PC_FILES                            # exp>=3 (S2+) adds path/use-sites/interproc
        if experiment_num >= 6:
            _reuse_set += _SAT_FILES                           # exp>=6 (S5+) adds satisfiability
        _SHARED_PREPROC = os.environ.get("SPACEWARP_SHARED_PREPROC", "1") != "0"
        _sp_dir, _sp_reused = None, False
        if _SHARED_PREPROC and experiment_num >= 2:
            _sp_dir = os.path.join(os.path.dirname(os.path.dirname(output_dir)),
                                   "shared_preprocessing", function_name)
            if os.path.exists(os.path.join(_sp_dir, ".preproc_done")):
                for _pf in _reuse_set:
                    _src = os.path.join(_sp_dir, _pf)
                    if os.path.exists(_src):
                        shutil.copy2(_src, os.path.join(output_dir, _pf))
                _sp_reused = True
                logging.info(f"[{function_name}] shared_preprocessing HIT: reused exp{experiment_num} "
                             f"stage set, skipping recompute")

        if experiment_num >= 2:
            logging.info(f"[{function_name}] Experiment {experiment_num}: generating free summary")
            _stage('free_summary')
            tracker.start_stage('free_summary')
            # With the cached fs_updated_graph.json copied in + SPACEWARP_REUSE_FS, this
            # loads the free summary with ~0 LLM calls; otherwise it computes normally.
            agent.generate_free_summary(llm_client, function_name, output_dir)
            tracker.end_stage()

        if experiment_num >= 3 and not _sp_reused:
            logging.info(f"[{function_name}] Experiment {experiment_num}: analyzing path constraints")
            _stage('path_constraints')
            tracker.start_stage('path_constraints')
            agent.analyze_path_constraints(function_name, llm_client, output_dir)
            tracker.end_stage()

            # Symmetric use-site enumeration: surfaces the OTHER half of a UAF
            # (the read/deref/arg-pass of a freed object) so satisfiability can
            # pair free->use, not just free->free. Env-gated (SPACEWARP_USE_SITES,
            # default on); no-op when the function frees nothing. Must run AFTER
            # path_constraints (it scopes to that stage's freed objects) and BEFORE
            # satisfiability (which consumes use_sites_analysis.txt).
            if hasattr(agent, "analyze_use_sites"):
                _stage('use_sites')
                tracker.start_stage('use_sites')
                agent.analyze_use_sites(function_name, llm_client, output_dir)
                tracker.end_stage()

            # Interprocedural cross-frame UAF/double-free join: free in one function,
            # use/2nd-free in a different one (the case single-function pairing can't
            # see). Reads path_constraints + use_sites; additive evidence for the
            # comprehensive stage. Env-gated (SPACEWARP_INTERPROC, default on).
            if hasattr(agent, "analyze_interprocedural_uaf"):
                _stage('interproc_uaf')
                tracker.start_stage('interproc_uaf')
                agent.analyze_interprocedural_uaf(function_name, llm_client, output_dir)
                tracker.end_stage()

        if experiment_num in (6, 7) and not _sp_reused:
            logging.info(f"[{function_name}] Experiment {experiment_num}: analyzing constraint satisfiability")
            _stage('constraint_satisfiability')
            tracker.start_stage('constraint_satisfiability')
            agent.analyze_constraint_satisfiability(function_name, llm_client, output_dir)
            tracker.end_stage()

            logging.info(f"[{function_name}] Experiment {experiment_num}: filtering satisfiability analysis")
            _stage('satisfiability_filtering')
            tracker.start_stage('satisfiability_filtering')
            agent.filter_satisfiability_analysis(function_name, output_dir)
            tracker.end_stage()

        # Seed the shared cache after a FULL fresh preprocessing (exp 6/7 just computed
        # every stage incl. satisfiability). Copy the artifacts, THEN write .preproc_done last so an
        # interrupted seed is never read back as complete.
        if _SHARED_PREPROC and _sp_dir and not _sp_reused and experiment_num in (6, 7):
            try:
                os.makedirs(_sp_dir, exist_ok=True)
                for _pf in _PREPROC_FILES:
                    _src = os.path.join(output_dir, _pf)
                    if os.path.exists(_src):
                        shutil.copy2(_src, os.path.join(_sp_dir, _pf))
                with open(os.path.join(_sp_dir, ".preproc_done"), "w") as _df:
                    _df.write("ok\n")
                logging.info(f"[{function_name}] shared_preprocessing SEEDED ({_sp_dir})")
            except Exception as _e:
                logging.warning(f"[{function_name}] could not seed shared_preprocessing: {_e}")

        logging.info(f"[{function_name}] Running comprehensive UAF analysis ({config['variant_name']})")
        _stage('comprehensive_uaf_analysis')
        tracker.start_stage('comprehensive_uaf_analysis')
        agent.analyze_use_after_free(function_name, llm_client, output_dir, num_runs=1, ablation_config=config)
        tracker.end_stage()

        if experiment_num == 7:
            logging.info(f"[{function_name}] Experiment {experiment_num}: final verification ({verification_runs} runs)")
            _stage('final_verification')
            tracker.start_stage('final_verification')
            agent.final_verification(function_name, llm_client, output_dir, verification_runs)
            tracker.end_stage()

        execution_time = time.time() - start_time
        tracker.finalize()
        tracker.print_summary()
        llm_client.set_metrics_tracker(None)
        llm_client.clear_messages()

        logging.info(f"[{function_name}] Experiment {experiment_num} completed in {execution_time:.2f}s -> {output_dir}/")
        _emit_status({
            'type': 'completed',
            'pid': pid,
            'function': function_name,
            'ok': True,
            'elapsed': execution_time,
        })
        return (function_name, True, None)
    except Exception as e:
        logging.error(f"Error processing {library_name} function {function_name} in Experiment {experiment_num}: {str(e)}")
        logging.error(traceback.format_exc())
        _emit_status({
            'type': 'completed',
            'pid': pid,
            'function': function_name,
            'ok': False,
            'elapsed': time.time() - start_time,
            'error': str(e),
        })
        return (function_name, False, str(e))

def list_libraries():
    """List available libraries with function counts."""
    print("\nAvailable libraries:")
    print("=" * 50)
    
    # Get the script directory to create absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    libraries_info = {
        'graphicsmagick': os.path.join(script_dir, "preprocessing", "results", "gm_final_output.json"),
        'libzip': os.path.join(script_dir, "preprocessing", "results", "libzip_final_output.json"),
        'libgd': os.path.join(script_dir, "preprocessing", "results", "libgd_final_output.json"),
        'libpng': os.path.join(script_dir, "preprocessing", "results", "libpng_final_output.json"),
        'curl': os.path.join(script_dir, "preprocessing", "results", "curl_final_output.json"),
        'cups': os.path.join(script_dir, "preprocessing", "results", "cups_final_output.json"),
        'ffmpeg': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_final_output.json"),
        'libxml2': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.9.3_final_output.json"),  # base alias -> 2.9.3
        'shapelib': os.path.join(script_dir, "preprocessing", "results", "shapelib_final_output.json"),
        'vim': os.path.join(script_dir, "preprocessing", "results", "vim_final_output.json"),
        # New versioned targets (graph_first_step.json from build_scripts/preprocess_all.sh)
        'curl_8.18.0': os.path.join(script_dir, "preprocessing", "results", "curl_8.18.0_final_output.json"),
        'ffmpeg_n6.1.1': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n6.1.1_final_output.json"),
        'ffmpeg_n7.0': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n7.0_final_output.json"),
        'ffmpeg_n7.1.2': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n7.1.2_final_output.json"),
        'gpac_11067ea92': os.path.join(script_dir, "preprocessing", "results", "gpac_11067ea92_final_output.json"),
        'cups_2.4.5': os.path.join(script_dir, "preprocessing", "results", "cups_2.4.5_final_output.json"),
        'shapelib_1.5.0': os.path.join(script_dir, "preprocessing", "results", "shapelib_1.5.0_final_output.json"),
        'libming_0.4.8': os.path.join(script_dir, "preprocessing", "results", "libming_0.4.8_final_output.json"),
        'lrzip_0.631': os.path.join(script_dir, "preprocessing", "results", "lrzip_0.631_final_output.json"),
        'lrzip_0.641': os.path.join(script_dir, "preprocessing", "results", "lrzip_0.641_final_output.json"),
        'libxml2_2.11.5': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.11.5_final_output.json"),
        'libxml2_2.9.3': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.9.3_final_output.json"),
        'imagemagick_7.1.2-8': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-8_final_output.json"),
        'imagemagick_7.1.2-14': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-14_final_output.json"),
        'imagemagick_7.1.2-15': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-15_final_output.json"),
        'openssl_1.1.0a': os.path.join(script_dir, "preprocessing", "results", "openssl_1.1.0a_final_output.json"),
        'bzip2_1.0.6': os.path.join(script_dir, "preprocessing", "results", "bzip2_1.0.6_final_output.json"),
        'binutils_2.27': os.path.join(script_dir, "preprocessing", "results", "binutils_2.27_final_output.json"),
        'binutils_2.31.1': os.path.join(script_dir, "preprocessing", "results", "binutils_2.31.1_final_output.json"),
        'nasm_2.14rc0': os.path.join(script_dir, "preprocessing", "results", "nasm_2.14rc0_final_output.json"),
        'jpegoptim_1.4.5': os.path.join(script_dir, "preprocessing", "results", "jpegoptim_1.4.5_final_output.json"),
        'recutils_1.8': os.path.join(script_dir, "preprocessing", "results", "recutils_1.8_final_output.json"),
        'gnu_patch_2.7.6': os.path.join(script_dir, "preprocessing", "results", "gnu_patch_2.7.6_final_output.json"),
    }
    
    total_functions = 0
    
    for lib_name, file_path in libraries_info.items():
        try:
            with open(file_path) as f:
                data = json.load(f)
            graph = json_graph.node_link_graph(data, edges="links")
            functions = [node for node in graph.nodes() if node not in ['free', 'malloc', 'calloc', 'realloc']]
            count = len(functions)
            total_functions += count
            print(f"  {lib_name:<10} : {count:>4} functions")
        except Exception as e:
            print(f"  {lib_name:<10} : ERROR - {e}")
    
    print("-" * 50)
    print(f"  {'TOTAL':<10} : {total_functions:>4} functions")
    print()

def interactive_library_selection():
    """Interactive library selection for users."""
    print("\nInteractive Library Selection")
    print("=" * 50)
    
    # Show available libraries
    list_libraries()
    
    print("Select libraries to process:")
    print("1. GraphicsMagick only")
    print("2. libzip only")
    print("3. libgd only")
    print("4. libpng only")
    print("5. curl only")
    print("6. cups only")
    print("7. ffmpeg only")
    print("8. gpac only")
    print("9. libxml2 only")
    print("10. shapelib only")
    print("11. vim only")
    print("12. All libraries")
    print("13. Custom selection")

    all_libs = ['graphicsmagick', 'libzip', 'libgd', 'libpng', 'curl',
                'cups', 'ffmpeg', 'gpac_11067ea92', 'libxml2', 'shapelib', 'vim']

    while True:
        try:
            choice = input("\nEnter your choice (1-13): ").strip()

            single_map = {
                '1': 'graphicsmagick', '2': 'libzip', '3': 'libgd',
                '4': 'libpng', '5': 'curl', '6': 'cups',
                '7': 'ffmpeg', '8': 'gpac_11067ea92', '9': 'libxml2',
                '10': 'shapelib', '11': 'vim',
            }
            if choice in single_map:
                return [single_map[choice]]
            elif choice == '12':
                return list(all_libs)
            elif choice == '13':
                print("\nCustom selection:")
                libraries = []
                for lib in all_libs:
                    if input(f"Include {lib}? (y/n): ").strip().lower().startswith('y'):
                        libraries.append(lib)
                if not libraries:
                    print("No libraries selected. Please try again.")
                    continue
                return libraries
            else:
                print("Invalid choice. Please enter a number 1-13.")
        except KeyboardInterrupt:
            print("\nOperation cancelled.")
            exit(0)
        except EOFError:
            print("\nOperation cancelled.")
            exit(0)

def print_experiment_descriptions():
    """Print descriptions of all experiments."""
    print("\nAblation Study Experiments:")
    print("=" * 70)
    print("Experiment 1: Baseline")
    print("  - Function code only + ask UAF/DF")
    print()
    print("Experiment 2: With Free Summary")
    print("  - Function code + free summary + ask UAF/DF")
    print()
    print("Experiment 3: With Path Constraints")
    print("  - Function code + free summary + path constraint + ask UAF/DF")
    print()
    print("Experiment 4: With Satisfiability Analysis")
    print("  - Function code + free summary + path constraint + satisfiability")
    print("  - + ask UAF/DF")
    print()
    print("Experiment 5: Full Pipeline with Verification")
    print("  - Function code + free summary + path constraint + satisfiability")
    print("  - + ask UAF/DF + final verification")
    print("=" * 70)
    print()

def interactive_analysis_options():
    """Interactive configuration for analysis options."""
    print("\nAnalysis Configuration")
    print("=" * 50)
    
    # Show experiment descriptions
    print_experiment_descriptions()
    
    # Experiment selection
    print("Select which experiment(s) to run:")
    print("1-5: Run a specific experiment")
    print("all: Run all experiments sequentially")
    
    while True:
        experiment_input = input("\nEnter experiment number (1-5 or 'all', default: 1): ").strip().lower()
        if not experiment_input:
            experiments = [1]
            break
        if experiment_input == 'all':
            experiments = [1, 2, 3, 4, 5]
            break
        try:
            exp_num = int(experiment_input)
            if 1 <= exp_num <= 5:
                experiments = [exp_num]
                break
            else:
                print("Invalid experiment number. Please enter 1-5 or 'all'.")
        except ValueError:
            print("Invalid input. Please enter 1-5 or 'all'.")
    
    # Verification runs (only relevant for experiment 5)
    verification_runs = 1
    if 5 in experiments:
        while True:
            try:
                verification_runs_input = input("Number of final verification runs for Experiment 5 (default: 1): ").strip()
                if not verification_runs_input:
                    verification_runs = 1
                    break
                verification_runs = int(verification_runs_input)
                if verification_runs < 1:
                    print("Number of verification runs must be at least 1")
                    continue
                if verification_runs > 20:
                    print("Warning: Setting more than 20 verification runs may take a very long time")
                    confirm = input("Continue anyway? (y/n): ").lower().strip()
                    if confirm not in ['y', 'yes']:
                        continue
                break
            except ValueError:
                print("Invalid number. Please enter a valid integer.")
    
    print(f"\nConfiguration set:")
    if len(experiments) == 1:
        print(f"  Running Experiment: {experiments[0]}")
    else:
        print(f"  Running Experiments: {', '.join(map(str, experiments))}")
    if 5 in experiments:
        print(f"  Final verification runs (Exp 5): {verification_runs}")
    
    return experiments, verification_runs

EXP_CONFIG_NAMES = {
    # Numbered in TRUE cumulative stage order (S1..S7). The three interproc rungs
    # (3/4/5) share the with_path_constraints config; env flags set in main()
    # gate which evidence the verdict actually reads, so the isolation is genuine.
    1: 'baseline',
    2: 'with_free_summary',        # S1: + free summary
    3: 'with_path_constraints',    # S2: + path constraints only (use-site + cross-frame OFF via env)
    4: 'with_path_constraints',    # S3: + use-site            (cross-frame OFF via env)
    5: 'with_path_constraints',    # S4: + cross-frame / interproc (full, no env flags)
    6: 'with_satisfiability',      # S5: + feasibility / comprehensive
    7: 'full_pipeline',            # S7: + secondary verification
}


def _run_all_work(all_work, parallelism, log_file, ui_state, status_queue, use_live_ui):
    """Dispatch every (library, experiment, function) work item through ONE pool.

    `all_work` is a list of tuples produced by main()'s flatten step:
        (library_name, agent_class, call_graph_path, function_name,
         function_idx_in_lib, total_in_lib, experiment_num, config,
         verification_runs, output_dir)

    Flattening across libraries is what makes `--parallelism N` actually keep N
    workers busy: previously libraries ran sequentially and small libs (1-2
    functions) left workers idle. Per-(lib,exp) "Starting"/"Completed" markers
    are still emitted for log-grep compatibility — they just no longer gate
    when the next pair starts.
    """
    if not all_work:
        return

    # Per-(lib, exp) remaining counter; when it hits 0 we emit the completion marker.
    from collections import Counter
    remaining = Counter()
    for w in all_work:
        remaining[(w[0], w[6])] += 1
    pair_totals = dict(remaining)

    # Pre-emit Starting markers in order, so log readers see the run plan up front.
    seen = []
    for w in all_work:
        key = (w[0], w[6])
        if key not in seen:
            seen.append(key)
            lib, exp = key
            logging.info(f"\n{'#'*70}")
            logging.info(f"# Starting Experiment {exp} for {lib.upper()} "
                         f"({pair_totals[key]} function(s))")
            logging.info(f"{'#'*70}")

    if parallelism <= 1:
        # Sequential path: drive _process_one_function inline in submission order.
        completed_per_pair = Counter()
        for w in all_work:
            (lib, agent_class, cg, fn, idx, total_in_lib,
             exp, config, vruns, odir) = w
            _process_one_function(lib, agent_class, cg, fn, idx, total_in_lib,
                                  exp, config, vruns, odir)
            completed_per_pair[(lib, exp)] += 1
            if completed_per_pair[(lib, exp)] == pair_totals[(lib, exp)]:
                logging.info(f"\n{'#'*70}")
                logging.info(f"# Completed Experiment {exp} for {lib.upper()}")
                logging.info(f"{'#'*70}")
        return

    # Parallel path: ONE pool for the entire run.
    initargs = (log_file, status_queue, use_live_ui, _CLEAN_INCOMPLETE)
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=parallelism,
        initializer=_init_worker,
        initargs=initargs,
    )
    interrupted = False
    captured_procs = []
    completed_per_pair = Counter()
    try:
        future_to_meta = {}
        for w in all_work:
            (lib, agent_class, cg, fn, idx, total_in_lib,
             exp, config, vruns, odir) = w
            fut = executor.submit(_process_one_function, lib, agent_class, cg, fn,
                                  idx, total_in_lib, exp, config, vruns, odir)
            future_to_meta[fut] = (lib, exp, fn)

        completed = 0
        total = len(future_to_meta)
        try:
            for fut in concurrent.futures.as_completed(future_to_meta):
                completed += 1
                lib, exp, name = future_to_meta[fut]
                try:
                    _func, ok, err = fut.result()
                    status = "OK" if ok else f"FAIL ({err})"
                    logging.info(f"[{lib}] [{completed}/{total}] {status}: {name}")
                except Exception as e:
                    logging.error(f"[{lib}] worker for {name} raised: {e}")
                    logging.error(traceback.format_exc())
                # Per-(lib,exp) completion marker so log-grep behaviour matches the
                # old per-library flow.
                completed_per_pair[(lib, exp)] += 1
                if completed_per_pair[(lib, exp)] == pair_totals[(lib, exp)]:
                    logging.info(f"\n{'#'*70}")
                    logging.info(f"# Completed Experiment {exp} for {lib.upper()}")
                    logging.info(f"{'#'*70}")
        except KeyboardInterrupt:
            interrupted = True
            # Snapshot worker procs while executor still tracks them, then
            # SIGTERM each one so they break out of any in-flight HTTP read
            # instead of holding shutdown(wait=True) hostage.
            captured_procs = list((getattr(executor, '_processes', None) or {}).values())
            for fut in future_to_meta:
                fut.cancel()
            for proc in captured_procs:
                try:
                    if proc.is_alive():
                        proc.terminate()
                except Exception:
                    pass
    finally:
        try:
            executor.shutdown(wait=not interrupted, cancel_futures=True)
        except Exception:
            pass
        if interrupted:
            # Backstop: SIGKILL any worker that ignored SIGTERM.
            deadline = time.time() + 3.0
            for proc in captured_procs:
                try:
                    remaining_t = max(0.0, deadline - time.time())
                    proc.join(timeout=remaining_t)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=1.0)
                except Exception:
                    pass
    if interrupted:
        logging.warning("Run interrupted by user; workers terminated")
        raise KeyboardInterrupt

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Process functions from a call graph with ablation study experiments')
    # NOTE: --library accepts any key from libraries_config (defined below),
    # plus 'all' for the original 11-entry benchmark set. The valid key list is
    # validated at runtime (after libraries_config is constructed) rather than
    # baked into argparse choices=, because the codebase set grows over time
    # (originally 11 old-benchmark libs; now also 24+ versioned SpaceWarp targets
    # like bzip2_1.0.6, openssl_1.1.0a, ffmpeg_n7.1.2, etc.). Use --list to print
    # the full set with function counts.
    parser.add_argument('--library', type=str, default=None,
                       help='Which library to process. Run --list to see all valid keys '
                            "(includes both old benchmark names like 'libpng' and "
                            "versioned SpaceWarp targets like 'bzip2_1.0.6'). 'all' runs "
                            'the original 11-entry benchmark set.')
    parser.add_argument('--list', action='store_true', help='List available libraries and their function counts')
    parser.add_argument('--interactive', action='store_true', help='Use interactive mode to select libraries')
    parser.add_argument('--start-from', type=str, help='Start processing from this function name')
    parser.add_argument('--start-index', type=int, help='Start processing from this function index (0-based)')
    parser.add_argument('--reverse', action='store_true', help='Process functions in reverse order (bottom-up)')
    parser.add_argument('--experiment', type=str, default='all',
                       help='Experiment number to run (1-5 or "all" for all experiments, default: 1)')
    parser.add_argument('--verification-runs', type=int, default=1,
                       help='Number of final verification runs for Experiment 5 (default: 1)')
    parser.add_argument('--max-functions', type=int, default=None,
                       help='Process at most this many functions (after start-from / start-index slicing). Useful for smoke tests.')
    parser.add_argument('--parallelism', type=int, default=1,
                       help='Number of functions to process concurrently. With vLLM the server batches '
                            'concurrent requests automatically. Default 1 (sequential).')
    parser.add_argument('--targets-file', type=str, default=None, metavar='FILE',
                       help='Restrict the run to only the function names listed in FILE '
                            '(one name per line; "#" starts a comment, blank lines ignored). '
                            'Useful for pre-filtered scans — e.g. functions whose body '
                            'mentions free/release/destroy, dramatically shortens full-corpus '
                            'scans. The list is intersected with the graph; names not in the '
                            'graph are silently skipped. Order in FILE is preserved. Composes '
                            'with --start-from / --start-index / --reverse / --max-functions, '
                            'which all operate on the filtered list.')
    parser.add_argument('--output-dir', type=str, default='output', metavar='DIR',
                       help='Root dir (relative to this script) for per-function verdicts: '
                            'DIR/<library>_all/experiment_N/<fn>/. Default "output". Use a '
                            'separate dir (e.g. output_sweep) to keep a full-codebase sweep '
                            'from touching an existing run. Scorer\'s --output-dir must match.')
    parser.add_argument('--clean-incomplete', action='store_true',
                       help='Crash recovery: skip functions with a complete (non-empty) '
                            'final_verification_<N>.txt; for any function whose dir exists but '
                            'is INCOMPLETE (killed mid-run), DELETE it and redo from scratch so '
                            'no truncated stage cache is reused. Off by default.')
    args = parser.parse_args()

    global _CLEAN_INCOMPLETE
    _CLEAN_INCOMPLETE = args.clean_incomplete
    
    # Handle list option
    if args.list:
        list_libraries()
        return
    
    # Parse experiment argument
    experiments_to_run = []
    if args.experiment.lower() == 'all':
        experiments_to_run = [1, 2, 3, 4, 5]
    elif ',' in args.experiment:
        # Explicit ORDERED list, e.g. "5,4,3,2,1". Order is preserved and the run
        # is experiment-major, so a seed-FIRST order lets experiment 5 populate
        # shared_preprocessing once; experiments 4/3/2 then HIT the cache instead
        # of recomputing the free-summary/path/interproc stages (which 'all' =
        # [1,2,3,4,5] does NOT — it runs 5 last, so 2/3/4 each recompute). Same
        # verdicts; this only changes execution order for cache efficiency.
        try:
            experiments_to_run = [int(x) for x in args.experiment.split(',') if x.strip()]
        except ValueError:
            print("Error: --experiment list must be comma-separated integers 1-7 (e.g. 5,4,3,2,1)")
            return
        if not experiments_to_run or not all(1 <= e <= 7 for e in experiments_to_run):
            print("Error: --experiment values must each be 1-7")
            return
    else:
        try:
            exp_num = int(args.experiment)
            if 1 <= exp_num <= 7:
                experiments_to_run = [exp_num]
            else:
                print("Error: --experiment must be 1-7, a list like 7,6,5,4,3,2,1, or 'all'")
                return
        except ValueError:
            print("Error: --experiment must be 1-7, a list like 7,6,5,4,3,2,1, or 'all'")
            return

    # Ablation isolation of the two inter-procedural stages (S2/S3). Set the env
    # switches ONCE here (before the worker pool is forked, so children inherit
    # them) so the comprehensive verdict ignores the excluded evidence. Experiments
    # 3/4/5 share the with_path_constraints config + shared_preprocessing cache;
    # the flags below restrict which evidence the verdict reads (exp5 reads all).
    if experiments_to_run == [3]:        # S2: path constraints only
        os.environ['SPACEWARP_USE_SITES'] = '0'
        os.environ['SPACEWARP_INTERPROC'] = '0'
    elif experiments_to_run == [4]:      # S3: path + use-site (no cross-frame)
        os.environ['SPACEWARP_INTERPROC'] = '0'
    
    # Validate verification runs
    if args.verification_runs < 1:
        print("Error: --verification-runs must be at least 1")
        return
    if args.verification_runs > 20:
        print("Warning: Setting more than 20 verification runs may take a very long time")
        confirm = input("Continue anyway? (y/n): ").lower().strip()
        if confirm not in ['y', 'yes']:
            return
    
    # Determine which libraries to process
    if args.interactive or args.library is None:
        # Use interactive mode
        libraries_to_process = interactive_library_selection()
        experiments_to_run, verification_runs = interactive_analysis_options()
        library_suffix = "interactive_selection"
    else:
        # Use command line argument
        if args.library == 'all':
            # Original 11-entry benchmark set (paper/baseline reproduction).
            libraries_to_process = ['graphicsmagick', 'libzip', 'libgd', 'libpng', 'curl', 'cups', 'ffmpeg', 'gpac_11067ea92', 'libxml2', 'shapelib', 'vim']
            library_suffix = 'all_libraries'
        elif args.library == 'all_cve':
            # Full ground-truth benchmark across 20 codebases (45 CVEs, 72 unique
            # target functions in ground_truth_config.json).
            #
            # Multi-version codebases include EVERY version any CVE requires, not
            # just the one with the largest function-coverage. The targets-file
            # filter (later in this script) silently skips functions not present
            # in a given library's graph, so each library only processes the
            # functions actually relevant to its CVEs. Functions shared across
            # versions get processed once per version (some duplicate work, but
            # results are version-correct per CVE).
            #
            # Per-CVE→version routing for the CHECKER lives in
            # check_benchmark_results.py's CVE_TO_LIBDIR.
            #
            # Paired with `--targets-file benchmark_all_cve_targets.txt`.
            libraries_to_process = [
                # cups/shapelib use the VERSIONED keys: only cups_2.4.5 /
                # shapelib_1.5.0 graphs exist, and the scorer routes their CVEs
                # to those output dirs (GT_TO_LIBDIR). Plain 'cups'/'shapelib'
                # would silently drop CVE-2023-34241 and CVE-2022-0699.
                'graphicsmagick', 'libzip', 'libgd', 'libpng',
                # curl: CVE-2018-16840 in base 'curl'; CVE-2026-3805 in 8.18.0.
                'curl', 'curl_8.18.0',
                'cups_2.4.5',
                # ffmpeg: each CVE lives in a distinct release — all three needed.
                'ffmpeg_n6.1.1', 'ffmpeg_n7.0', 'ffmpeg_n7.1.2',
                'gpac_11067ea92', 'shapelib_1.5.0',
                # libxml2: minimized to 2 versions — 2.9.3 covers 4 CVEs, 2.11.5 covers CVE-2023-45322.
                'libxml2_2.9.3', 'libxml2_2.11.5',
                'libming_0.4.8',
                # lrzip: 5 CVEs need 0.631, 1 CVE (CVE-2022-26291) needs 0.641.
                'lrzip_0.631', 'lrzip_0.641',
                # imagemagick: 7.1.2-8 (CVE-2025-65955), -14 (CVE-2026-25983), -15 (CVE-2026-28687).
                'imagemagick_7.1.2-8', 'imagemagick_7.1.2-14', 'imagemagick_7.1.2-15',
                'openssl_1.1.0a', 'bzip2_1.0.6',
                # binutils: CVE-2016-4487 in 2.27, CVE-2018-20623 in 2.31.1.
                'binutils_2.27', 'binutils_2.31.1',
                'nasm_2.14rc0', 'jpegoptim_1.4.5',
                'recutils_1.8', 'gnu_patch_2.7.6',
                # sqlite removed: CVE-2015-3415 is CWE-763 (invalid free),
                # not CWE-416 (UAF) or CWE-415 (DF) — out of scope for this pipeline.
            ]
            library_suffix = 'all_cve'
        elif args.library == 'bench8':
            # The 8-CVE recall gate: ONLY the 5 codebases those CVEs live in.
            # Avoids the spurious shared-name matches that `all_cve` produces
            # (e.g. ImageMagick also has a body-less `ThrowException`), so the
            # 8-CVE run stays clean and still gets a single dashboard.
            libraries_to_process = ['libgd', 'libzip', 'curl', 'libpng', 'graphicsmagick']
            library_suffix = 'bench8'
        elif ',' in args.library:
            # Comma-separated explicit set, e.g. "graphicsmagick,libgd,curl,curl_8.18.0".
            # Runs all listed libraries in ONE invocation so the work list flattens
            # across them and --parallelism N stays saturated GLOBALLY (not just
            # within a single codebase). Pair with --targets-file to restrict to
            # specific functions; the per-library filter silently skips names not
            # present in a given graph, so a union targets list is fine.
            libraries_to_process = [s.strip() for s in args.library.split(',') if s.strip()]
            library_suffix = 'multi'
        else:
            libraries_to_process = [args.library]
            library_suffix = args.library
        verification_runs = args.verification_runs
    
    # Set up logging to save console output to a file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    # Create experiment-specific log file name
    if len(experiments_to_run) == 1:
        log_file = os.path.join(log_dir, f"{library_suffix}_experiment_{experiments_to_run[0]}_{timestamp}.log")
    else:
        log_file = os.path.join(log_dir, f"{library_suffix}_all_experiments_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()  # Also output to console
        ]
    )
    
    # Disable HTTP request logs from external libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # Also disable other noisy loggers if needed
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    
    logging.info(f"Starting processing, log saved to: {log_file}")
    logging.info(f"Processing libraries: {', '.join(libraries_to_process)}")
    if len(experiments_to_run) == 1:
        logging.info(f"Running Experiment: {experiments_to_run[0]}")
    else:
        logging.info(f"Running Experiments: {', '.join(map(str, experiments_to_run))}")
    if 5 in experiments_to_run:
        logging.info(f"Final verification runs (Experiment 5): {verification_runs}")
    if args.parallelism < 1:
        logging.error("--parallelism must be >= 1")
        return
    if args.parallelism > 1:
        logging.info(f"Parallelism: {args.parallelism} concurrent functions")
    
    # Get the script directory to create absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define library configurations
    libraries_config = {
        'graphicsmagick': {
            'agent_class': GmAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "gm_final_output.json")
        },
        'libzip': {
            'agent_class': LibzipAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libzip_final_output.json")
        },
        'libgd': {
            'agent_class': LibgdAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libgd_final_output.json")
        },
        'libpng': {
            'agent_class': LibpngAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libpng_final_output.json")
        },
        'curl': {
            'agent_class': CurlAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "curl_final_output.json")
        },
        'cups': {
            'agent_class': CupsAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "cups_final_output.json")
        },
        'ffmpeg': {
            'agent_class': FfmpegAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_final_output.json")
        },
        'libxml2': {  # base alias -> 2.9.3 (routing is fully versioned via libdir_for_cve)
            'agent_class': Libxml2Agent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.9.3_final_output.json")
        },
        'shapelib': {
            'agent_class': ShapelibAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "shapelib_final_output.json")
        },
        'vim': {
            'agent_class': VimAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "vim_final_output.json")
        },
        # === new versioned targets (per preprocessed build) =====================
        # Each entry points at the corresponding preprocessing/<dir>/<codebase>_graph_first_step.json
        # produced by vuln_analysis/preprocessing/build_scripts/preprocess_all.sh.
        'gm_1.3.26': {
            'agent_class': GmAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "gm_1.3.26_final_output.json")
        },
        'curl_8.18.0': {
            'agent_class': CurlAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "curl_8.18.0_final_output.json")
        },
        'ffmpeg_n6.1.1': {
            'agent_class': FfmpegAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n6.1.1_final_output.json")
        },
        'ffmpeg_n7.0': {
            'agent_class': FfmpegAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n7.0_final_output.json")
        },
        'ffmpeg_n7.1.2': {
            'agent_class': FfmpegAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "ffmpeg_n7.1.2_final_output.json")
        },
        'gpac_11067ea92': {
            'agent_class': GpacAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "gpac_11067ea92_final_output.json")
        },
        'cups_2.4.5': {
            'agent_class': CupsAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "cups_2.4.5_final_output.json")
        },
        'shapelib_1.5.0': {
            'agent_class': ShapelibAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "shapelib_1.5.0_final_output.json")
        },
        'libming_0.4.8': {
            'agent_class': LibmingAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libming_0.4.8_final_output.json")
        },
        'lrzip_0.631': {
            'agent_class': LrzipAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "lrzip_0.631_final_output.json")
        },
        'lrzip_0.641': {
            'agent_class': LrzipAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "lrzip_0.641_final_output.json")
        },
        'libxml2_2.11.5': {
            'agent_class': Libxml2Agent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.11.5_final_output.json")
        },
        'libxml2_2.9.3': {
            'agent_class': Libxml2Agent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "libxml2_2.9.3_final_output.json")
        },
        'imagemagick_7.1.2-8': {
            'agent_class': ImageMagickAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-8_final_output.json")
        },
        'imagemagick_7.1.2-14': {
            'agent_class': ImageMagickAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-14_final_output.json")
        },
        'imagemagick_7.1.2-15': {
            'agent_class': ImageMagickAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "imagemagick_7.1.2-15_final_output.json")
        },
        'openssl_1.1.0a': {
            'agent_class': OpensslAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "openssl_1.1.0a_final_output.json")
        },
        'bzip2_1.0.6': {
            'agent_class': Bzip2Agent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "bzip2_1.0.6_final_output.json")
        },
        'binutils_2.27': {
            'agent_class': BinutilsAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "binutils_2.27_final_output.json")
        },
        'binutils_2.31.1': {
            'agent_class': BinutilsAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "binutils_2.31.1_final_output.json")
        },
        'nasm_2.14rc0': {
            'agent_class': NasmAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "nasm_2.14rc0_final_output.json")
        },
        'jpegoptim_1.4.5': {
            'agent_class': JpegoptimAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "jpegoptim_1.4.5_final_output.json")
        },
        'recutils_1.8': {
            'agent_class': RecutilsAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "recutils_1.8_final_output.json")
        },
        'gnu_patch_2.7.6': {
            'agent_class': GnuPatchAgent,
            'call_graph_path': os.path.join(script_dir, "preprocessing", "results", "gnu_patch_2.7.6_final_output.json")
        },
    }

    # Validate every requested library is actually configured. Argparse no longer
    # enforces choices= (the set grew past the original 11-entry benchmark to
    # include 24+ versioned SpaceWarp targets — see comment near --library above);
    # this runtime check catches typos and points at the real key list.
    _unknown = [lib for lib in libraries_to_process if lib not in libraries_config]
    if _unknown:
        logging.error(
            f"Unknown library key(s): {_unknown}. "
            f"Valid keys ({len(libraries_config)} total): "
            f"{sorted(libraries_config.keys())}"
        )
        return

    # ---- Pre-pass: resolve each library's filtered function list + start index.
    # Done up front so the single run-wide live dashboard knows the grand total
    # (all libraries x all experiments) before any processing begins.
    lib_jobs = []  # (library_name, agent_class, call_graph_path, functions, start_idx)
    for library_name in libraries_to_process:
        config = libraries_config[library_name]
        call_graph_path = config['call_graph_path']
        agent_class = config['agent_class']

        # Check if the call graph file exists
        if not os.path.exists(call_graph_path):
            logging.error(f"Call graph file not found for {library_name}: {call_graph_path}")
            continue

        logging.info(f"\nLoading {library_name} call graph from: {call_graph_path}")

        # Load the graph to get all function names
        with open(call_graph_path) as f:
            data = json.load(f)
        graph = json_graph.node_link_graph(data, edges="links")

        # Get all function nodes (excluding standard library functions)
        functions = []
        for node_id in graph.nodes():
            if node_id not in ['free', 'malloc', 'calloc', 'realloc']:
                functions.append(node_id)

        logging.info(f"Found {len(functions)} functions to process for {library_name}")

        # --targets-file: restrict to a curated subset. Applied BEFORE
        # --start-from / --start-index / --reverse / --max-functions so those
        # slicing flags operate on the filtered (typically much smaller) list.
        #
        # File format (section-aware):
        #   - A line `# === lib key: KEY ===` opens a section that BINDS all
        #     following functions to processing-library KEY. Those functions
        #     are only applied when processing that library.
        #   - Functions appearing BEFORE any section header are "unbound" and
        #     apply to EVERY library (backward-compat with the flat
        #     benchmark_8cve_targets.txt which has no section headers).
        #   - '#' starts a comment; blank lines ignored; order preserved.
        #
        # This binding prevents cross-codebase contamination: common names
        # like `main` (jpegoptim) or `fill_buffer` (lrzip) that also exist in
        # other graphs no longer leak into the wrong codebase.
        if args.targets_file:
            try:
                unbound = []                  # functions before any section header
                bound = {}                    # libkey -> [functions]
                current_libkey = None
                with open(args.targets_file) as _f:
                    for raw in _f:
                        # Detect section header: "# === lib key: KEY ==="
                        hdr = re.search(r'#\s*===\s*lib key:\s*([^\s=]+)\s*===',
                                        raw)
                        if hdr:
                            current_libkey = hdr.group(1).strip()
                            bound.setdefault(current_libkey, [])
                            continue
                        name = raw.split('#', 1)[0].strip()
                        if not name:
                            continue
                        if current_libkey is None:
                            unbound.append(name)
                        else:
                            bound[current_libkey].append(name)
            except OSError as e:
                logging.error(f"--targets-file: cannot read "
                              f"{args.targets_file}: {e}")
                return
            # Functions relevant to THIS library = unbound + this lib's section.
            wanted = list(dict.fromkeys(unbound + bound.get(library_name, [])))
            in_graph = set(functions)
            kept = [n for n in wanted if n in in_graph]
            missing = len(wanted) - len(kept)
            logging.info(
                f"--targets-file {args.targets_file}: "
                f"{len(wanted)} bound to '{library_name}', {len(kept)} present "
                f"in graph ({missing} not in graph, skipped)"
            )
            if not kept:
                logging.warning(
                    f"No functions bound to '{library_name}' matched its "
                    f"graph; skipping this library."
                )
                continue
            functions = kept

        # Determine starting point
        start_idx = 0
        if args.start_from:
            if args.start_from in functions:
                start_idx = functions.index(args.start_from)
                logging.info(f"Starting from function: {args.start_from} (index {start_idx}) in {library_name}")
            else:
                logging.warning(f"Function {args.start_from} not found in {library_name} call graph. Starting from beginning.")
        elif args.start_index is not None:
            if 0 <= args.start_index < len(functions):
                start_idx = args.start_index
                logging.info(f"Starting from index {start_idx} (function: {functions[start_idx]}) in {library_name}")
            else:
                logging.warning(f"Index {args.start_index} out of range (0-{len(functions)-1}) for {library_name}. Starting from beginning.")

        # Reverse the functions list if requested
        if args.reverse:
            logging.info(f"Processing {library_name} functions in reverse order (bottom-up)")
            functions = functions[::-1]
            if args.start_from or args.start_index is not None:
                # Recalculate start_idx in the reversed list
                start_idx = 0
                if args.start_from:
                    if args.start_from in functions:
                        start_idx = functions.index(args.start_from)
                elif args.start_index is not None:
                    if 0 <= args.start_index < len(functions):
                        start_idx = len(functions) - args.start_index - 1

        # Optionally cap how many functions get processed (smoke-test path).
        if args.max_functions is not None:
            end_idx = min(start_idx + args.max_functions, len(functions))
            functions = functions[:end_idx]
            logging.info(f"--max-functions {args.max_functions}: limiting to functions[{start_idx}:{end_idx}] -> {functions[start_idx:end_idx]}")

        lib_jobs.append((library_name, agent_class, call_graph_path, functions, start_idx))

    if not lib_jobs:
        logging.warning("No libraries with functions to process; nothing to do.")
        return

    grand_total = sum(len(fns[sidx:]) for (_, _, _, fns, sidx) in lib_jobs) * len(experiments_to_run)

    # ---- One run-wide live dashboard for the whole run (parallel + TTY only).
    # Owning the Live/_UIState/queue/drainer here (instead of per library) means a
    # single persistent panel spans every library/experiment — no per-library
    # teardown and rebuild, and overall progress across all functions.
    use_live_ui = (args.parallelism > 1) and sys.stdout.isatty()
    if use_live_ui:
        manager = multiprocessing.Manager()
        status_queue = manager.Queue()
        ui_state = _UIState(grand_total, experiment_label=",".join(map(str, experiments_to_run)))
        stop_event = threading.Event()
        drainer = threading.Thread(
            target=_drain_status_queue,
            args=(ui_state, status_queue, stop_event),
            daemon=True,
        )
        drainer.start()
        live_ctx = Live(
            _UIRenderable(ui_state),
            refresh_per_second=8,
            console=Console(),
            transient=False,
            vertical_overflow="crop",  # never render past the screen -> no overlap
        )
        suppress_ctx = _suppress_console_log_handlers()
    else:
        manager = status_queue = ui_state = stop_event = drainer = None
        live_ctx = contextlib.nullcontext()
        suppress_ctx = contextlib.nullcontext()

    # Flatten every (library, experiment, function) into a single work list so
    # ONE ProcessPoolExecutor stays saturated for the whole run. The previous
    # design built a fresh pool per library, which left workers idle on libs
    # with 1-2 target functions (most of the 8-CVE gate). Verdicts are
    # unchanged — this is pure scheduling.
    all_work = []
    for (library_name, agent_class, call_graph_path, functions, start_idx) in lib_jobs:
        for experiment_num in experiments_to_run:
            config = agent_class.get_ablation_config(EXP_CONFIG_NAMES[experiment_num])
            logging.info(f"Plan: {library_name.upper()} exp {experiment_num} "
                         f"({len(functions) - start_idx} fn) — {config['description']}")
            for i, function_name in enumerate(functions[start_idx:], start=start_idx):
                output_dir = os.path.join(script_dir, args.output_dir,
                                          f"{library_name}_all",
                                          f"experiment_{experiment_num}",
                                          function_name)
                all_work.append((library_name, agent_class, call_graph_path,
                                 function_name, i, len(functions),
                                 experiment_num, config, verification_runs,
                                 output_dir))

    logging.info(f"Total work items: {len(all_work)}  parallelism: {args.parallelism}")

    interrupted = False
    try:
        with suppress_ctx, live_ctx:
            _run_all_work(all_work, args.parallelism, log_file,
                          ui_state, status_queue, use_live_ui)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if stop_event is not None:
            stop_event.set()
        if drainer is not None:
            drainer.join(timeout=2)
        if manager is not None:
            try:
                manager.shutdown()
            except Exception:
                pass

    if interrupted:
        logging.warning("Run interrupted by user; workers terminated.")
        raise KeyboardInterrupt

    logging.info("\n" + "="*70)
    logging.info("All experiments completed successfully!")
    logging.info("="*70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # _run_all_work already terminates workers and re-raises;
        # here we just exit cleanly without dumping a traceback.
        print("\nInterrupted by user. Exiting.", file=sys.stderr)
        sys.exit(130)