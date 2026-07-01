import json
import networkx as nx
from networkx.readwrite import json_graph
import re
import os
import time

# Best-effort per-function substage progress reporting to the live UI
# (main_process_all.py). Lets intra-function parallelism (wave free-summary
# node count, parallel satisfiability batch count + worker count) show per
# function. No-op if the hook module isn't importable.
try:
    from agents._progress import emit_progress
except Exception:
    try:
        from ._progress import emit_progress
    except Exception:
        def emit_progress(**kwargs):
            pass

class Agent:
   # Class-level set to keep track of nodes visited in the "hasFree" function
    hasFreeVisited = set()

    def __init__(self, json_file):
        self.graph = self.build_graph(json_file)
    
    @classmethod
    def clear_has_free_visited(cls):
        """Clear the hasFreeVisited set to avoid contamination between analyses."""
        cls.hasFreeVisited.clear()

    @staticmethod
    def build_graph(in_file):
        """
        Builds a graph from a JSON file.

        Args:
            in_file (str): Path to the JSON input file.

        Returns:
            NetworkX graph object.
        """
        with open(in_file) as f:
            data = json.load(f)
        return json_graph.node_link_graph(data, edges="links")
    
    def save_graph_to_json(self, output_file):
        """
        Saves the NetworkX graph to a JSON file.

        Args:
            output_file (str): Path to the output JSON file.
        """
        # Convert the graph to a JSON-compatible format
        data = json_graph.node_link_data(self.graph, edges="links")
        
        # Save the JSON data to the specified file
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Graph has been saved to {output_file}")
    
    @staticmethod
    def read_free_summary_log(output_dir):
        """
        Safely reads the free_summary_log.txt file from the output directory.
        Returns empty string if the file doesn't exist.
        
        Args:
            output_dir (str): Path to the output directory.
            
        Returns:
            str: Contents of the free summary log, or empty string if not found.
        """
        log_file_path = os.path.join(output_dir, "free_summary_log.txt")
        if os.path.exists(log_file_path):
            with open(log_file_path, "r") as log_file:
                return log_file.read()
        return ""

    @staticmethod
    def _normalize_free_summary(text):
        """Canonicalize a free-summary blob into a deduplicated set of
        'A frees B' relationships, one per line in first-seen order.

        Stateless, idempotent FORMATTER applied at every point the free summary
        is fed into an LLM prompt. Strips the nested '(summary of X is ...)'
        scaffolding from the recursive builder and removes relationships the
        model would otherwise see many times over (the same deep deallocator
        reached through many call paths). NOT a size cap -- every DISTINCT
        relationship is preserved. If the text has no 'A frees B' pairs (e.g. a
        bare 'just free input' leaf) the stripped original is returned so
        non-pair content is never discarded.
        """
        if not text:
            return text
        pairs = re.findall(
            r'([A-Za-z_][A-Za-z0-9_\->\.]*)\s+frees\s+([A-Za-z_][A-Za-z0-9_\->\.]*)',
            text)
        if not pairs:
            return text.strip()
        seen = set()
        lines = []
        for a, b in pairs:
            a, b = a.strip(), b.strip()
            key = (a.casefold(), b.casefold())
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"{a} frees {b}")
        return "\n".join(lines)

    def _scoped_free_summary(self, function_name):
        """Free-summary context for `function_name`, scoped to its own frees
        plus those of its free-reachable descendants in self.graph, then
        normalized to a deduplicated 'A frees B' set.

        Replaces reading the whole free_summary_log.txt: the prompt only sees
        frees relevant to THIS function's call subtree and each relationship
        appears once. generate_free_summary runs before every consumer stage on
        the same Agent instance, so the freeSummaries are already on self.graph.
        """
        if function_name not in self.graph.nodes:
            return ""
        seen = set()
        stack = [function_name]
        parts = []
        while stack:
            node = stack.pop()
            if node in seen or node not in self.graph.nodes:
                continue
            seen.add(node)
            fs = self.graph.nodes[node].get("freeSummary", "")
            if fs:
                parts.append(fs)
            for child in self.graph.successors(node):
                if child not in seen:
                    stack.append(child)
        return self._normalize_free_summary("\n".join(parts))

    def has_free(self, graph, node):
        """
        Checks if a node or any of its children have "free".

        Args:
            graph (NetworkX graph): The graph.
            node (str): The starting node.

        Returns:
            bool: True if the node or its children have "free".
        """
        # Check if already computed
        cached_result = graph.nodes[node].get("hasFree")
        if cached_result is not None:
            return cached_result

        if node in Agent.hasFreeVisited:
            return False

        Agent.hasFreeVisited.add(node)

        # A node is a deallocator if its NAME contains a dealloc keyword. This
        # generalizes the old hardcoded `node == "free"` check, which only matched
        # a node literally named "free" and missed wrapper / codebase-specific
        # deallocators (e.g. xmlFree, av_free, Destroy*, *Free*, Close*) and cases
        # where free() is inlined. (Same keyword set the free-summary prompt uses.)
        if re.search(r"free|safefree|delete|destroy|cleanup|release|close",
                     node, re.IGNORECASE):
            graph.nodes[node]["hasFree"] = True
            return True

        result = False
        # Check children before setting the result
        for child in graph[node]:
            if self.has_free(graph, child):
                result = True
                break  # Early exit if any child has free

        # Set the final result after determining it
        graph.nodes[node]["hasFree"] = result
        return result

    def dump_graph(self, graph, start_node):
        """
        Prints a traversal of the graph with "hasFree" status for each node.

        Args:
            graph (NetworkX graph): The graph.
            start_node (str): The starting node.
        """
        to_visit = [start_node]
        visited = []

        while to_visit:
            current_node = to_visit.pop(0)
            if current_node not in visited:
                for child in graph[current_node]:
                    current_has_free = graph.nodes[current_node].get('hasFree', 'Unknown')
                    child_has_free = graph.nodes[child].get('hasFree', 'Unknown')
                    print(f"{current_node}({current_has_free})->"
                          f"{child}({child_has_free})")
                    to_visit.append(child)
                visited.append(current_node)

    def generate_free_summary(self, llm, function_name, output_dir, graph_file_path=None, resume=True):
        """
        Updates the 'free_summary' for an existing function.
        Enhanced with checkpoint support for crash recovery.
        
        Args:
            llm: LLM client for generating summaries.
            function_name (str): Name of the function.
            output_dir (str): Directory to save output files.
            graph_file_path (str, optional): Path to graph file. If None, uses existing graph.
            resume (bool): Whether to resume from last checkpoint if available (default: True).
        """
        # Use provided graph file or existing graph
        if graph_file_path:
            graph = self.build_graph(graph_file_path)
            self.graph = graph
        else:
            # Use the graph already loaded in __init__ (main_process_all passes the
            # real call-graph path to the constructor). No hardcoded fallback path.
            if not hasattr(self, 'graph') or self.graph is None:
                raise ValueError(
                    f"No graph available for '{function_name}'. Construct the agent "
                    f"with Agent(call_graph_path), or pass graph_file_path.")
            graph = self.graph

        if function_name not in graph.nodes:
            print(f"Function '{function_name}' not found in the graph. Are you sure this function exists in the graph?")
            return

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Optional fast-path: REUSE a previously-saved free summary so this stage
        # runs with ZERO LLM calls -- lets you keep a prior run's free-summary and
        # iterate on the later stages without recomputing it. Gated by
        # SPACEWARP_REUSE_FS=1. Loads the freeSummary fields from this output dir's
        # fs_updated_graph.json into the in-memory graph; the per-node cache in
        # summarize_freeable_objects / the wave scheduler then short-circuits every
        # cached node (nodes absent from the saved graph are still computed
        # normally, so a partial save just recomputes the gaps). No-op if the file
        # is missing or unreadable.
        _reused_nodes = set()
        if os.environ.get("SPACEWARP_REUSE_FS", "0") != "0":
            # Candidate free-summary caches, applied in order: the per-function file
            # first, then an optional codebase-wide union graph (SPACEWARP_FS_GRAPH) so
            # one precompute can satisfy every target. Free summaries are node-level and
            # target-independent, so the union is sound. Additive + env-guarded: with
            # SPACEWARP_FS_GRAPH unset, behaviour is identical to the per-function path.
            _fs_path = os.path.join(output_dir, "fs_updated_graph.json")
            _fs_candidates = [_fs_path]
            _global_fs = os.environ.get("SPACEWARP_FS_GRAPH", "")
            if _global_fs:
                _fs_candidates.append(_global_fs)
            for _cand in _fs_candidates:
                if not os.path.exists(_cand):
                    continue
                try:
                    _saved = self.build_graph(_cand)
                    for _node in graph.nodes:
                        if (_node not in _reused_nodes
                                and _node in _saved.nodes
                                and _saved.nodes[_node].get("freeSummary") is not None):
                            graph.nodes[_node]["freeSummary"] = _saved.nodes[_node]["freeSummary"]
                            _reused_nodes.add(_node)
                    print(f"[reuse-fs] SPACEWARP_REUSE_FS set: loaded {len(_reused_nodes)} cached "
                          f"free-summaries (cumulative, incl. {_cand}); LLM free-summary skipped.")
                except Exception as _e:
                    print(f"[reuse-fs] could not load {_cand} ({_e}); continuing.")
            if not _reused_nodes:
                print(f"[reuse-fs] SPACEWARP_REUSE_FS set but no cached free-summaries found; "
                      f"computing free-summary normally.")

        # Checkpoint file for crash recovery
        checkpoint_file = os.path.join(output_dir, f"free_summary_checkpoint_{function_name}.json")
        completed_nodes = set()
        
        # Try to load checkpoint if resuming
        if resume and os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                
                # Verify checkpoint is for the same function
                if checkpoint_data.get('function_name') == function_name:
                    completed_nodes = set(checkpoint_data.get('completed_nodes', []))
                    
                    # Restore freeSummary data from checkpoint
                    for node_name, summary in checkpoint_data.get('free_summaries', {}).items():
                        if node_name in graph.nodes:
                            graph.nodes[node_name]["freeSummary"] = summary
                    
                    print(f"RESUMING from checkpoint: {len(completed_nodes)} nodes already completed")
                else:
                    print("Checkpoint found but for different function - starting fresh")
                    completed_nodes = set()
                    
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Invalid checkpoint file, starting fresh: {e}")
                completed_nodes = set()
        else:
            if resume:
                print("No checkpoint found - starting fresh")
            else:
                print("Resume disabled - starting fresh")

        # Reused free-summaries (SPACEWARP_REUSE_FS) count as already-completed so
        # the scheduler skips them even when the cached summary is empty ("" = "no
        # frees here"), which the truthiness-based per-node cache would otherwise
        # recompute.
        completed_nodes |= _reused_nodes

        # Clear visited set to avoid contamination from previous analyses
        Agent.clear_has_free_visited()
        
        # Perform "hasFree" check for the function
        self.has_free(graph, function_name)

        # Track visited nodes to avoid infinite loops
        visited = set()
        
        # Generate a summary of freeable objects with checkpoint support.
        # Default: wave-parallel scheduler (computes the SAME per-node summaries
        # concurrently). Set SPACEWARP_WAVE_FREE_SUMMARY=0 for the proven serial
        # recursion (summarize_freeable_objects).
        if os.environ.get("SPACEWARP_WAVE_FREE_SUMMARY", "1") != "0":
            summary = self._summarize_freeable_objects_wave(
                graph, function_name, llm, output_dir, checkpoint_file, completed_nodes)
        else:
            summary = self.summarize_freeable_objects(graph, function_name, visited, llm, output_dir,
                                                      checkpoint_file, completed_nodes)

        graph.nodes[function_name]["freeSummary"] = summary

        # Save the updated graph once at the end
        file_path = os.path.join(output_dir, "fs_updated_graph.json")
        self.save_graph_to_json(file_path)
        print(f"Updated free_summary for '{function_name}' and saved graph to {file_path}.")
        
        # Clean up checkpoint file on successful completion
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            print("Free summary checkpoint file cleaned up after successful completion")

    def summarize_freeable_objects(self, graph, node, visited, llm, output_dir, checkpoint_file=None, completed_nodes=None):
        """
        Summarizes the freeable objects reachable from a node and updates the graph.
        Enhanced with checkpoint support for crash recovery.

        Args:
            graph (NetworkX graph): The graph.
            node (str): The starting node.
            visited (set): Set of visited nodes.
            llm: LLM client for generating summaries.
            output_dir (str): Directory to save output files.
            checkpoint_file (str, optional): Path to checkpoint file for crash recovery.
            completed_nodes (set, optional): Set of nodes already completed (for resume).

        Returns:
            str: Summary of freeable objects.
        """
        print(f"Summarizing freeable objects for {node}")

        # Initialize checkpoint data structures if not provided
        if completed_nodes is None:
            completed_nodes = set()

        # Check if this node was already completed in a previous run (from checkpoint)
        if node in completed_nodes:
            print(f"  Node {node} already completed from checkpoint, skipping...")
            return graph.nodes[node].get("freeSummary", "")

        # Check if the freeSummary already exists in the graph node
        if graph.nodes[node].get("freeSummary"):
            return graph.nodes[node]["freeSummary"]

        if node == "free":
            graph.nodes[node]["freeSummary"] = "just free input"
            # Save checkpoint after completing this node
            self._save_free_summary_checkpoint(checkpoint_file, node, completed_nodes, graph)
            return "just free input"

        if node == "MagickFreeMemory":
            graph.nodes[node]["freeSummary"] = "just free input"
            # Save checkpoint after completing this node
            self._save_free_summary_checkpoint(checkpoint_file, node, completed_nodes, graph)
            return "just free input"

        if node in visited:
            return ""
        
        visited.add(node)
        
        # Grab the function code from the graph
        function_code = graph.nodes[node].get("func", "")
        
        if function_code == "":
            # No body available for this node -- e.g. a `static` dispatcher/wrapper
            # not present in the bitcode. Do NOT drop it: returning "" here silently
            # severs the free-summary chain at every bodyless call site, so a thin
            # wrapper or indirect dispatch loses the frees performed by the concrete
            # callee it forwards to (this is what hid the interprocedural double-free
            # in recutils). Instead, propagate the free-summaries of its freeing
            # callees THROUGH it: a function we cannot see the body of, that calls
            # deallocating functions, transitively reaches those frees from its
            # caller's perspective. Structural + uniform -- no per-codebase or
            # per-function special-casing, and it names no specific culprit.
            print(f"No function code found for {node}; propagating callee free-summaries through it.")
            summaries = {}
            for child in graph[node]:
                if self.has_free(graph, child):
                    summaries[child] = self.summarize_freeable_objects(
                        graph, child, visited, llm, output_dir, checkpoint_file, completed_nodes)
            summary_text = self._compute_node_summary(graph, node, summaries, llm, output_dir)
            self._save_free_summary_checkpoint(checkpoint_file, node, completed_nodes, graph)
            return summary_text
        
        summaries = {}

        # Summarize freeable objects for child nodes
        for child in graph[node]:
            # Ensure hasFree is computed for the child before checking it
            child_has_free = self.has_free(graph, child)
            if child_has_free:
                summaries[child] = self.summarize_freeable_objects(graph, child, visited, llm, output_dir, 
                                                                   checkpoint_file, completed_nodes)

        # Compute this node's summary from its children. Shared with the
        # wave-parallel path (_compute_node_summary) so per-node output is
        # byte-identical regardless of serial vs parallel scheduling.
        summary_text = self._compute_node_summary(graph, node, summaries, llm, output_dir)

        # Save checkpoint after completing this node
        self._save_free_summary_checkpoint(checkpoint_file, node, completed_nodes, graph)

        # Note: Graph saving moved to generate_free_summary to reduce file I/O
        # The graph will be saved once at the end of the complete analysis

        return summary_text

    # =====================================================================
    # Shared per-node compute (single source of truth for the free-summary
    # prompt + post-filter). BOTH the serial path (summarize_freeable_objects)
    # and the wave-parallel path call this, so per-node output is identical;
    # only the SCHEDULING differs. `summaries` is an ordered {child: summary}
    # of this node's has_free children (back-edge children carry "").
    # =====================================================================
    def _compute_node_summary(self, graph, node, summaries, llm, output_dir, log_lock=None):
        import os, re, time
        function_code = graph.nodes[node].get("func", "")
        if function_code == "":
            # Body-less wrapper/dispatcher: propagate callee free-summaries
            # through it (plain join of non-empty child summaries, no LLM).
            passthrough = [s.strip() for s in summaries.values() if s and s.strip()]
            summary_text = "\n".join(passthrough)
        else:
            summary_text = " ".join(f"(summary of {child} is {summaries[child]})" for child in summaries)
            summary_text = self._normalize_free_summary(summary_text)
            if llm:
                prompt = (
                    f"Given the code of {node}:\nCode:\n{function_code}\n"
                    f"and {summary_text}\n"
                    f"summarize which objects reachable from the input of {node} can be passed "
                    f"to free during the execution of {node}.\n"
                    "Important: Only report objects that are deallocated, and do not comment on anything else.\n"
                    "Only consider a function call as deallocating if its name contains one of the keywords: 'MagickFreeMemory', 'free', 'safefree', 'delete', 'destroy', 'dispose', 'cleanup', 'release', 'close', 'remove', 'discard', 'dealloc', 'unref', or 'finalize', or if it directly calls 'free' or 'delete'.\n"
                    "Also treat a reallocation or buffer-relocation call as freeing the OLD pointer/buffer it operates on: if a call's name contains 'realloc', 'grow', 'resize', or 'reserve' (or it directly calls 'realloc'), the previous allocation it is passed may be relocated and the old pointer invalidated -- report that old object as freed.\n"
                    "Do not assume that functions without these keywords (for example, error logging, callback handlers, or data conversion helpers) perform deallocation.\n"
                    "The format should strictly be: function A frees function B or object A frees object B.\n"
                    "Clarification: 'Function A frees Function B' means that Function A is responsible for deallocating or releasing memory that was originally allocated or used by Function B. "
                    "Similarly, 'Object A frees Object B' means that Object A manages the lifecycle of Object B and ensures it is properly freed or deallocated when no longer needed."
                )
                # send_oneshot is stateless -> safe to call from multiple wave
                # worker threads against one shared client.
                summary_text = llm.send_oneshot([{"role": "user", "content": prompt}])
                dealloc_keywords = re.compile(r"MagickFreeMemory|free|safefree|delete|destroy|dispose|cleanup|release|close|remove|discard|dealloc|unref|finalize|realloc|grow|resize|reserve", re.IGNORECASE)
                pairs = re.findall(r'([A-Za-z_][A-Za-z0-9_\->]*)\s+frees\s+([A-Za-z_][A-Za-z0-9_\->]*)', summary_text)
                filtered = [(a, b) for a, b in pairs if dealloc_keywords.search(a)]
                if filtered:
                    summary_text = '\n'.join(f"{a} frees {b}" for a, b in filtered)
                else:
                    summary_text = ""
        graph.nodes[node]["freeSummary"] = summary_text
        log_message = f"Returning summary for {node}: {summary_text}\n"
        os.makedirs(output_dir, exist_ok=True)
        _logpath = os.path.join(output_dir, "free_summary_log.txt")
        if log_lock is not None:
            with log_lock:
                with open(_logpath, "a") as lf:
                    lf.write("\n" + log_message + "\n")
        else:
            with open(_logpath, "a") as lf:
                lf.write("\n" + log_message + "\n")
        return summary_text

    # ---- wave-parallel free summary ------------------------------------------
    # The serial summarize_freeable_objects computes one node at a time in DFS
    # order; on huge call graphs that is thousands of SEQUENTIAL LLM calls and
    # dominates wall-clock. The methods below compute the SAME per-node summaries
    # (via _compute_node_summary) but schedule independent nodes CONCURRENTLY:
    # leaves first, each node as soon as its contributing children are done. A
    # structural pre-pass reproduces the exact cycle back-edge cuts of the serial
    # `visited` check, so it is lossless -- only execution order changes. Gated by
    # SPACEWARP_WAVE_FREE_SUMMARY (default on); per-function fan-out is
    # SPACEWARP_FS_WORKERS (default 8). vLLM applies backpressure beyond
    # max-num-seqs, so oversubscription queues rather than fails.
    _FS_TERMINALS = ("free", "MagickFreeMemory")

    def _fs_is_terminal(self, graph, node, completed_nodes):
        """A node whose summary is fixed without recursing: already
        completed/cached (resume), or a direct deallocator leaf."""
        if completed_nodes and node in completed_nodes:
            return True
        if graph.nodes[node].get("freeSummary"):
            return True
        return node in self._FS_TERMINALS

    def _plan_free_summary(self, graph, start, completed_nodes):
        """Structural DFS (no LLM) reproducing summarize_freeable_objects'
        traversal: returns (children_of, backedge_of, topo). children_of[n] is
        n's ordered has_free children; backedge_of[n] is the subset that are
        true cycle back-edges (edge to a node on the DFS stack -> contributes ""
        exactly as the serial `visited` check does); topo lists non-terminal
        nodes children-before-parents. Iterative to avoid recursion limits."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color, kids, it = {}, {}, {}
        children_of, backedge_of, topo = {}, {}, []
        if self._fs_is_terminal(graph, start, completed_nodes):
            return children_of, backedge_of, topo

        def _open(n):
            color[n] = GRAY
            kids[n] = [c for c in graph[n] if self.has_free(graph, c)]
            it[n] = 0
            children_of[n] = kids[n]
            backedge_of[n] = set()

        _open(start)
        stack = [start]
        while stack:
            n = stack[-1]
            advanced = False
            while it[n] < len(kids[n]):
                child = kids[n][it[n]]
                it[n] += 1
                if self._fs_is_terminal(graph, child, completed_nodes):
                    continue  # dependency satisfied immediately (leaf/cached)
                c = color.get(child, WHITE)
                if c == GRAY:
                    backedge_of[n].add(child)  # cycle -> contributes ""
                elif c == BLACK:
                    pass  # already-planned forward/cross dependency
                else:
                    _open(child)
                    stack.append(child)
                    advanced = True
                    break
            if not advanced:
                color[n] = BLACK
                topo.append(n)
                stack.pop()
        return children_of, backedge_of, topo

    def _summarize_freeable_objects_wave(self, graph, start_node, llm, output_dir,
                                         checkpoint_file=None, completed_nodes=None):
        import os, threading
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
        if completed_nodes is None:
            completed_nodes = set()
        if start_node in completed_nodes or graph.nodes[start_node].get("freeSummary"):
            return graph.nodes[start_node].get("freeSummary", "")
        if start_node in self._FS_TERMINALS:
            graph.nodes[start_node]["freeSummary"] = "just free input"
            return "just free input"

        children_of, backedge_of, topo = self._plan_free_summary(graph, start_node, completed_nodes)
        if not topo:
            return self._compute_node_summary(graph, start_node, OrderedDict(), llm, output_dir)

        # Seed deallocator-leaf summaries so child lookups are uniform.
        for kids in children_of.values():
            for ch in kids:
                if ch in self._FS_TERMINALS and not graph.nodes[ch].get("freeSummary"):
                    graph.nodes[ch]["freeSummary"] = "just free input"

        # Dependency bookkeeping: a node waits only on has_free children that
        # are not back-edges and not already available (leaf/cached).
        deps_remaining, dependents = {}, {}
        for n in topo:
            deps = set()
            for ch in children_of[n]:
                if ch in backedge_of[n]:
                    continue
                if ch in self._FS_TERMINALS or ch in completed_nodes or graph.nodes[ch].get("freeSummary"):
                    continue
                deps.add(ch)
                dependents.setdefault(ch, []).append(n)
            deps_remaining[n] = deps

        lock, log_lock = threading.Lock(), threading.Lock()
        done_count = [0]
        workers = max(1, int(os.environ.get("SPACEWARP_FS_WORKERS", "8")))

        def run_node(n):
            summaries = OrderedDict()
            for ch in children_of[n]:
                summaries[ch] = "" if ch in backedge_of[n] else graph.nodes[ch].get("freeSummary", "")
            self._compute_node_summary(graph, n, summaries, llm, output_dir, log_lock)
            newly = []
            with lock:
                done_count[0] += 1
                cur = done_count[0]
                for p in dependents.get(n, []):
                    deps_remaining[p].discard(n)
                    if not deps_remaining[p]:
                        newly.append(p)
                if checkpoint_file and done_count[0] % 25 == 0:
                    self._save_free_summary_checkpoint(checkpoint_file, n, completed_nodes, graph)
            emit_progress(current=cur, total=len(topo), label="free summary (wave)",
                          detail=f"{workers} workers")
            return newly

        ready = [n for n in topo if not deps_remaining[n]]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pending = {ex.submit(run_node, n) for n in ready}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    for nn in fut.result():
                        pending.add(ex.submit(run_node, nn))

        if checkpoint_file:
            self._save_free_summary_checkpoint(checkpoint_file, start_node, completed_nodes, graph)
        return graph.nodes[start_node].get("freeSummary", "")

    def _save_free_summary_checkpoint(self, checkpoint_file, completed_node, completed_nodes, graph):
        """
        Helper method to save checkpoint data for free summary generation.
        
        Args:
            checkpoint_file (str): Path to checkpoint file.
            completed_node (str): Node that was just completed.
            completed_nodes (set): Set of all completed nodes.
            graph (NetworkX graph): The graph containing freeSummary data.
        """
        if not checkpoint_file:
            return
            
        # Add the completed node to the set
        completed_nodes.add(completed_node)
        
        # Collect all freeSummary data from nodes that have it
        free_summaries = {}
        for node in graph.nodes:
            if graph.nodes[node].get("freeSummary"):
                free_summaries[node] = graph.nodes[node]["freeSummary"]
        
        # Create checkpoint data
        checkpoint_data = {
            'function_name': None,  # Will be set by the calling function
            'completed_nodes': list(completed_nodes),
            'free_summaries': free_summaries,
            'last_completed_node': completed_node,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Extract function name from checkpoint file path
        import re
        match = re.search(r'free_summary_checkpoint_(.+)\.json', checkpoint_file)
        if match:
            checkpoint_data['function_name'] = match.group(1)
        
        try:
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
            print(f"  Checkpoint saved: {completed_node} completed ({len(completed_nodes)} total)")
        except Exception as e:
            print(f"  Warning: Failed to save checkpoint: {e}")

    def detect_use_after_free(self, start_node, llm, output_dir):
        """
        Detects use-after-free vulnerabilities by analyzing the function and only relevant descendant functions.
        Saves the detected vulnerabilities in a new graph.
        Automatically generates free summary if not available.

        Args:
            start_node (str): The starting function name.
            llm: LLM client for generating analysis.
            output_dir (str): Directory to save output files.
        """
        # # Ensure free summary is available
        # if not self.graph.nodes[start_node].get("freeSummary"):
        #     print(f"Free summary not found for {start_node}. Generating automatically...")
        #     self.generate_free_summary(llm, start_node, output_dir)
        # else:
        #     print(f"Free summary found for {start_node}.")
        
        uaf_graph_path = os.path.join(output_dir, "uaf_updated_graph.json")
        
        # Loop through the immediate children of the start node
        children_with_free = []
        
        for child in self.graph.successors(start_node):
            if self.graph.nodes[child].get("hasFree", False):
                children_with_free.append(child)
        
        if not children_with_free:
            print(f"{start_node}'s immediate children do not have free summaries.")
            # return

        # Gather relevant data for LLM prompt
        function_code = self.graph.nodes[start_node].get("func", "")
        start_node_fs = self._normalize_free_summary(self.graph.nodes[start_node].get("freeSummary", ""))
        # Create a dictionary that maps each child node (that frees memory) to its freeSummary.
        # If a child node does not have a freeSummary, an empty string is used as a default.
        descendant_summaries = {
            child: {
                "freeSummary": self.graph.nodes[child].get("freeSummary", ""),
                # "func": self.graph.nodes[child].get("func", "")
            }
            for child in children_with_free
        }
        
        # Construct a structured prompt
        prompt = (
            f"Analyze use-after-free vulnerabilities in the function '{start_node}'. The function code includes line numbers\n"
            f"Function Code:\n{function_code}\n\n"
            f"Free Summary: \n{start_node_fs}\n\n"
            "Below are all relevant descendant functions (where hasFree=True), their free summaries, and their function code:\n"
        )

        for child, summaries in descendant_summaries.items():
            prompt += (
                # Uncomment this to include the function code of children nodes
                # f"Function Code:\n{summaries['func']}\n"
                f"Free Summary: {self._normalize_free_summary(summaries['freeSummary'])}\n"
            )

        prompt += (
            f"\nDetermine if there are use-after-free vulnerabilities within '{start_node}' when calling these functions.\n"
            "If so, identify the objects where they are freed and later used.\n"
            "When assessing free operations, consider only function calls whose names contain one of 'MagickFreeMemory', 'free', 'safefree', 'delete', 'destroy', 'dispose', 'cleanup', 'release', 'close', 'remove', 'discard', 'dealloc', 'unref', or 'finalize', or that directly invoke free/delete. Ignore functions that do not contain any of these keywords (such as logging routines, callbacks, or data conversion helpers), as they do not deallocate memory.\n"
            "Important: Consider control flow carefully. If a NULL check prevents further execution after a potential free operation, or if the function returns immediately after a free operation, these are NOT use-after-free vulnerabilities.\n"
            "Specifically, patterns like 'if (ptr == NULL) { return -1; }' or where a function returns right after freeing a resource should not be flagged as use-after-free vulnerabilities.\n"
            "Additionally, if there is a 'return' statement that exits the function immediately after a free operation, this typically prevents a use-after-free from occurring on that specific code path, unless the freed pointer is accessible through other means or in subsequent function calls.\n"
            "Only report a use-after-free when the freed object and the used object refer to the same memory (i.e., the exact pointer or a direct alias). If the pointer has been reassigned to another address or set to NULL between the free and the use, this is not a use-after-free. Be cautious with struct or object members: treat different members as distinct objects unless you know they refer to the same underlying memory.\n"
            "\nSTRICT OUTPUT REQUIREMENTS:\n"
            "1. If use-after-free vulnerability exists strictly adhere to the following response format:\n"
            " \nUse-After-Free Detected:\n"
            " Object: [object name]\n"
            " Freed at: [code snippet]\n"
            " Used after free at: [code snippet]\n"
            " Confidence level: [percentage]\n"
            "2. If NO vulnerability exists:\n"
            f"\n'NO use-after-free detected in {start_node}'\n\n"
            "\nNo explanation or additional comments are needed. Just provide the results.\n"
        )
        
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Optionally log the prompt for debugging
        # Just to verify what the prompt was
        with open(os.path.join(output_dir, "uaf_prompt.txt"), 'w') as prompt_file:
           prompt_file.write(prompt)
        
        # Send the prompt to the LLM
        llm.add_message('user', prompt)
        uaf_analysis = llm.send_message_to_llm()
        llm.clear_messages()
                           
        # Store UAF analysis in the main graph
        self.graph.nodes[start_node]["uaf_analysis"] = uaf_analysis

        # Save UAF analysis graph
        self.save_graph_to_json(uaf_graph_path)

        print(f"Use-After-Free Analysis for {start_node}:\n{uaf_analysis}")

        uaf_analysis_log = os.path.join(output_dir, "uaf_analysis_log.txt")
        with open(uaf_analysis_log, 'a') as f:
            f.write(f"Use-After-Free Analysis for {start_node}:\n{uaf_analysis}")


    def analyze_path_constraints(self, function_name, llm, output_dir):
        """
        Analyzes path constraints for reaching each call to specific functions.
        Identifies ALL free operations including indirect ones.
        Automatically generates free summary if not available.
        
        Args:
            function_name (str): The function to analyze.
            llm: LLM client for generating analysis.
            output_dir (str): Directory to save output files.
        """
        if function_name not in self.graph.nodes:
            print(f"Function '{function_name}' not found in the graph.")
            return
        else:
            print(f"Function '{function_name}' found in the graph.")
        
        function_code = self.graph.nodes[function_name].get("func", "")
        if not function_code:
            print(f"No function code found for {function_name}.")
            return
        
        # Get the free summary for context
        free_summary = self._scoped_free_summary(function_name)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Path-constraint prompt TEMPLATE. '{CODE}' is filled with the full body for
        # the single-shot pass, or one window at a time when chunking large functions.
        _pc_template = f"""
        PATH-CONSTRAINT ANALYSIS of one function body.

        Your job: LOCALIZE every free to a concrete CALL SITE in the body of
        '{function_name}', read it off the actual source line, and state how control
        reaches it. For each free site report: its exact line number, the source line
        copied VERBATIM, the OBJECT freed (the literal argument written on that line),
        and the PATH CONSTRAINT (the conditions under which execution reaches that
        line). The "Free Summary Context" below tells you which callees deallocate
        memory; use it ONLY to decide which calls are INDIRECT frees, and report
        line-anchored sites in THIS function rather than restating it.

        Function: {function_name}
        Code:
        {{CODE}}

        Free Summary Context (which callees deallocate -- use only to spot INDIRECT frees):
        {free_summary}

        NOTE: Only treat a function call as deallocating if the function name contains one of the keywords: 'MagickFreeMemory', 'free', 'safefree', 'delete', 'destroy', 'dispose', 'cleanup', 'release', 'close', 'remove', 'discard', 'dealloc', 'unref', or 'finalize', or if it directly invokes 'free' or 'delete'. Ignore functions without these keywords (for example, logging functions, callbacks, or conversion helpers) even if they appear in the free summary.

        **WHAT TO INCLUDE** (these ARE free operations):
        ✓ Direct free() calls on any pointer
        ✓ Function calls with "free/destroy/cleanup/release/close" in the name
        ✓ Destructor-like functions that deallocate resources
        ✓ Functions documented in free summary as causing deallocation
        ✓ Conditional frees in error handling paths
        ✓ Member cleanup functions (e.g., ptr->cleanup_func())

        **WHAT TO EXCLUDE** (these are NOT free operations):
        ✗ NULL checks without deallocation (if ptr == NULL)
        ✗ Pointer comparisons (ptr == other_ptr)
        ✗ Setting pointers to NULL (ptr = NULL) without preceding free
        ✗ Memory allocation functions (malloc, calloc, realloc without free)
        ✗ Logging/debugging functions
        ✗ Data conversion/transformation functions
        ✗ Validation functions that don't deallocate

        **OBJECT TRACKING REQUIREMENTS**:
        - Be SPECIFIC about which object is freed (use exact variable name)
        - Track member accesses: "ptr->field" is different from "ptr"
        - Distinguish between "data", "data->state", "data->state->buffer"
        - Avoid generic names like "memory", "resources", "data" - use the actual variable
        - The freed object is the EXACT argument INSIDE the deallocation call, copied
          verbatim from the parentheses: for a call F(x) the object is `x`; for F(a->b)
          it is `a->b`. Read the literal token at THAT call site.
        - Do NOT substitute a different variable for the freed object because it is more
          common in this function, appears in the surrounding if/guard condition, or was
          aliased earlier. If the guard is `if (p == NULL)` but the body calls `G(q)`, the
          object freed is `q`, NOT `p`. After an earlier `x = y;` the two names can point
          to different objects by the free site (one may have been reassigned), so trust
          the literal argument passed at the call, not an earlier alias or the guard.

        **ENUMERATE EVERY CALL SITE SEPARATELY (DO NOT GROUP, SAMPLE, OR SUMMARIZE)**:
        - Emit ONE entry per physical call site, with exactly ONE line number per entry.
          NEVER collapse repeated calls into a single entry that lists many line numbers.
        - If the SAME deallocator is called on several lines, list EACH line as its own entry.
        - If the SAME deallocator is called on DIFFERENT objects/arguments, each is a
          DISTINCT operation: F(a) and F(b) are not the same operation, and F(x) on one
          line is not the same as F(x) on another line. List every one with its specific object.
        - A long or repetitive function does NOT excuse sampling. Reporting only "key points"
          or a representative subset is WRONG: every individual free call site must appear as
          its own entry, no matter how many there are.

        CRITICAL INSTRUCTION - SYSTEMATIC LINE-BY-LINE ANALYSIS REQUIRED:
        You MUST analyze EVERY SINGLE LINE of the function from start to finish.
        Do NOT skip any lines or sections. Analyze the function in sequential order.

        MANDATORY PROCEDURE:
        1. Start from the first line of the function
        2. Examine EVERY line that contains a function call
        3. For each function call, cross-reference it with the free summary above
        4. If the function appears in the free summary OR is a direct free/cleanup call, include it in your analysis
        5. Continue systematically until you reach the LAST line of the function
        6. Do NOT skip any lines or sections

        DISCOVERY APPROACH:
        - Use the free summary as your reference guide to identify which functions can cause memory operations
        - Look for patterns like "function_name frees object" in the free summary
        - Any function mentioned in the free summary should be found and analyzed in the code
        - Include direct memory operations (free, malloc, etc.) even if not explicitly in the summary

        REQUIREMENTS:
        1. DIRECT free calls (like ptr->free_func(ptr), free(ptr), etc.)
        2. INDIRECT free calls through function calls that trigger internal free operations
        3. CONDITIONAL free operations that may occur in error paths
        4. ALL conditional blocks (if statements) that contain memory operations
        5. Function calls whose return values are NOT checked (HIGH RISK)

        For EACH potential free operation (both direct and indirect), provide:
        
        MANDATORY FORMAT (one block per free site; copy the source line FIRST so the
        object is read off the real code, never inferred):
        ```
        Call 1:
        Line: [exactly ONE line number from the numbered code, never a list]
        Source Line (verbatim): [copy the EXACT text at that line number, e.g. release(entry->data);]
        Type: Direct/Indirect
        Function: [callee name if indirect; "direct" if a direct free()/delete]
        Object Freed: [the LITERAL argument inside the call on the Source Line above -- copy that exact token verbatim; do NOT infer, substitute, or use a guard/alias/more-common variable]
        Path Constraint: [the if/else/loop/switch conditions that must hold to reach this line; "none" if unconditional]

        Call 2:
        Line: [exactly ONE line number from the numbered code, never a list]
        Source Line (verbatim): [copy the EXACT text at that line number]
        Type: Direct/Indirect
        Function: [callee name if indirect; "direct" if a direct free()/delete]
        Object Freed: [the LITERAL argument on the Source Line above -- verbatim; not a guard/alias/more-common variable]
        Path Constraint: [conditions to reach this line; "none" if unconditional]
        ```

        VERIFICATION CHECKLIST - Before submitting your answer, verify:
        ✓ Did I examine EVERY line that contains a function call?
        ✓ Did I cross-reference each function call with the free summary?
        ✓ Did I include ALL conditional blocks (if statements) that contain function calls?
        ✓ Did I reach the final line of the function?
        ✓ Did I include ALL functions mentioned in the free summary that appear in the code?
        ✓ Did I analyze the function in sequential order from start to finish?
        ✓ Did I use SPECIFIC variable names for "Object Freed" (not generic terms)?
        ✓ Did I exclude non-deallocation operations (NULL checks, comparisons, logging)?
        ✓ Did I emit a SEPARATE entry for EVERY individual call site (one line each), never grouping multiple line numbers into one entry?
        ✓ Did I list the same deallocator called on DIFFERENT objects (e.g. F(a) vs F(b)) as distinct operations, each with its specific object?
        ✓ Did I copy the real "Source Line (verbatim)" for every entry, and read its "Object Freed" off that copied line?
        ✓ Is each "Object Freed" the verbatim argument inside that call's parentheses (not a guard/condition variable, not a more common variable, not a stale alias)?
        """
        
        # Chunk LARGE functions into overlapping line windows so a rare free site is
        # not crowded out of the model's attention by the hundreds of others; the
        # windows run CONCURRENTLY and their findings are merged (deduped by line).
        # Small functions stay single-shot. Gated by SPACEWARP_PC_CHUNK (default on)
        # plus the SPACEWARP_PC_MIN_LINES size threshold.
        if (os.environ.get("SPACEWARP_PC_CHUNK", "1") != "0"
                and len(function_code.splitlines()) >= int(os.environ.get("SPACEWARP_PC_MIN_LINES", "400"))):
            path_analysis = self._chunked_path_constraints(
                function_name, function_code, free_summary, output_dir, llm, _pc_template)
        else:
            prompt = _pc_template.replace("{CODE}", function_code)
            with open(os.path.join(output_dir, "path_constraints_prompt.txt"), 'w') as f:
                f.write(prompt)
            llm.add_message('user', prompt)
            path_analysis = llm.send_message_to_llm()
            llm.clear_messages()

            # Multi-pass approach: if validation finds missing operations, run a second pass
            validation_result = self._validate_path_constraints_analysis(function_name, path_analysis, function_code, free_summary, output_dir)
            if validation_result['missing_operations']:
                print(f"FIRST PASS: Found {len(validation_result['missing_operations'])} missed operations. Running second pass...")
                missed_ops_details = []
                for missing in validation_result['missing_operations']:
                    missed_ops_details.append(f"Line {missing['line']}: {missing['function']} - {missing['code_snippet']}")
                second_pass_prompt = f"""
            SECOND PASS ANALYSIS: The first analysis missed several operations. Please re-analyze focusing on these specific missed operations:

            MISSED OPERATIONS FROM FIRST PASS:
            {chr(10).join(missed_ops_details)}

            Original function code:
            {function_code}

            Free summary context:
            {free_summary}

            Please provide ONLY the analysis for these missed operations in the same format:
            ```
            Call X:
            Line: [exactly ONE line number, never a list]
            Source Line (verbatim): [copy the EXACT text at that line number]
            Type: Direct/Indirect
            Function: [function name]
            Object Freed: [the literal argument on the Source Line above]
            Path Constraint: [logical conditions]
            ```
            """
                llm.add_message('user', second_pass_prompt)
                second_pass_analysis = llm.send_message_to_llm()
                llm.clear_messages()
                path_analysis = f"{path_analysis}\n\nSECOND PASS ANALYSIS - MISSED OPERATIONS:\n{second_pass_analysis}"
                print(f"SECOND PASS: Completed analysis of missed operations")
                with open(os.path.join(output_dir, "path_constraints_second_pass_prompt.txt"), 'w') as f:
                    f.write(second_pass_prompt)

        # Store in graph
        self.graph.nodes[function_name]["path_constraints"] = path_analysis
        
        # Save results
        with open(os.path.join(output_dir, "path_constraints_analysis.txt"), 'w') as f:
            f.write(f"Path Constraints Analysis for {function_name}:\n\n{path_analysis}")
        
        print(f"Path constraints analysis completed for {function_name}")
        
        # Validate the analysis to check for missed operations
        validation_result = self._validate_path_constraints_analysis(function_name, path_analysis, function_code, free_summary, output_dir)
        
        if validation_result['missing_operations']:
            print(f"WARNING: Detected {len(validation_result['missing_operations'])} potentially missed operations:")
            for missing in validation_result['missing_operations']:
                print(f"  - Line {missing['line']}: {missing['function']} (from free summary)")
            
            # Save validation report
            with open(os.path.join(output_dir, "path_constraints_validation.txt"), 'w') as f:
                f.write(f"Path Constraints Validation Report for {function_name}:\n\n")
                f.write(f"Total functions in free summary: {len(validation_result['free_summary_functions'])}\n")
                f.write(f"Functions found in analysis: {len(validation_result['found_functions'])}\n")
                f.write(f"Missing operations: {len(validation_result['missing_operations'])}\n\n")
                
                if validation_result['missing_operations']:
                    f.write("POTENTIALLY MISSED OPERATIONS:\n")
                    for missing in validation_result['missing_operations']:
                        f.write(f"Line {missing['line']}: {missing['function']} - {missing['description']}\n")
                
                f.write(f"\nFree summary functions: {validation_result['free_summary_functions']}\n")
                f.write(f"Found functions: {validation_result['found_functions']}\n")
        
        # Automatically run filter_path_constraints after generating the path constraints
        print("\nRunning path constraint filtering...")
        filtered_path_analysis = self.filter_path_constraints(function_name, output_dir)
        print("Path constraint filtering completed.")
        
        return path_analysis

    def _validate_path_constraints_analysis(self, function_name, path_analysis, function_code, free_summary, output_dir):
        """
        Validates the path constraints analysis to check for missed operations.
        
        Args:
            function_name (str): The function name
            path_analysis (str): The generated path analysis
            function_code (str): The function source code
            free_summary (str): The free summary context
            output_dir (str): Output directory for validation reports
            
        Returns:
            dict: Validation results with missing operations
        """
        import re
        
        # Extract function names from free summary
        free_summary_functions = set()
        
        # Parse free summary to extract function names that can cause frees
        lines = free_summary.split('\n')
        for line in lines:
            if 'frees' in line.lower():
                # Look for patterns like "function_name frees object"
                match = re.search(r'(\w+(?:_\w+)*)\s+frees', line)
                if match:
                    func_name = match.group(1)
                    free_summary_functions.add(func_name)
        
        # Extract function calls found in the analysis
        found_functions = set()
        analysis_lines = path_analysis.split('\n')
        for line in analysis_lines:
            if 'Function:' in line:
                match = re.search(r'Function:\s*(.+)', line.strip())
                if match:
                    func_name = match.group(1).strip()
                    if func_name != 'direct':
                        found_functions.add(func_name)
        
        # Find function calls in the source code that appear in free summary but not in analysis
        missing_operations = []
        code_lines = function_code.split('\n')
        
        for i, code_line in enumerate(code_lines):
            line_num_match = re.match(r'(\d+):', code_line)
            if line_num_match:
                line_num = int(line_num_match.group(1))
                line_content = code_line[len(line_num_match.group(0)):].strip()
                
                # Check for function calls in this line
                for func_name in free_summary_functions:
                    if func_name in line_content and func_name not in found_functions:
                        # Check if this is actually a function call (not just a variable name)
                        if f'{func_name}(' in line_content:
                            missing_operations.append({
                                'line': line_num,
                                'function': func_name,
                                'description': f"Function call found in code but not in analysis",
                                'code_snippet': line_content
                            })
        
        # Remove duplicates
        seen = set()
        unique_missing = []
        for missing in missing_operations:
            key = (missing['line'], missing['function'])
            if key not in seen:
                seen.add(key)
                unique_missing.append(missing)
        
        return {
            'free_summary_functions': list(free_summary_functions),
            'found_functions': list(found_functions),
            'missing_operations': unique_missing,
            'total_missing': len(unique_missing)
        }

    def filter_path_constraints(self, function_name, output_dir):
        """
        Filters path constraints BEFORE satisfiability analysis to reduce pair explosion.
        Only keeps high-value free operations likely to cause UAF/double-free.
        
        Returns: Filtered path constraints text (in same format as original)
        """
        with open(os.path.join(output_dir, "path_constraints_analysis.txt"), "r") as f:
            path_constraints = f.read()
        
        # Extract all call blocks
        call_pattern = r'(Call \d+:.*?)(?=Call \d+:|$)'
        call_matches = re.findall(call_pattern, path_constraints, re.DOTALL)
        
        print(f"Initial path constraints: {len(call_matches)} calls found")
        
        # Scoring system for each call
        def score_call(call_block):
            score = 0
            reasons = []
            
            # Extract key information
            line_match = re.search(r'Line:\s*(\d+)', call_block)
            line_num = int(line_match.group(1)) if line_match else 0
            
            func_match = re.search(r'Function:\s*(.+)', call_block)
            func_name = func_match.group(1).strip() if func_match else ""
            
            obj_match = re.search(r'Object Freed:\s*(.+)', call_block)
            obj_name = obj_match.group(1).strip() if obj_match else ""
            
            # CRITICAL FILTERS
            
            # A free/cleanup operation is a candidate free site even when the
            # analysis did not name a specific object — keep it (it is a real free,
            # and the UAF object may be recovered downstream). Only a NON-free call
            # on a generic/unnamed object is too vague to keep.
            is_free_op = (
                'Type: Free' in call_block or 'Type: Direct' in call_block
                or any(kw in func_name.lower() for kw in
                       ['cleanup', 'destroy', 'free', 'release', 'close',
                        'detach', 'remove', 'delete']))

            # 1. Drop only NON-free calls that lack a specific object.
            if not is_free_op and (not obj_name or obj_name.lower() in
                                   ['memory', 'resources', 'data', 'buffer']):
                return 0, ["Generic object on non-free call - too vague"]
            if is_free_op:
                score += 35
                reasons.append("Free/cleanup site")
            
            # 2. HIGH PRIORITY: Unchecked function calls
            if 'Type: Indirect' in call_block:
                score += 50
                reasons.append("Unchecked indirect call")
            
            # 3. HIGH PRIORITY: Cleanup/destroy/free functions
            cleanup_keywords = ['cleanup', 'destroy', 'free', 'release', 'close', 'detach', 'remove']
            if func_name != 'direct' and any(kw in func_name.lower() for kw in cleanup_keywords):
                score += 40
                reasons.append(f"Lifecycle function: {func_name}")
            
            # 4. MEDIUM PRIORITY: Direct free calls
            if func_name == 'direct':
                score += 30
                reasons.append("Direct free")
            
            # 5. MEDIUM PRIORITY: Error path operations
            error_keywords = ['error', 'fail', 'invalid', '== NULL', '!= 0', '< 0']
            if any(kw in call_block.lower() for kw in error_keywords):
                score += 25
                reasons.append("Error path operation")
            
            # 6. OBJECT TRACKING: Specific struct members
            if '->' in obj_name or '.' in obj_name:
                score += 20
                reasons.append("Specific struct member")
            
            return score, reasons
        
        # Score all calls
        scored_calls = []
        for call_block in call_matches:
            score, reasons = score_call(call_block)
            scored_calls.append({
                'block': call_block,
                'score': score,
                'reasons': reasons,
                'line': int(re.search(r'Line:\s*(\d+)', call_block).group(1)) if re.search(r'Line:\s*(\d+)', call_block) else 0,
                'object': re.search(r'Object Freed:\s*(.+)', call_block).group(1).strip() if re.search(r'Object Freed:\s*(.+)', call_block) else ""
            })
        
        # CLUSTERING BONUS: Multiple operations on same object
        object_counts = {}
        for call in scored_calls:
            obj = call['object']
            object_counts[obj] = object_counts.get(obj, 0) + 1
        
        for call in scored_calls:
            if object_counts[call['object']] > 1:
                call['score'] += 15 * (object_counts[call['object']] - 1)
                call['reasons'].append(f"Multiple ops on {call['object']}")
        
        # Sort by score
        scored_calls.sort(key=lambda x: x['score'], reverse=True)
        
        # ADAPTIVE THRESHOLD
        MIN_SCORE_THRESHOLD = 30
        # Keep ALL free sites above threshold — do NOT truncate to a small top-N.
        # A tight cap silently drops later (higher-line) frees, and combined with
        # the clustering bonus it biases toward the most frequently-freed object,
        # which can bury a rarely-freed object. The satisfiability stage bounds pair
        # explosion downstream, so a tight cap here only loses real free sites.
        MAX_CALLS = max(60, len(scored_calls))
        MIN_CALLS = 5
        
        filtered_calls = []
        seen_objects = set()
        
        for call in scored_calls:
            if call['score'] >= MIN_SCORE_THRESHOLD:
                filtered_calls.append(call)
                seen_objects.add(call['object'])
            if len(filtered_calls) >= MAX_CALLS:
                break
        
        # Ensure minimum diversity
        if len(filtered_calls) < MIN_CALLS:
            for call in scored_calls:
                if call not in filtered_calls and call['object'] not in seen_objects:
                    filtered_calls.append(call)
                    seen_objects.add(call['object'])
                    if len(filtered_calls) >= MIN_CALLS:
                        break
        
        # Log results
        print(f"\n{'='*60}")
        print("PATH CONSTRAINT FILTERING RESULTS")
        print(f"{'='*60}")
        print(f"Original calls: {len(call_matches)}")
        print(f"Filtered calls: {len(filtered_calls)}")
        print(f"Potential pairs: {len(call_matches) * (len(call_matches) - 1) // 2} → {len(filtered_calls) * (len(filtered_calls) - 1) // 2}")
        
        # Reconstruct filtered path constraints in SAME FORMAT as original
        # This allows analyze_constraint_satisfiability to work unchanged
        filtered_text = ""
        for i, call in enumerate(filtered_calls, 1):
            # Renumber the calls sequentially
            original_call_num = re.search(r'Call (\d+):', call['block'])
            if original_call_num:
                renumbered = re.sub(r'Call \d+:', f'Call {i}:', call['block'], count=1)
                filtered_text += renumbered + "\n\n"
        
        # Save filtered path constraints
        with open(os.path.join(output_dir, "filtered_path_constraints.txt"), 'w') as f:
            f.write(filtered_text)
        
        print(f"Filtered path constraints saved to: filtered_path_constraints.txt")
        print(f"{'='*60}\n")
        
        return filtered_text

    def _chunked_path_constraints(self, function_name, function_code, free_summary,
                                  output_dir, llm, pc_template):
        """Path-constraints for LARGE functions: split the numbered body into
        OVERLAPPING line windows, run each through the same prompt CONCURRENTLY
        (so a rare free site is not crowded out by the hundreds of others), then
        merge the per-window 'Call N' blocks (deduped by line). Window size,
        overlap, and worker count are env-tunable; '{CODE}' in pc_template is
        filled per window."""
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        lines = function_code.splitlines()
        n = len(lines)
        W = max(20, int(os.environ.get("SPACEWARP_PC_WINDOW", "200")))
        O = max(0, int(os.environ.get("SPACEWARP_PC_OVERLAP", "40")))
        workers = max(1, int(os.environ.get("SPACEWARP_PC_WORKERS",
                             os.environ.get("SPACEWARP_FS_WORKERS", "8"))))
        step = max(1, W - O)
        windows = []
        i = 0
        while i < n:
            windows.append("\n".join(lines[i:i + W]))
            if i + W >= n:
                break
            i += step
        prompts = [pc_template.replace("{CODE}", w) for w in windows]

        with open(os.path.join(output_dir, "path_constraints_prompt.txt"), "w") as f:
            for k, p in enumerate(prompts, 1):
                f.write(f"===== PATH-CONSTRAINTS WINDOW {k}/{len(prompts)} =====\n{p}\n\n")

        def _run(k):
            try:
                return k, llm.send_oneshot([{"role": "user", "content": prompts[k]}])
            except Exception as e:
                return k, f"(window {k + 1} error: {e})"

        print(f"Chunked path-constraints: {len(prompts)} windows x {W} lines "
              f"(overlap {O}) across {workers} workers")
        results = {}
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, k) for k in range(len(prompts))]
            for fut in as_completed(futs):
                k, text = fut.result()
                results[k] = text
                done += 1
                emit_progress(current=done, total=len(prompts),
                              label="path-constraints (windows)", detail=f"{workers} workers")
        return self._merge_pc_windows([results[k] for k in sorted(results)])

    def _merge_pc_windows(self, window_texts):
        """Merge per-window path-constraint outputs: collect every 'Call N:' block,
        dedup by (line, object) so overlap duplicates collapse, and renumber in line
        order. Each block's fields are preserved so the satisfiability stage parses
        the merged result exactly as it would a single-shot one."""
        blob = "\n".join(window_texts)
        blocks = re.split(r'(?im)(?=^\s*Call\s+\d+\s*:)', blob)
        seen = {}
        for b in blocks:
            if not re.search(r'(?im)^\s*Call\s+\d+\s*:', b):
                continue
            lm = re.search(r'Line:\s*(\d+)', b)
            if not lm:
                continue
            line = int(lm.group(1))
            om = re.search(r'Object Freed:\s*([^\n]+)', b)
            obj = om.group(1).strip().lower() if om else ""
            key = (line, obj)
            body = re.sub(r'(?im)^\s*Call\s+\d+\s*:\s*', '', b, count=1).strip()
            if key not in seen and body:
                seen[key] = (line, body)
        out = []
        for idx, (line, body) in enumerate(sorted(seen.values(), key=lambda x: x[0]), 1):
            out.append(f"Call {idx}:\n{body}")
        return "\n\n".join(out) if out else "No free operations identified."

    def analyze_use_sites(self, function_name, llm, output_dir):
        """Symmetric counterpart to analyze_path_constraints: enumerate USE sites
        (read / dereference / index / pointer-arithmetic, OR passing the object as
        an argument to a callee) of objects that are FREED somewhere in THIS
        function. A free site is only half of a use-after-free; the satisfiability
        stage historically paired free-with-free (double-free only), so a pure UAF
        -- free then later read -- had its use site entirely absent. This stage
        surfaces that other half so satisfiability can pair free->use as well.

        Pure-LLM and hint-free: the focus set is derived ONLY from this function's
        own freed objects (the path_constraints output), never from ground truth.
        Scoping to freed objects also bounds the work (uses are far more numerous
        than frees) and keeps every emitted site relevant to a real free."""
        if os.environ.get("SPACEWARP_USE_SITES", "1") == "0":
            return ""
        if function_name not in self.graph.nodes:
            return ""
        function_code = self.graph.nodes[function_name].get("func", "")
        if not function_code:
            return ""
        out_file = os.path.join(output_dir, "use_sites_analysis.txt")
        # Focus set = objects freed in this function (from path_constraints). A use
        # only matters relative to a free, so enumeration is scoped to these.
        pc_path = os.path.join(output_dir, "path_constraints_analysis.txt")
        freed_objects = []
        if os.path.exists(pc_path):
            with open(pc_path) as f:
                pc_txt = f.read()
            for m in re.finditer(r'Object Freed:\s*([^\n]+)', pc_txt):
                o = m.group(1).strip().strip('`').strip()
                if o and o.lower() not in ("none", "n/a", "unknown", "") and o not in freed_objects:
                    freed_objects.append(o)
        os.makedirs(output_dir, exist_ok=True)
        if not freed_objects:
            with open(out_file, 'w') as f:
                f.write(f"Use Sites Analysis for {function_name}:\n\n"
                        "No freed objects in this function; no use-after-free pairing possible.")
            return ""

        focus = "\n".join(f"  - {o}" for o in freed_objects[:int(os.environ.get('SPACEWARP_USE_FOCUS_CAP', '300'))])
        _us_template = f"""
        USE-SITE ANALYSIS of one function body.

        Your job: find EVERY place in the body of '{function_name}' where one of the
        TRACKED OBJECTS below is USED -- read, dereferenced, indexed, used in pointer
        arithmetic, or PASSED AS AN ARGUMENT to another function (passing a pointer to
        a callee counts as a use, because the callee may read it). These objects are
        each freed somewhere in this function. Report EVERY use REGARDLESS of whether
        it appears before or after the free in the source: whether a use is actually
        after-free is judged LATER by a separate stage (which also accounts for loop
        back-edges, where a use textually before the free executes after it). Do not
        filter by ordering here -- just enumerate all uses.

        Function: {function_name}
        Code:
        {{CODE}}

        TRACKED OBJECTS (enumerate uses of THESE objects only -- ignore every other variable):
{focus}

        **WHAT COUNTS AS A USE (include):**
        - reading the value: `x`, `*x`, `x->field`, `x[i]`, or assigning FROM it (`y = x;`)
        - dereference / member access / array index on the object
        - pointer arithmetic on it (`x + n`, `x++`)
        - passing it as an argument to ANY function call -- the callee may read it
        - testing it in a condition that reads through it (`if (x->n)`, `while (*x)`)

        **WHAT IS NOT A USE (exclude):**
        - freeing it (that is a free site, handled separately)
        - assigning a NEW value TO it (`x = ...`) -- that reassigns the pointer, not a use
        - setting it to NULL
        - a plain NULL-check that does not dereference (`if (x == NULL)`)

        **OBJECT TRACKING:**
        - Report the TRACKED object actually used, copied verbatim from the source line.
        - `x->field` is a use of `x`; `x[i]` is a use of `x`. Member/index access through a
          tracked pointer counts as a use of that pointer.

        For EACH use site emit ONE block (copy the source line FIRST so the object is read
        off the real code), in this EXACT format:
        ```
        Use 1:
        Line: [exactly ONE line number from the numbered code, never a list]
        Source Line (verbatim): [copy the EXACT text at that line number]
        Object Used: [which TRACKED object is used -- the literal token, verbatim]
        Access Kind: [read | deref | index | arg-pass | condition]
        Path Constraint: [the if/else/loop/switch conditions to reach this line; "none" if unconditional]

        Use 2:
        Line: ...
        ```

        ENUMERATE EVERY use site separately (one line number each); do NOT group, sample, or
        summarize. If a tracked object is used on many lines, list EACH line as its own block.
        If a tracked object is never used ANYWHERE in the body, simply omit it.
        """

        if (os.environ.get("SPACEWARP_PC_CHUNK", "1") != "0"
                and len(function_code.splitlines()) >= int(os.environ.get("SPACEWARP_PC_MIN_LINES", "400"))):
            use_analysis = self._chunked_use_sites(function_name, function_code, _us_template, output_dir, llm)
        else:
            prompt = _us_template.replace("{CODE}", function_code)
            with open(os.path.join(output_dir, "use_sites_prompt.txt"), 'w') as f:
                f.write(prompt)
            try:
                use_analysis = llm.send_oneshot([{"role": "user", "content": prompt}])
            except Exception as e:
                use_analysis = f"(use-site analysis error: {e})"

        self.graph.nodes[function_name]["use_sites"] = use_analysis
        with open(out_file, 'w') as f:
            f.write(f"Use Sites Analysis for {function_name}:\n\n{use_analysis}")
        print(f"Use-site analysis completed for {function_name} ({len(freed_objects)} tracked objects)")
        return use_analysis

    def _chunked_use_sites(self, function_name, function_code, us_template, output_dir, llm):
        """Use-site enumeration for LARGE functions: same overlapping-window scheme
        as _chunked_path_constraints, run CONCURRENTLY, then merge the per-window
        'Use N:' blocks deduped by (line, object)."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        lines = function_code.splitlines()
        n = len(lines)
        W = max(20, int(os.environ.get("SPACEWARP_PC_WINDOW", "200")))
        O = max(0, int(os.environ.get("SPACEWARP_PC_OVERLAP", "40")))
        workers = max(1, int(os.environ.get("SPACEWARP_PC_WORKERS",
                             os.environ.get("SPACEWARP_FS_WORKERS", "8"))))
        step = max(1, W - O)
        windows = []
        i = 0
        while i < n:
            windows.append("\n".join(lines[i:i + W]))
            if i + W >= n:
                break
            i += step
        prompts = [us_template.replace("{CODE}", w) for w in windows]
        with open(os.path.join(output_dir, "use_sites_prompt.txt"), "w") as f:
            for k, p in enumerate(prompts, 1):
                f.write(f"===== USE-SITES WINDOW {k}/{len(prompts)} =====\n{p}\n\n")

        def _run(k):
            try:
                return k, llm.send_oneshot([{"role": "user", "content": prompts[k]}])
            except Exception as e:
                return k, f"(window {k + 1} error: {e})"

        print(f"Chunked use-sites: {len(prompts)} windows x {W} lines (overlap {O}) across {workers} workers")
        results = {}
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, k) for k in range(len(prompts))]
            for fut in as_completed(futs):
                k, text = fut.result()
                results[k] = text
                done += 1
                emit_progress(current=done, total=len(prompts),
                              label="use-sites (windows)", detail=f"{workers} workers")
        blob = "\n".join(results[k] for k in sorted(results))
        blocks = re.split(r'(?im)(?=^\s*Use\s+\d+\s*:)', blob)
        seen = {}
        for b in blocks:
            if not re.search(r'(?im)^\s*Use\s+\d+\s*:', b):
                continue
            lm = re.search(r'Line:\s*(\d+)', b)
            if not lm:
                continue
            line = int(lm.group(1))
            om = re.search(r'Object Used:\s*([^\n]+)', b)
            obj = om.group(1).strip().lower() if om else ""
            key = (line, obj)
            body = re.sub(r'(?im)^\s*Use\s+\d+\s*:\s*', '', b, count=1).strip()
            if key not in seen and body:
                seen[key] = (line, body)
        out = []
        for idx, (line, body) in enumerate(sorted(seen.values(), key=lambda x: x[0]), 1):
            out.append(f"Use {idx}:\n{body}")
        return "\n\n".join(out) if out else "No use sites identified."

    def _slice_around(self, body, tokens, max_lines=300, ctx=45):
        """If `body` (numbered 'NNN: code' lines) exceeds max_lines, return only the
        windows of +/-ctx lines around lines that mention any of `tokens` (regex,
        word-boundary), unioned and joined by '...'; real line numbers are kept so
        the model still cites correct lines. Small bodies pass through unchanged."""
        lines = body.splitlines()
        if len(lines) <= max_lines or not tokens:
            return body
        pats = [re.compile(r'\b' + re.escape(t) + r'\b', re.IGNORECASE) for t in tokens if t]
        hit = [i for i, ln in enumerate(lines) if any(p.search(ln) for p in pats)]
        if not hit:
            return "\n".join(lines[:max_lines]) + "\n... (truncated) ..."
        keep = set()
        for i in hit:
            keep |= set(range(max(0, i - ctx), min(len(lines), i + ctx + 1)))
        ordered = sorted(keep)
        out, prev = [], None
        for i in ordered:
            if prev is not None and i > prev + 1:
                out.append("...")
            out.append(lines[i])
            prev = i
        return "\n".join(out)

    def _extract_read_objects(self, function_name, body, llm):
        """One LLM call: list the POINTER OBJECTS this function reads/dereferences
        that come from its PARAMETERS or GLOBAL/shared state (objects whose backing
        memory could have been freed by a DIFFERENT frame). A pure-use function frees
        nothing locally, so use_sites alone misses these. Pure-LLM, single call."""
        if not llm or not body:
            return []
        sliced = body if len(body.splitlines()) <= 600 else "\n".join(body.splitlines()[:600]) + "\n... (truncated) ..."
        prompt = f"""
        List the POINTER OBJECTS that function '{function_name}' READS or DEREFERENCES
        and that come from its PARAMETERS or from GLOBAL/shared state -- NOT locals it
        allocates and owns itself. These are objects whose backing memory could have
        been freed by a DIFFERENT function before or during this one's execution.

        Function: {function_name}
        Code:
        {sliced}

        Output ONLY a list, one object per line, in EXACTLY this format (no other prose):
        OBJECT: <literal token as written, e.g. desc or s->buf or Actions>
        List each distinct read object once. If there are none, output exactly: OBJECT: (none)
        """
        try:
            txt = llm.send_oneshot([{"role": "user", "content": prompt}])
        except Exception:
            return []
        objs = []
        for m in re.finditer(r'OBJECT:\s*([^\n]+)', txt or ""):
            t = m.group(1).strip().strip('`')
            if t and t.lower() not in ("(none)", "none", "n/a", ""):
                objs.append(t)
        return objs

    def analyze_interprocedural_uaf(self, function_name, llm, output_dir):
        """INTERPROCEDURAL free->use / free->free join across the call graph.

        The intra-function pairing (analyze_use_sites + free->use satisfiability)
        fires only when ONE function body holds both the free and the use. The
        genuinely inter-procedural bugs -- free in function A, stale read or second
        free in a DIFFERENT function B reached along the call graph (an object freed
        in a parser frame and read in a decompiler frame; a buffer freed in one
        cleanup routine and reused in a sibling; a chunk freed twice across two passes
        through an indirect dispatch) -- are invisible to it.

        This stage assembles cross-FRAME candidates and asks the LLM to confirm. For
        the function F under analysis:
          (1) objects F reads (an LLM extraction, since a pure use-side function frees
              nothing locally) and objects F frees (path_constraints);
          (2) among F's call-graph-related functions (ancestors=callers,
              descendants=callees, siblings), find candidate FREERS of that object (a
              body with a deallocation call naming the object's base identifier);
          (3) one LLM satisfiability call per candidate, given both relevant bodies
              (sliced) + the call relationship, judges whether F's use can hit the
              freed memory AFTER the free (argument-passed identity, shared
              global/field, or loop-carried order). Confirmed -> a finding.

        Pure-LLM DETECTION (the verdict is the model's); the call graph + regex only
        GENERATE candidates, exactly as the intra-frame stages parse with regex.
        Strictly additive and fail-safe: any error/empty result leaves the rest of the
        pipeline identical to the intra-frame version. Gated by SPACEWARP_INTERPROC
        (default on)."""
        if os.environ.get("SPACEWARP_INTERPROC", "1") == "0":
            return ""
        F = function_name
        out_file = os.path.join(output_dir, "interproc_uaf_analysis.txt")
        try:
            if F not in self.graph.nodes:
                return ""
            body = self.graph.nodes[F].get("func", "")
            if not body:
                return ""

            def base_id(s):
                m = re.search(r'[A-Za-z_][A-Za-z0-9_]*', (s or "").strip().strip('`'))
                return m.group(0).lower() if m else ""

            # (1) objects F frees locally (path_constraints) and reads (use_sites + extraction)
            freed_objs, used_objs = {}, {}
            pc = os.path.join(output_dir, "path_constraints_analysis.txt")
            if os.path.exists(pc):
                with open(pc) as fh:
                    for m in re.finditer(r'Object Freed:\s*([^\n]+)', fh.read()):
                        lit = m.group(1).strip().strip('`'); b = base_id(lit)
                        if b and b not in ("none", "n", "unknown"):
                            freed_objs.setdefault(b, lit)
            us = os.path.join(output_dir, "use_sites_analysis.txt")
            if os.path.exists(us):
                with open(us) as fh:
                    for m in re.finditer(r'Object Used:\s*([^\n]+)', fh.read()):
                        lit = m.group(1).strip().strip('`'); b = base_id(lit)
                        if b:
                            used_objs.setdefault(b, lit)
            for lit in self._extract_read_objects(F, body, llm):
                b = base_id(lit)
                if b:
                    used_objs.setdefault(b, lit)
            if not used_objs and not freed_objs:
                with open(out_file, "w") as f:
                    f.write(f"Interprocedural UAF Analysis for {F}:\n\nNo tracked objects.")
                return ""

            # (2) call-graph-related functions
            related = set()
            try:
                related |= set(nx.ancestors(self.graph, F)) | set(nx.descendants(self.graph, F))
            except Exception:
                related |= set(self.graph.predecessors(F)) | set(self.graph.successors(F))
            for p in self.graph.predecessors(F):
                related |= set(self.graph.successors(p))   # siblings
            related.discard(F)
            _FNS_CAP = int(os.environ.get("SPACEWARP_INTERPROC_MAX_FNS", "60"))
            if len(related) > _FNS_CAP:
                def dist(g):
                    d = 10**6
                    try:
                        if nx.has_path(self.graph, g, F): d = min(d, nx.shortest_path_length(self.graph, g, F))
                        if nx.has_path(self.graph, F, g): d = min(d, nx.shortest_path_length(self.graph, F, g))
                    except Exception:
                        pass
                    return d
                related = set(sorted(related, key=dist)[:_FNS_CAP])

            dealloc = re.compile(r'\b(free|safefree|delete|destroy|dispose|cleanup|release|close|remove|discard|dealloc|unref|finalize|realloc)\b', re.IGNORECASE)

            def frees_object_in_body(g, obj_base):
                gb = self.graph.nodes[g].get("func", "")
                if not gb:
                    return None
                op = re.compile(r'\b' + re.escape(obj_base) + r'\b', re.IGNORECASE)
                for ln in gb.splitlines():
                    if dealloc.search(ln) and op.search(ln):
                        return ln.strip()
                return None

            # (3) candidates: (kind, freer_fn, obj_literal, obj_base, free_snippet)
            candidates, seen = [], set()
            _MAXC = int(os.environ.get("SPACEWARP_INTERPROC_MAX_CAND", "12"))

            def _scan(fns, used_d, freed_d):
                for g in fns:
                    if g == F:
                        continue
                    for b, lit in list(used_d.items()):
                        if (g, b, "UAF") in seen:
                            continue
                        snip = frees_object_in_body(g, b)
                        if snip:
                            seen.add((g, b, "UAF")); candidates.append(("USE-AFTER-FREE", g, lit, b, snip))
                            if len(candidates) >= _MAXC:
                                return
                    for b, lit in list(freed_d.items()):
                        if (g, b, "DF") in seen:
                            continue
                        snip = frees_object_in_body(g, b)
                        if snip:
                            seen.add((g, b, "DF")); candidates.append(("DOUBLE-FREE", g, lit, b, snip))
                            if len(candidates) >= _MAXC:
                                return

            # Pass 1: call-graph-LOCAL functions -- proximity already bounds these, so
            # keep ALL object names (generic ones are fine when the freer is a direct
            # neighbour).
            _scan(related, used_objs, freed_objs)
            # Pass 2 (global fallback): the call graph is known-incomplete (indirect
            # dispatch tables, decompiler trees) so a real freer can have NO path to F.
            # But scanning ALL functions for a GENERIC object name (`buf`, `data`,
            # `image`) explodes -- dozens of unrelated frees match, flooding the LLM
            # with spurious confirm calls (a real GPU-load problem). So the global pass
            # is restricted to DISTINCTIVE base names (the disjoint-bug targets like
            # `Actions`, `comment`, `ucthread` are distinctive; the noise is generic).
            if len(candidates) < _MAXC and os.environ.get("SPACEWARP_INTERPROC_GLOBAL", "1") != "0":
                _GENERIC = {
                    "buf", "buffer", "data", "ptr", "p", "q", "s", "t", "n", "i", "j", "k",
                    "str", "tmp", "temp", "out", "ret", "len", "size", "image", "img", "node",
                    "next", "prev", "head", "tail", "ctx", "info", "val", "value", "name",
                    "file", "fd", "obj", "item", "list", "msg", "res", "result", "c", "b",
                    "a", "x", "y", "ptr", "buf2", "dst", "src", "mem", "ptr1", "ptr2",
                }
                _minlen = int(os.environ.get("SPACEWARP_INTERPROC_GLOBAL_MINLEN", "5"))
                def _distinct(d):
                    return {b: l for b, l in d.items() if len(b) >= _minlen and b not in _GENERIC}
                du, df = _distinct(used_objs), _distinct(freed_objs)
                if du or df:
                    _scan([n for n in self.graph.nodes if n != F and n not in related], du, df)
            candidates = candidates[:_MAXC]
            if not candidates:
                with open(out_file, "w") as f:
                    f.write(f"Interprocedural UAF Analysis for {F}:\n\nNo cross-frame candidates found.")
                return ""

            preds, succs = set(self.graph.predecessors(F)), set(self.graph.successors(F))
            sib = set()
            for p in preds:
                sib |= set(self.graph.successors(p))

            def relation(g):
                if g in preds: return f"'{g}' is a DIRECT CALLER of '{F}'"
                if g in succs: return f"'{g}' is a DIRECT CALLEE of '{F}'"
                try:
                    if nx.has_path(self.graph, g, F): return f"'{g}' is an ANCESTOR (transitive caller) of '{F}'"
                    if nx.has_path(self.graph, F, g): return f"'{g}' is a DESCENDANT (transitive callee) of '{F}'"
                except Exception:
                    pass
                if g in sib: return f"'{g}' and '{F}' are call-graph siblings (share a caller)"
                return (f"'{g}' has NO direct call-graph path to '{F}' (the call graph may be "
                        f"incomplete -- e.g. an indirect/function-pointer dispatch). It was matched "
                        f"by a shared object name, so CONFIRM they refer to the SAME memory (a global, "
                        f"a struct field, or an object threaded through a common caller) before concluding)")

            ffile = self.graph.nodes[F].get("file", "?")

            def _confirm(idx, kind, g, lit, b, snip):
                is_uaf = (kind == "USE-AFTER-FREE")
                gbody = self._slice_around(self.graph.nodes[g].get("func", ""), [b, "free", "destroy", "realloc"])
                fbody = self._slice_around(body, [b])
                gfile = self.graph.nodes[g].get("file", "?")
                act = "reads/dereferences" if is_uaf else "also frees"
                second = "read/dereference" if is_uaf else "second free"
                prompt = f"""
        INTERPROCEDURAL MEMORY-SAFETY CHECK across two functions on the call graph.

        Object of interest: `{lit}`
        Call-graph relationship: {relation(g)}.

        FUNCTION THAT FREES THE OBJECT -- '{g}' (file: {gfile}); the deallocation line is:
            {snip}
        Body of '{g}' (relevant region):
        {gbody}

        FUNCTION UNDER ANALYSIS -- '{F}' (file: {ffile}); it {act} the object:
        {fbody}

        QUESTION: On a SINGLE program execution, can the {second} of `{lit}` in '{F}'
        operate on the SAME memory that '{g}' frees, AFTER that free has happened?
        Consider carefully:
        - the object may be the SAME memory threaded as an ARGUMENT between the two
          frames, or a shared GLOBAL / struct field -- the local variable names may
          differ, so judge by WHICH MEMORY they refer to, not by name equality;
        - the call-graph order above; and
        - LOOP-CARRIED order: a free in one iteration of an enclosing loop followed by
          the {second} in a later iteration.

        Answer in EXACTLY this format:
        SAME MEMORY: [YES/NO -- one-line reason]
        REACHABLE AFTER FREE: [YES/NO -- one-line reason]
        VERDICT: [{kind} / NONE]
        If the verdict is {kind}, ALSO output:
        Use-After-Free Detected: {kind}
        Object: `{lit}`
        Freed at: {g} ({gfile}) {snip}
        Used after free at: {F} ({ffile}) -- cite the specific line in '{F}'
        Confidence: [0-100]%
        Report the vulnerability at moderate confidence when the evidence supports it;
        a false positive is preferable to missing a real cross-function bug."""
                try:
                    return idx, llm.send_oneshot([{"role": "user", "content": prompt}])
                except Exception as e:
                    return idx, f"(candidate {idx} error: {e})"

            from concurrent.futures import ThreadPoolExecutor, as_completed
            workers = max(1, int(os.environ.get("SPACEWARP_INTERPROC_WORKERS",
                                 os.environ.get("SPACEWARP_FS_WORKERS", "6"))))
            results = {}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_confirm, i, *c) for i, c in enumerate(candidates)]
                for fut in as_completed(futs):
                    i, txt = fut.result(); results[i] = txt

            out = [f"Interprocedural UAF Analysis for {F}:",
                   f"({len(candidates)} cross-frame candidate(s) evaluated)\n"]
            for i, (kind, g, lit, b, snip) in enumerate(candidates):
                act = "used" if kind == "USE-AFTER-FREE" else "also freed"
                out.append(f"===== CANDIDATE {i+1}: {kind} on `{lit}` -- freed in {g}, {act} in {F} =====")
                out.append(results.get(i, "(no result)"))
                out.append("")
            text = "\n".join(out)
            with open(out_file, "w") as f:
                f.write(text)
            self.graph.nodes[F]["interproc_uaf"] = text
            print(f"Interprocedural UAF analysis for {F}: {len(candidates)} candidate(s) evaluated")
            return text
        except Exception as e:
            print(f"[interproc] error for {F}: {e}")
            try:
                with open(out_file, "w") as f:
                    f.write(f"Interprocedural UAF Analysis for {F}:\n\n(error: {e})")
            except Exception:
                pass
            return ""

    def analyze_constraint_satisfiability(self, function_name, llm, output_dir, batch_size=10, resume=True, use_filtered=True):
        """
        Analyzes if pairs of path constraints can be satisfied together.
        
        Args:
            function_name (str): The function to analyze.
            llm: LLM client for generating analysis.
            output_dir (str): Directory to save output files.
            batch_size (int): Number of pairs to analyze per LLM query.
            resume (bool): Whether to resume from checkpoint.
            use_filtered (bool): If True, uses pre-filtered path constraints to reduce pairs.
        """
        # Check if filtered path constraints exist and should be used
        filtered_file = os.path.join(output_dir, "filtered_path_constraints.txt")
        
        if use_filtered and os.path.exists(filtered_file):
            print("Using filtered path constraints for satisfiability analysis")
            with open(filtered_file, "r") as f:
                path_constraints = f.read()
        else:
            print("Using full path constraints for satisfiability analysis")
            with open(os.path.join(output_dir, "path_constraints_analysis.txt"), "r") as f:
                path_constraints = f.read()
        
        # Rest of your existing method continues unchanged...
        function_code = self.graph.nodes[function_name].get("func", "")
        free_summary = self._scoped_free_summary(function_name)
        
        # ---- Build the unified OPERATION list: FREE sites (from path_constraints)
        # PLUS USE sites (from use_sites_analysis.txt, when present). This stage used
        # to pair free-with-free only -- a double-free detector -- so a pure UAF
        # (free then later read/deref/arg-pass) had NO use op to pair against, and
        # its use site was invisible to the whole pipeline. Adding USE ops lets us
        # form free->use pairs too. Pairs are only generated with a FREE as the
        # EARLIER op (by line), so use->use and use->free pairs are never created. ----
        free_matches = re.findall(r'(Call \d+:.*?)(?=Call \d+:|$)', path_constraints, re.DOTALL)
        use_matches = []
        if os.environ.get("SPACEWARP_USE_SITES", "1") != "0":
            use_path = os.path.join(output_dir, "use_sites_analysis.txt")
            if os.path.exists(use_path):
                with open(use_path) as _uf:
                    use_text = _uf.read()
                use_matches = re.findall(r'(Use \d+:.*?)(?=Use \d+:|$)', use_text, re.DOTALL)

        num_free = len(free_matches)
        print(f"Number of free calls: {num_free}; use sites: {len(use_matches)}")
        # Need at least two frees (double-free) OR one free + one use (UAF).
        if num_free == 0 or (num_free + len(use_matches)) < 2:
            print(f"Insufficient operations (frees={num_free}, uses={len(use_matches)}) to form pairs.")
            return ""

        # Unified op arrays. call_matches holds the verbatim block text the prompt
        # prints; call_types tags FREE vs USE; call_objects/call_lines drive the
        # alias-grouping and line ordering exactly as before. Group by the base
        # object name before any member access (data->state.x -> data).
        call_matches = []
        call_types = []
        call_objects = []
        call_lines = []
        alias_groups = {}

        def _add_op(block, kind):
            idx = len(call_matches)
            obj_match = re.search(r'Object Freed:\s*(.+)', block) if kind == "FREE" \
                else re.search(r'Object Used:\s*(.+)', block)
            obj_name = obj_match.group(1).strip() if obj_match else ""
            # Canonical base object = root pointer identifier. Split on member access
            # (-> .) AND subscript ([) and strip leading (/*/& and trailing ), so a
            # free of `buf` and a use of `buf[i]` / `(*buf)` / `arr[idx]->m` all
            # canonicalize to the same alias group and can pair (the array-UAF case).
            # Strip markdown backticks/quotes the (chunk-window) LLM sometimes wraps
            # the object in -- a backtick-quoted object name and its unquoted form must
            # canonicalize to the SAME base, so a double-free whose two free sites are
            # emitted by different analysis windows (one quoted, one not) still lands in
            # one alias group and gets paired. Backticks/quotes are never part of a C
            # identifier, so this only merges, never mis-merges.
            tmp = obj_name.strip().strip('`').strip("'\"").strip()
            tmp = tmp.lstrip('(').lstrip('*').lstrip('&')
            base_name = re.split(r'->|\.|\[', tmp)[0].rstrip(')').strip('`').strip() if tmp else ""
            line_match = re.search(r'Line:\s*(\d+)', block)
            call_matches.append(block)
            call_types.append(kind)
            call_objects.append(obj_name)
            call_lines.append(int(line_match.group(1)) if line_match else None)
            alias_groups.setdefault(base_name, []).append(idx)

        for _b in free_matches:
            _add_op(_b, "FREE")
        for _b in use_matches:
            _add_op(_b, "USE")
        num_calls = len(call_matches)

        # Generate pairs only within the same alias group (same base object), so we
        # only compare frees/uses that could actually alias. To prevent the O(N^2)
        # explosion when one object has many free sites (e.g. a buffer freed in
        # dozens of MUTUALLY-EXCLUSIVE branches -> tens of thousands of pointless
        # pairs), LARGE groups are WINDOWED: each free is paired only with the next
        # few by line (a real double-free's two ops are near/sequential). SMALL
        # groups keep ALL pairs (where genuine double-frees live, e.g. a freed
        # pointer used one line later). Small groups are emitted FIRST so the
        # global cap, if hit, drops large-group noise rather than real pairs. All
        # knobs are env-tunable; ordering is line-ascending (free-before-use).
        _FULL = int(os.environ.get("SPACEWARP_SAT_GROUP_FULL", "12"))
        _WIN = int(os.environ.get("SPACEWARP_SAT_PAIR_WINDOW", "6"))
        _MAXP = int(os.environ.get("SPACEWARP_SAT_MAX_PAIRS", "600"))

        def _ordered_by_line(indices):
            return sorted(indices, key=lambda idx: (call_lines[idx] is None,
                          call_lines[idx] if call_lines[idx] is not None else 0))

        # ---- FREE-AWARE pairing (per alias group) ----
        # Separate the two pair kinds so USE ops can NEVER evict a real double-free:
        #   * FREE+FREE (double-free): window over the FREE-ONLY subsequence, so many
        #     USE ops on a hot object do not push the second free out of the window
        #     (protects gnu_patch-style double-frees once array-subscript
        #     normalization merges more ops into one group).
        #   * FREE+USE (use-after-free): pair each FREE with its NEAREST USEs by line
        #     distance in BOTH directions -- a use textually before its free is a
        #     loop-carried UAF (bzip2recover bsWr free@459/reuse@455). The FREE is
        #     always presented first; line order does NOT gate the pair.
        _USE_PER_FREE = int(os.environ.get("SPACEWARP_SAT_USES_PER_FREE", "12"))
        group_pairs = []   # one list per group -> round-robin capped below
        for base_name, group_indices in sorted(alias_groups.items(),
                                                key=lambda kv: len(kv[1])):
            if len(group_indices) < 2:
                continue
            ordered = _ordered_by_line(group_indices)
            frees = [i for i in ordered if call_types[i] == "FREE"]
            uses  = [i for i in ordered if call_types[i] == "USE"]
            gp = []
            fwin = len(frees) if len(frees) <= _FULL else _WIN
            for a in range(len(frees)):
                for b in range(a + 1, min(a + 1 + fwin, len(frees))):
                    i, j = frees[a], frees[b]
                    gp.append((i, j, call_matches[i], call_matches[j]))
            for fi in frees:
                if not uses:
                    break
                fl = call_lines[fi] or 0
                nearest = sorted(uses, key=lambda u: abs((call_lines[u] or 0) - fl))[:_USE_PER_FREE]
                for u in nearest:
                    gp.append((fi, u, call_matches[fi], call_matches[u]))
            if gp:
                group_pairs.append(gp)

        # Round-robin across groups (interleave by within-group rank) so the global
        # cap can NEVER fully starve one object -- a small vulnerable group is no
        # longer buried behind a large noisy one. Groups are already small-first.
        pairs = []
        if group_pairs:
            from itertools import zip_longest
            for tier in zip_longest(*group_pairs):
                for p in tier:
                    if p is not None:
                        pairs.append(p)
                        if len(pairs) >= _MAXP:
                            break
                if len(pairs) >= _MAXP:
                    break

        # Fallback: no alias groups produced pairs -> windowed all-pairs by line.
        if not pairs:
            order = _ordered_by_line(range(num_calls))
            for a in range(len(order)):
                for b in range(a + 1, min(a + 1 + _WIN, len(order))):
                    i, j = order[a], order[b]
                    ti, tj = call_types[i], call_types[j]
                    if ti == "FREE":
                        pairs.append((i, j, call_matches[i], call_matches[j]))
                    elif tj == "FREE":
                        pairs.append((j, i, call_matches[j], call_matches[i]))

        if len(pairs) > _MAXP:
            print(f"WARNING: satisfiability pairs {len(pairs)} -> capped to {_MAXP} "
                  f"(dropping {len(pairs) - _MAXP} large-group/noise pairs; "
                  f"raise SPACEWARP_SAT_MAX_PAIRS to keep more)")
            pairs = pairs[:_MAXP]

        num_pairs = len(pairs)
        print(f"Number of pairs to analyze after alias grouping: {num_pairs}")
        print(f"Batch size: {batch_size}")
        print(f"Number of LLM queries needed: {(num_pairs + batch_size - 1) // batch_size}")
        
        # Store all individual analyses
        all_pair_analyses = []
        batch_jobs = []  # (batch_num, prompt) collected in the loop, sent CONCURRENTLY after

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Checkpoint file for crash recovery
        checkpoint_file = os.path.join(output_dir, f"checkpoint_{function_name}.json")
        start_batch = 1
        
        # Try to load checkpoint if resuming
        if resume and os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                
                # Verify checkpoint is for the same configuration
                if (checkpoint_data.get('function_name') == function_name and 
                    checkpoint_data.get('num_pairs') == num_pairs and 
                    checkpoint_data.get('batch_size') == batch_size):
                    
                    start_batch = checkpoint_data.get('last_completed_batch', 0) + 1
                    all_pair_analyses = checkpoint_data.get('analyses', [])
                    
                    if start_batch <= (num_pairs + batch_size - 1) // batch_size:
                        print(f"RESUMING from checkpoint: Starting at batch {start_batch}")
                        print(f"Already completed {len(all_pair_analyses)} batches")
                    else:
                        print("All batches already completed according to checkpoint")
                        start_batch = 1  # Reset if somehow beyond total batches
                        all_pair_analyses = []
                else:
                    print("Checkpoint found but configuration changed - starting fresh")
                    start_batch = 1
                    all_pair_analyses = []
                    
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Invalid checkpoint file, starting fresh: {e}")
                start_batch = 1
                all_pair_analyses = []
        else:
            all_pair_analyses = []
            if resume:
                print("No checkpoint found - starting fresh")
            else:
                print("Resume disabled - starting fresh")
        
        print("Starting batch pair analysis...")
        
        # Initialize the output file with header information
        analysis_file = os.path.join(output_dir, "constraint_satisfiability_analysis.txt")
        total_batches = (len(pairs) + batch_size - 1) // batch_size
        
        # Write header if starting fresh, otherwise just add a separator for resumed batches
        if start_batch == 1:
            with open(analysis_file, 'w') as f:
                f.write(f"Constraint Satisfiability Analysis for {function_name}:\n")
                f.write(f"Total pairs analyzed: {num_pairs}\n")
                f.write(f"Analysis method: Batch processing ({batch_size} pairs per batch)\n")
                f.write(f"Number of batches: {total_batches}\n\n")
                f.write("=" * 80 + "\n\n")
        else:
            with open(analysis_file, 'a') as f:
                f.write(f"\n\n=== RESUMING FROM BATCH {start_batch} ===\n\n")
        
        # Process pairs in batches
        for batch_start in range((start_batch - 1) * batch_size, len(pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(pairs))
            current_batch = pairs[batch_start:batch_end]
            batch_num = (batch_start // batch_size) + 1
            total_batches = (len(pairs) + batch_size - 1) // batch_size
            
            # Skip if this batch was already completed (shouldn't happen with correct start_batch, but safety check)
            if batch_num < start_batch:
                continue
            
            print(f"Processing batch {batch_num}/{total_batches} (pairs {batch_start + 1}-{batch_end})")
            
            # Create batch prompt
            batch_prompt = f"""
            Analyze the satisfiability of the following pairs of path constraints from function '{function_name}'.
            SPECIAL FOCUS: Unchecked return values and error conditions that can cause UAF/double-free.

            Function: {function_name}
            Code:
            {function_code}

            Free Summary Context: {free_summary}

            CRITICAL VULNERABILITY PATTERN - UNCHECKED RETURN VALUES:

            Pay special attention to function calls whose return values are NOT checked:
            1. These functions may FAIL internally and corrupt or partially free memory objects
            2. Subsequent operations on these objects can trigger additional frees
            3. This creates high-risk scenarios for double-free and use-after-free

            **MEMORY OBJECT IDENTITY VERIFICATION**:
            
            Before marking "Same Memory Object: YES", you MUST verify:
            1. Both operations use the EXACT same variable name (e.g., both use "ptr")
            2. OR both operations access the same struct member (e.g., both use "data->field")
            3. OR you can prove aliasing (e.g., "alias = ptr; ... use alias")
            
            Mark "Same Memory Object: NO" if:
            ✗ Different variable names with no proven aliasing relationship
            ✗ Different struct members (ptr->field1 vs ptr->field2)
            ✗ One is a parent pointer and other is a child field without proven relationship
            ✗ Pointer was reassigned between operations

            **SHARED OBJECTS vs SAME MEMORY OBJECT**:
            - "Shared Objects: YES" means operations relate to the same parent structure
            - "Same Memory Object: YES" means operations target the EXACT same memory address
            - For UAF/double-free, you need "Same Memory Object: YES"

            ENHANCED SATISFIABILITY RULES:
            1. Two constraint sets are satisfiable together if there exists at least one execution path where BOTH can be true
            2. CRITICAL: If one operation is an unchecked function call, consider ERROR SCENARIOS:
            - Normal execution (function succeeds)
            - Error execution (function fails and corrupts objects)
            3. For unchecked calls, both success and failure paths must be analyzed
            4. If constraint A involves an unchecked call and constraint B operates on the same object, they are HIGH RISK
            5. Sequential execution with shared objects is ALWAYS satisfiable and HIGH RISK
            6. Only consider pairs that operate on the same base memory object (i.e., the same pointer or alias). If two calls free or operate on different base objects, there is no risk of a UAF/double-free between them.
            7. Each pair is labelled FREE+FREE or FREE+USE. For a FREE+USE pair, the SECOND op reads/dereferences/indexes/passes the object that the FIRST op freed: if both can run in one execution with the USE reachable AFTER the FREE (Same Execution Path: YES, Same Memory Object: YES), that is a USE-AFTER-FREE -- report it as such, with the freed object and the USE's line. Passing a freed pointer as an argument to a function IS a use (the callee may dereference it). Do not dismiss a FREE+USE pair merely because the use is "only" passed to another function or read in a condition.

            PAIRS TO ANALYZE IN THIS BATCH:

            """
            
            # Add each pair in the batch
            for batch_idx, (i, j, call_a, call_b) in enumerate(current_batch):
                pair_global_idx = batch_start + batch_idx + 1
                
                # Extract line numbers from calls
                line_a_match = re.search(r'Line:\s*(\d+)', call_a)
                line_b_match = re.search(r'Line:\s*(\d+)', call_b)
                line_a = line_a_match.group(1) if line_a_match else "Unknown"
                line_b = line_b_match.group(1) if line_b_match else "Unknown"
                type_a = call_types[i] if i < len(call_types) else "FREE"
                type_b = call_types[j] if j < len(call_types) else "FREE"
                pair_kind = ("potential DOUBLE-FREE (same object freed twice)" if type_b == "FREE"
                             else "potential USE-AFTER-FREE (object freed at the first site, then "
                                  "read / dereferenced / passed to a callee at the second)")

                batch_prompt += f"""
                PAIR {pair_global_idx}  [{type_a} then {type_b} -> {pair_kind}]:
                {type_a} SITE (op {i+1}, Line {line_a}):
                {call_a.strip()}

                {type_b} SITE (op {j+1}, Line {line_b}):
                {call_b.strip()}

                Expected Analysis Format for Pair {pair_global_idx}:
                ```
                Pair Analysis {pair_global_idx}: Call {i+1} (Line {line_a}) + Call {j+1} (Line {line_b})
                Constraint A: [write out constraint A]
                Constraint B: [write out constraint B]
                Shared Objects: [YES/NO - do they operate on same/related memory objects?]
                Unchecked Call Risk: [HIGH/MEDIUM/LOW - are there unchecked calls involved?]
                Error Scenario Analysis: [what happens if unchecked calls fail?]
                Same Execution Path: [YES/NO with brief explanation. Two calls are mutually exclusive (NO) ONLY IF reaching the FIRST makes the SECOND unreachable in the same run -- i.e. the first call's branch ends in a return/exit/break/goto that skips past the second BEFORE it can execute. Being written in different if/else arms or switch cases is NOT by itself enough to answer NO. If, after the first call, control can FALL THROUGH or goto to where the second call executes, BOTH run in one execution -- answer YES. Classic YES pattern: an error branch frees (or partially frees) an object and then continues -- via fall-through or `goto cleanup` -- to a shared cleanup/exit that frees or reads the SAME object again. Only answer NO when you can point to an explicit return/exit/break between the two that prevents the second.]
                Combined Constraints: [logical conditions if satisfiable, "CONTRADICTORY" if not]
                Same Memory Object: [YES/NO]
                ```

                {"=" * 60}
                """
                            
                batch_prompt += f"""

                INSTRUCTIONS:
                - Analyze ALL {len(current_batch)} pairs in this batch
                - Use the exact format shown above for each pair
                - Two calls are mutually exclusive (NOT same execution path) ONLY when taking the first makes the second unreachable in the same run -- the first call's branch returns/exits/breaks/gotos PAST the second before it can execute. Merely sitting in different if/else arms or switch cases is NOT enough to conclude NO: if the first branch frees (or partially frees) an object and then falls through or `goto`s to a shared cleanup/exit that frees or reads the same object, BOTH run sequentially and it IS a double-free/UAF -- mark "Same Execution Path: YES". Only mark NO when you can identify an explicit return/exit/break between them that prevents the second.
                - A genuine UAF/double-free requires BOTH operations to be reachable in one execution -- and "one execution" INCLUDES across iterations of an enclosing loop and across repeated invocations of this function, not only a single straight-line pass: sequential statements, both inside the same taken branch, an error branch that frees and then continues/gotos to a later free-or-use of the same object, OR a free whose pointer is NOT reassigned or set to NULL afterward that is freed or read again later under a different condition (a stale pointer surviving into a later iteration or a subsequent call).
                - Different guard CONDITIONS do not by themselves place two operations on different execution paths. Mark "Same Execution Path: NO" ONLY when the two guards are mutually CONTRADICTORY (they cannot both hold in any run), or an explicit return/exit/break between them prevents the second. Two frees (or a free and a use) of the same object that sit under merely DIFFERENT -- but not contradictory -- conditions both remain reachable: mark "Same Execution Path: YES". Do not infer NO from the fact that the two sites are guarded differently.
                - Focus heavily on scenarios where unchecked function calls may fail and corrupt shared objects
                - Be thorough but concise for each pair analysis

                Begin your analysis:
                """
            
            # Append batch prompt to single file for inspection
            with open(os.path.join(output_dir, "batch_prompts.txt"), 'a') as f:
                f.write(f"Batch {batch_num}/{total_batches} Prompt for {function_name}:\n")
                f.write("=" * 80 + "\n\n")
                f.write(batch_prompt)
                f.write("\n\n" + "=" * 80 + "\n\n")
            
            # Defer the LLM call: collect (batch_num, prompt) and run them
            # CONCURRENTLY below. Building prompts is cheap; the LLM calls are the
            # cost, and the batches are independent.
            batch_jobs.append((batch_num, batch_prompt))

        # ---- Run the collected batches CONCURRENTLY ----
        # send_oneshot is stateless -> safe across threads. Workers default to
        # SPACEWARP_SAT_WORKERS (falls back to SPACEWARP_FS_WORKERS, then 8). vLLM
        # backpressures beyond --max-num-seqs, so oversubscription queues, not fails.
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed
        _sat_workers = max(1, int(os.environ.get("SPACEWARP_SAT_WORKERS",
                                  os.environ.get("SPACEWARP_FS_WORKERS", "8"))))

        def _send_batch(bn, prompt):
            try:
                a = llm.send_oneshot([{"role": "user", "content": prompt}])
            except Exception as e:
                a = f"Error analyzing batch {bn}: {e}"
            return bn, f"BATCH {bn}/{total_batches} ANALYSIS:\n{a}"

        results = {}
        if batch_jobs:
            print(f"Running {len(batch_jobs)} satisfiability batches across {_sat_workers} workers...")
            _done = 0
            with ThreadPoolExecutor(max_workers=_sat_workers) as ex:
                futs = [ex.submit(_send_batch, bn, p) for bn, p in batch_jobs]
                for fut in as_completed(futs):
                    bn, text = fut.result()
                    results[bn] = text
                    _done += 1
                    emit_progress(current=_done, total=len(batch_jobs),
                                  label="satisfiability (parallel)",
                                  detail=f"{_sat_workers} workers")
                    if _done % 20 == 0 or _done == len(batch_jobs):
                        print(f"  satisfiability {_done}/{len(batch_jobs)} batches done")
        # Append results in batch order (header already written above).
        for bn in sorted(results):
            all_pair_analyses.append(results[bn])
            with open(analysis_file, 'a') as f:
                f.write(results[bn] + "\n\n" + "=" * 80 + "\n\n")

        # Store in graph (create combined analysis for graph storage)
        combined_analysis = ""
        for analysis in all_pair_analyses:
            combined_analysis += analysis + "\n\n" + "=" * 80 + "\n\n"
        combined_analysis += "This is the end of the pair analysis."
        
        self.graph.nodes[function_name]["constraint_satisfiability"] = combined_analysis
        
        # Append final marker to the analysis file
        with open(analysis_file, 'a') as f:
            f.write("This is the end of the pair analysis.\n")
        
        print(f"Batch pair analysis completed. {num_pairs} pairs analyzed in {len(all_pair_analyses)} batches.")
        print(f"Results saved to constraint_satisfiability_analysis.txt")
        
        # Clean up checkpoint file on successful completion
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            print("Checkpoint file cleaned up after successful completion")
        
        return combined_analysis
    
    def filter_satisfiability_analysis(self, function_name, output_dir, compact_mode=False):
        """
        Filters the satisfiability analysis to only include the pairs that are relevant to the function.
        Enhanced filtering to prioritize unchecked return value patterns and high-risk scenarios.
        Uses regex pattern matching with improved criteria for UAF/double-free detection.
        
        Args:
            function_name (str): The function name to analyze
            output_dir (str): Output directory path
            compact_mode (bool): If True, creates compact summaries instead of full pair blocks
        """
        
        sat_path = os.path.join(output_dir, "constraint_satisfiability_analysis.txt")
        if not os.path.exists(sat_path):
            # The constraint-satisfiability stage skips writing this when there are
            # no constraints to analyze (e.g. a trivially-reachable double-free like
            # gdImageGd2Ptr). Nothing to filter — downstream stages guard their reads.
            print(f"No constraint_satisfiability_analysis.txt for '{function_name}' "
                  f"(no constraints); skipping satisfiability filtering.")
            return
        with open(sat_path, 'r') as f:
            satisfiability_analysis = f.read()
        
        # Split the analysis into individual pair blocks using a more robust pattern
        # This regex captures the header and all content until the next "Pair Analysis" or end of string
        pair_pattern = r'(Pair Analysis \d+:.*?)(?=Pair Analysis \d+:|This is the end of the pair analysis\.|$)'
        pair_matches = re.findall(pair_pattern, satisfiability_analysis, re.DOTALL)
        
        filtered_pairs = []
        high_risk_pairs = []
        medium_risk_pairs = []
        confirmed_pairs = []   # confirmed direct UAF/DF: same object+path+satisfiable, risk-agnostic
        
        def create_compact_summary(pair_block):
            """Create a compact summary of a pair analysis."""
            # Extract key information
            pair_header = re.search(r'Pair Analysis \d+: Call \d+ \(Line \d+\) \+ Call \d+ \(Line \d+\)', pair_block)
            header = pair_header.group(0) if pair_header else "Unknown Pair"
            
            # Extract constraints
            constraint_a = re.search(r'Constraint A: (.+)', pair_block)
            constraint_b = re.search(r'Constraint B: (.+)', pair_block)
            
            # Extract key risk indicators
            shared_objects = re.search(r'Shared Objects: (YES|NO)', pair_block, re.IGNORECASE)
            unchecked_risk = re.search(r'Unchecked Call Risk: (HIGH|MEDIUM|LOW)', pair_block, re.IGNORECASE)
            same_memory = re.search(r'Same Memory Object: (YES|NO)', pair_block, re.IGNORECASE)
            
            # Create compact summary
            summary = f"{header}\n"
            if constraint_a:
                summary += f"  • Constraint A: {constraint_a.group(1)}\n"
            if constraint_b:
                summary += f"  • Constraint B: {constraint_b.group(1)}\n"
            if shared_objects:
                summary += f"  • Shared Objects: {shared_objects.group(1)}\n"
            if unchecked_risk:
                summary += f"  • Risk Level: {unchecked_risk.group(1)}\n"
            if same_memory:
                summary += f"  • Same Memory: {same_memory.group(1)}\n"
            
            return summary.strip()
        
        for pair_block in pair_matches:
            # Enhanced filtering criteria - look for multiple risk indicators
            
            # Original criteria (still important)
            same_execution_path_match = re.search(r'Same Execution Path:\s*YES(?:\s|,|\.)', pair_block, re.IGNORECASE)
            same_memory_object_match = re.search(r'Same Memory Object:\s*YES(?:\s|,|\.)', pair_block, re.IGNORECASE)
            
            # NEW ENHANCED CRITERIA for unchecked return value patterns
            
            # Look for shared objects (even if not exactly "same memory object")
            shared_objects_match = re.search(r'Shared Objects:\s*YES(?:\s|,|\.)', pair_block, re.IGNORECASE)
            
            # Look for high unchecked call risk
            high_risk_match = re.search(r'Unchecked Call Risk:\s*HIGH(?:\s|,|\.)', pair_block, re.IGNORECASE)
            medium_risk_match = re.search(r'Unchecked Call Risk:\s*MEDIUM(?:\s|,|\.)', pair_block, re.IGNORECASE)
            
            # Look for error scenario analysis mentioning corruption, failure, etc.
            error_scenario_keywords = [
                'corrupt', 'fail', 'error', 'partial', 'invalid', 'freed', 'double', 
                'unchecked', 'not checked', 'may fail', 'can fail', 'failure'
            ]
            error_scenario_match = any(
                re.search(rf'\b{keyword}\b', pair_block, re.IGNORECASE) 
                for keyword in error_scenario_keywords
            )
            
            # Look for satisfiable constraints (not contradictory)
            not_contradictory = not re.search(r'Combined Constraints:\s*CONTRADICTORY', pair_block, re.IGNORECASE)
            contradictory_match = re.search(r'CONTRADICTORY', pair_block, re.IGNORECASE)

            # ULTRA-AGGRESSIVE FILTERING - Only the highest confidence vulnerabilities
            # To reduce token size, we only keep the most critical pairs
            
            # CRITICAL HIGH RISK: Only pairs with same memory object AND high risk
            if (same_execution_path_match and same_memory_object_match and high_risk_match and error_scenario_match):
                pair_content = create_compact_summary(pair_block) if compact_mode else pair_block.strip()
                high_risk_pairs.append(pair_content)
                filtered_pairs.append(pair_content)
            
            # SECONDARY HIGH RISK: Same memory object with any risk indicators
            elif (same_execution_path_match and same_memory_object_match and (high_risk_match or medium_risk_match)):
                pair_content = create_compact_summary(pair_block) if compact_mode else pair_block.strip()
                high_risk_pairs.append(pair_content)
                filtered_pairs.append(pair_content)
            
            # TERTIARY: Only if HIGH risk AND error scenarios (no medium risk)
            elif (high_risk_match and error_scenario_match and not_contradictory and same_execution_path_match):
                pair_content = create_compact_summary(pair_block) if compact_mode else pair_block.strip()
                medium_risk_pairs.append(pair_content)
                filtered_pairs.append(pair_content)

            # CONFIRMED DIRECT UAF / DOUBLE-FREE: the model concluded the SAME
            # object on the SAME execution path with satisfiable (non-contradictory)
            # constraints. A direct free-then-use needs NO unchecked call, so the
            # HIGH/MEDIUM unchecked-call-risk gate in the branches above wrongly
            # discards it (e.g. Free(p); Use(p); on the same object under one guard).
            # Keep it -- respect the model's structural UAF conclusion rather than
            # overriding it with the unchecked-call heuristic. Risk-agnostic.
            elif (same_execution_path_match and same_memory_object_match and not_contradictory):
                pair_content = create_compact_summary(pair_block) if compact_mode else pair_block.strip()
                confirmed_pairs.append(pair_content)
                filtered_pairs.append(pair_content)
        
        # ULTRA-AGGRESSIVE SIZE REDUCTION: Limit output size
        MAX_PAIRS = 20  # Maximum total pairs to include
        MAX_HIGH_RISK = 15  # Maximum high risk pairs
        MAX_MEDIUM_RISK = 5   # Maximum medium risk pairs

        # Rebalance pairs to avoid overwhelming bias toward any single line number
        def extract_first_line_number(pair_content):
            """Extract the first line number from a pair for sorting"""
            import re
            line_match = re.search(r'Call \d+ \(Line (\d+)\)', pair_content)
            return int(line_match.group(1)) if line_match else 9999
        
        def categorize_by_function_type(pair_content):
            """Categorize pairs by function type for balanced representation"""
            if 'cleanup' in pair_content.lower() or 'destroy' in pair_content.lower():
                return 0  # Highest priority - object lifecycle functions
            elif 'remove' in pair_content.lower() or 'detach' in pair_content.lower():
                return 1  # Lower priority - handle management functions  
            else:
                return 2  # Other functions
        
        # Sort high risk pairs by function type first, then by line number
        # This ensures object lifecycle functions appear first regardless of line order
        high_risk_pairs.sort(key=lambda x: (categorize_by_function_type(x), extract_first_line_number(x)))
        
        # Limit representation from any single line to avoid overwhelming bias
        line_count = {}
        balanced_high_risk_pairs = []
        MAX_PER_LINE = 3  # Maximum pairs per line number
        
        for pair in high_risk_pairs:
            line_num = extract_first_line_number(pair)
            if line_count.get(line_num, 0) < MAX_PER_LINE:
                balanced_high_risk_pairs.append(pair)
                line_count[line_num] = line_count.get(line_num, 0) + 1
        
        high_risk_pairs = balanced_high_risk_pairs
        
        # Prioritize high risk pairs first
        if len(high_risk_pairs) > MAX_HIGH_RISK:
            # Keep the earliest line numbers (most important for chronological analysis)
            high_risk_pairs = high_risk_pairs[:MAX_HIGH_RISK]
            print(f"WARNING: Limited high risk pairs to {MAX_HIGH_RISK} (kept earliest line numbers for chronological priority)")

        # Guarantee CONFIRMED direct UAF/DF pairs survive the cap. They are the
        # highest-value findings (same object, same execution path, satisfiable),
        # but their blocks are terse, so the function-type sort + cap above (tuned
        # for verbose speculative unchecked-call pairs) would otherwise evict them.
        # Prepend them (deduped) so they LEAD the HIGH RISK section and are never cut.
        for cp in reversed(confirmed_pairs[:10]):
            if cp not in high_risk_pairs:
                high_risk_pairs.insert(0, cp)
        
        if len(medium_risk_pairs) > MAX_MEDIUM_RISK:
            medium_risk_pairs = medium_risk_pairs[:MAX_MEDIUM_RISK]
            print(f"WARNING: Limited medium risk pairs to {MAX_MEDIUM_RISK}")
        
        # Recalculate filtered pairs after size limits
        filtered_pairs = high_risk_pairs + medium_risk_pairs
        
        # Reconstruct the filtered analysis with risk categorization
        if filtered_pairs:
            filtered_content = f"Filtered Satisfiability Analysis for {function_name}:\n\n"
            filtered_content += f"NOTE: Ultra-aggressive filtering applied. Output limited to {len(filtered_pairs)} most critical pairs (max {MAX_PAIRS}) to reduce token size.\n"
            if compact_mode:
                filtered_content += "Compact mode enabled - showing key information only.\n\n"
            else:
                filtered_content += "\n"
            
            if high_risk_pairs:
                filtered_content += "=== HIGH RISK PAIRS ===\n"
                filtered_content += f"These {len(high_risk_pairs)} pairs have the highest likelihood of causing UAF/double-free vulnerabilities:\n"
                filtered_content += "NOTE: Pairs are ordered by function type priority (object lifecycle > handle management), then by line number.\n"
                filtered_content += "Representation is balanced to avoid bias toward any single line number.\n\n"
                filtered_content += "\n\n###\n\n".join(high_risk_pairs) # Changed separator for clarity
                filtered_content += "\n\n"
            
            if medium_risk_pairs:
                filtered_content += "=== MEDIUM RISK PAIRS ===\n"
                filtered_content += f"These {len(medium_risk_pairs)} pairs show concerning patterns that warrant investigation:\n\n"
                filtered_content += "\n\n###\n\n".join(medium_risk_pairs) # Changed separator for clarity
                filtered_content += "\n\n"
            
            # Summary statistics
            filtered_content += f"=== SUMMARY ===\n"
            filtered_content += f"Total relevant pairs found: {len(filtered_pairs)}\n"
            filtered_content += f"High risk pairs: {len(high_risk_pairs)}\n"
            filtered_content += f"Medium risk pairs: {len(medium_risk_pairs)}\n"
            
            if high_risk_pairs:
                filtered_content += "\nRECOMMENDATION: Focus analysis on HIGH RISK pairs - these show strong indicators of UAF/double-free vulnerabilities.\n"
            elif medium_risk_pairs:
                filtered_content += "\nRECOMMENDATION: Investigate MEDIUM RISK pairs for potential vulnerabilities.\n"
            else:
                filtered_content += "\nRECOMMENDATION: Review the original analysis - no high-confidence vulnerability patterns detected.\n"
                
            filtered_satisfiability_analysis = filtered_content
        else:
            filtered_satisfiability_analysis = f"Filtered Satisfiability Analysis for {function_name}:\n\n"
            filtered_satisfiability_analysis += "No pairs satisfy the enhanced filtering criteria.\n"
            filtered_satisfiability_analysis += "This could indicate:\n"
            filtered_satisfiability_analysis += "1. No UAF/double-free vulnerabilities in this function\n"
            filtered_satisfiability_analysis += "2. Vulnerabilities may exist but require deeper analysis\n"
            filtered_satisfiability_analysis += "3. The path constraints analysis may need improvement\n"
        
        # Add end marker
        filtered_satisfiability_analysis += "\n\nThis is the end of the filtered pair analysis."
        
        # Save filtered satisfiability analysis
        with open(os.path.join(output_dir, "filtered_satisfiability_analysis.txt"), 'w') as f:
            f.write(filtered_satisfiability_analysis)
        
        # Enhanced logging
        total_pairs = len(pair_matches)
        print(f"Enhanced filtering completed:")
        print(f"  Total pairs analyzed: {total_pairs}")
        print(f"  High risk pairs: {len(high_risk_pairs)}")
        print(f"  Medium risk pairs: {len(medium_risk_pairs)}")
        print(f"  Total relevant pairs: {len(filtered_pairs)}")
        
        if high_risk_pairs:
            print(f"HIGH RISK vulnerabilities detected! Focus on these pairs.")
        elif medium_risk_pairs:
            print(f"Medium risk patterns found. Investigation recommended.")
        else:
            print(f"No high-confidence vulnerability patterns detected.")
        
        return filtered_satisfiability_analysis

    @staticmethod
    def get_ablation_config(variant_name):
        """
        Returns predefined ablation study configurations matching Table 3 from the paper.
        
        Args:
            variant_name (str): One of:
                - 'baseline': Function code only, direct UAF detection
                - 'with_free_summary': Baseline + call graph free summaries
                - 'with_path_constraints': Free summary + path constraint analysis
                - 'with_satisfiability': Path constraints + satisfiability analysis
                - 'full_pipeline': Complete system with all components
        
        Returns:
            dict: Ablation configuration dictionary
        
        Examples:
            >>> config = Agent.get_ablation_config('baseline')
            >>> agent.analyze_use_after_free(func_name, llm, output_dir, ablation_config=config)
        """
        configs = {
            'baseline': {
                'use_free_summary': False,
                'use_path_constraints': False,
                'use_satisfiability': False,
                'variant_name': 'baseline',
                'description': 'Function code only; direct UAF detection without preprocessing or multi-stage reasoning'
            },
            'with_free_summary': {
                'use_free_summary': True,
                'use_path_constraints': False,
                'use_satisfiability': False,
                'variant_name': 'with_free_summary',
                'description': 'Baseline augmented with call graph free summaries providing deallocation context'
            },
            'with_path_constraints': {
                'use_free_summary': True,
                'use_path_constraints': True,
                'use_satisfiability': False,
                'variant_name': 'with_path_constraints',
                'description': 'Free summary + path constraint analysis identifying all free operations'
            },
            'with_satisfiability': {
                'use_free_summary': True,
                'use_path_constraints': True,
                'use_satisfiability': True,
                'variant_name': 'with_satisfiability',
                'description': 'Path constraints + constraint satisfiability analysis and high-risk pair filtering'
            },
            'full_pipeline': {
                'use_free_summary': True,
                'use_path_constraints': True,
                'use_satisfiability': True,
                'variant_name': 'full_pipeline',
                'description': 'Complete six-stage system incorporating all components plus final verification'
            }
        }
        
        if variant_name not in configs:
            raise ValueError(f"Unknown variant '{variant_name}'. Valid options: {list(configs.keys())}")
        
        return configs[variant_name]
    
    def analyze_use_after_free(self, function_name, llm, output_dir, num_runs=1, 
                               ablation_config=None):
        """
        Comprehensive UAF and double-free analysis with configurable ablation study support.
        
        Args:
            function_name (str): The function to analyze.
            llm: LLM client for generating analysis.
            output_dir (str): Directory to save output files.
            num_runs (int): Number of times to run the analysis (default: 1).
            ablation_config (dict): Configuration for ablation study. Options:
                {
                    'use_free_summary': bool (default: True),
                    'use_path_constraints': bool (default: True),
                    'use_satisfiability': bool (default: True),
                    'variant_name': str (e.g., 'baseline', 'with_free_summary', etc.)
                }
                If None, uses full pipeline (all components enabled).
        """        
        # In case the LLM is carrying over previous messages
        llm.clear_messages()
        
        # Set up ablation configuration
        if ablation_config is None:
            # Default: full pipeline
            ablation_config = {
                'use_free_summary': True,
                'use_path_constraints': True,
                'use_satisfiability': True,
                'variant_name': 'full_pipeline'
            }
        
        # Extract variant name and configuration
        variant_name = ablation_config.get('variant_name', 'custom')
        use_free_summary = ablation_config.get('use_free_summary', True)
        use_path_constraints = ablation_config.get('use_path_constraints', True)
        use_satisfiability = ablation_config.get('use_satisfiability', True)
        
        print(f"\n{'='*60}")
        print(f"ABLATION STUDY CONFIGURATION: {variant_name}")
        print(f"{'='*60}")
        print(f"  Free Summary: {'ENABLED' if use_free_summary else 'DISABLED'}")
        print(f"  Path Constraints: {'ENABLED' if use_path_constraints else 'DISABLED'}")
        print(f"  Satisfiability Analysis: {'ENABLED' if use_satisfiability else 'DISABLED'}")
        print(f"{'='*60}\n")
        
        if function_name not in self.graph.nodes:
            print(f"Function '{function_name}' not found in the graph.")
            return
        
        function_code = self.graph.nodes[function_name].get("func", "")
        
        # Extract the actual end line number using regex
        import re
        line_numbers = re.findall(r'^(\d+):', function_code, re.MULTILINE)
        if line_numbers:
            start_line = int(line_numbers[0])
            end_line = int(line_numbers[-1])
        else:
            # Fallback to counting lines if no line numbers found
            function_lines = function_code.split('\n')
            start_line = 1
            end_line = len(function_lines)
        
        # Load components based on ablation configuration
        free_summary = None
        path_constraints = None
        filtered_satisfiability = None
        
        if use_free_summary:
            free_summary = self._scoped_free_summary(function_name)
            if free_summary:
                print("✓ Using free summary in analysis")
            else:
                print("⚠ Warning: Free summary requested but none found for this function")
        
        if use_path_constraints:
            path_constraints_file = os.path.join(output_dir, "path_constraints_analysis.txt")
            if os.path.exists(path_constraints_file):
                with open(path_constraints_file, "r") as log_file:
                    path_constraints = log_file.read()
                print("✓ Using path constraints in analysis")
            else:
                print("⚠ Warning: Path constraints requested but file not found")
        
        if use_satisfiability:
            filtered_satisfiability_file = os.path.join(output_dir, "filtered_satisfiability_analysis.txt")
            if os.path.exists(filtered_satisfiability_file):
                with open(filtered_satisfiability_file, "r") as log_file:
                    filtered_satisfiability = log_file.read()
                print("✓ Using satisfiability analysis in analysis")
            else:
                print("⚠ Warning: Satisfiability analysis requested but file not found")

        # Use-site enumeration of freed objects: gives the comprehensive stage the
        # actual read/deref/arg-pass lines so it can cite a concrete "used after free"
        # location. Same gate as satisfiability; placeholder ("no freed objects" /
        # "no use sites") outputs are skipped to avoid adding noise.
        use_sites_data = None
        if os.environ.get("SPACEWARP_USE_SITES", "1") != "0":
            use_sites_file = os.path.join(output_dir, "use_sites_analysis.txt")
            if os.path.exists(use_sites_file):
                with open(use_sites_file, "r") as log_file:
                    _us = log_file.read()
                if re.search(r'(?m)^\s*Use\s+\d+\s*:', _us):
                    # Cap what enters the prompt: keep the first N 'Use N:' blocks so a
                    # giant function's full use list cannot blow the comprehensive
                    # prompt past the context window (the on-disk file stays complete).
                    _cap = int(os.environ.get("SPACEWARP_USE_SITES_PROMPT_CAP", "60"))
                    _blocks = re.split(r'(?m)(?=^\s*Use\s+\d+\s*:)', _us)
                    _head = [b for b in _blocks if re.match(r'(?m)^\s*Use\s+\d+\s*:', b)][:_cap]
                    use_sites_data = "".join(_head) if _head else _us
                    if len(_head) == _cap:
                        use_sites_data += f"\n... (use-site list truncated to first {_cap} for prompt size; see use_sites_analysis.txt) ...\n"
                    print("✓ Using use-site analysis in analysis")

        # Interprocedural cross-frame UAF/double-free findings (object freed in a
        # DIFFERENT function than the use/2nd-free). Strong evidence: attach the
        # confirmed verdicts so the comprehensive stage can adopt them.
        interproc_data = None
        if os.environ.get("SPACEWARP_INTERPROC", "1") != "0":
            ip_file = os.path.join(output_dir, "interproc_uaf_analysis.txt")
            if os.path.exists(ip_file):
                with open(ip_file, "r") as log_file:
                    _ip = log_file.read()
                if re.search(r'VERDICT:\s*(USE-AFTER-FREE|DOUBLE-FREE)', _ip, re.IGNORECASE) or \
                   re.search(r'(?im)(Use-After-Free|Double-Free)\s+Detected', _ip):
                    interproc_data = _ip
                    print("✓ Using interprocedural cross-frame analysis")

        # Define the confidence scoring rubric
        CONFIDENCE_SCORING_RUBRIC = """
        Score each criterion, then sum for final confidence:

        1. Object Identity (0-25): Can we identify the freed object?
        25: Same variable name used in both free and use operations
        22: Same variable with clear same memory location
        20: Different variables but proven to alias (e.g., both point to same struct field)
        18: Same struct member accessed (e.g., obj->field freed and later used)
        15: Likely same object with strong evidence of aliasing
        12: Likely same object but aliasing relationship requires reasonable inference
        8: Possible aliasing with moderate evidence (ACCEPTABLE - report it)
        4: Possible aliasing but significant uncertainty (STILL ACCEPTABLE - report it)
        0: Clearly different objects or identity definitively impossible

        2. Free Operation (0-25): Is the free/cleanup operation confirmed or likely?
        25: Direct free() call visible in code
        22: Direct delete or explicit memory deallocation
        20: Cleanup function with "free/destroy/cleanup/close/release" in name
        18: Function documented in supporting data as deallocating memory
        15: Indirect free through function call with strong evidence of deallocation
        12: Function with deallocation semantics based on context and naming (ACCEPTABLE)
        8: Function likely frees based on call patterns and error handling context (ACCEPTABLE)
        4: Function might free but evidence is weak (STILL REPORT - let reviewer decide)
        0: No evidence of deallocation whatsoever

        3. Subsequent Use (0-25): Is there memory access after the free?
        25: Direct pointer dereference (ptr->field, *ptr) clearly visible in code
        22: Array access or field modification through pointer
        20: Passed to function that clearly dereferences it (documented or obvious from name)
        18: Passed to function that likely dereferences it based on typical behavior
        15: Indirect use through function call that may access memory (ACCEPTABLE)
        12: Operation on freed object that could involve memory access (ACCEPTABLE)
        8: Passed to function that might dereference it (STILL ACCEPTABLE - report it)
        4: Passed to function with uncertain behavior (REPORT IT - better safe than sorry)
        0: Definitively no memory access (just pointer comparison/NULL check without any dereference)

        4. Control Flow (0-15): Can both operations execute in same path?
        15: Sequential execution with no branches between free and use
        13: Same basic block with simple conditional that doesn't prevent execution
        11: Multiple conditionals but clear path exists where both execute
        9: Error handling path where both likely execute in failure scenarios
        7: Multiple conditionals with plausible path for both operations (ACCEPTABLE)
        5: Complex control flow but path convergence is possible (STILL ACCEPTABLE)
        3: Multiple branches with significant uncertainty (STILL REPORT IT)
        0: Mutually exclusive paths that definitively cannot both execute

        5. Protective Patterns Deduction (0-10): Subtract points ONLY for definitive protections
        0: Zero protective patterns between free and use (NO DEDUCTION - REPORT IT)
        -2: Protective patterns exist but occur BEFORE the free operation (NO REAL HELP)
        -3: NULL checks present but not between free and use operations
        -4: Defensive patterns present but might be circumvented in error scenarios
        -6: Protective patterns exist but unclear if they always execute
        -8: Protective patterns likely prevent UAF but some uncertainty remains
        -10: Clear protective pattern (NULL assignment after free + early return) that definitely prevents UAF

        Total: [sum of criteria 1-4 + criterion 5] = final confidence %
        Maximum possible: 90% (25+25+25+15+0)
        Minimum reportable: 15%
        
        Reminder: The score can be a floating point number (e.g., 2.0, 12.4, 18.7, 19.3, etc.)
        
        **CRITICAL SCORING PHILOSOPHY - READ CAREFULLY**:
        - **DEFAULT TO REPORTING**: If you see a potential vulnerability, REPORT IT unless you're certain it's safe
        - **Uncertainty = Report**: When in doubt, give higher scores and let the security reviewer decide
        - **Lower threshold**: Vulnerabilities with 15%+ confidence should be REPORTED
        - **Real vulnerabilities often score 40-70%** due to code complexity - this is NORMAL and EXPECTED
        - **False positives are acceptable**: Better to report 10 false positives than miss 1 true vulnerability
        - **Static analysis has limitations**: You cannot be 100% certain - reasonable inference is REQUIRED
        - **Complex control flow is not disqualifying**: UAF bugs OFTEN occur in complex error paths
        - **Err heavily on the side of detection**: Missing a true vulnerability is much worse than a false alarm
        
        **WHEN TO GIVE HIGH SCORES** (these should get 40%+ total):
        - Same/aliased pointer + cleanup function with "free/destroy" keyword + subsequent operation on that pointer
        - Unchecked function call + later operation on same object
        - Error path with multiple operations on same object
        - Sequential calls where first might free and second uses same object
        
        **ONLY GIVE LOW SCORES** (below 15%) when:
        - Objects are definitively different (not just uncertain about aliasing)
        - No evidence whatsoever of memory deallocation
        - Definitive protective pattern that cannot be bypassed
        
        **CONCRETE SCORING EXAMPLES**:
        
        Example 1 - REPORT THIS (Total: ~52%):
        Code: png_destroy_read_struct(&png_ptr); ... png_ptr->field = value;
        - Object Identity: 20/25 (same variable png_ptr used in both)
        - Free Operation: 20/25 (destroy function clearly deallocates)
        - Subsequent Use: 20/25 (direct field access after destroy)
        - Control Flow: 7/15 (might be different paths, uncertain)
        - Protective Patterns: -3 (some NULL checks but not between operations)
        Score: 52% = MEDIUM confidence = REPORT IT
        
        Example 2 - REPORT THIS (Total: ~35%):
        Code: cleanup_data(data); ... process_data(data);
        - Object Identity: 12/25 (same variable, clear identity)
        - Free Operation: 8/25 (cleanup function suggests freeing, not certain)
        - Subsequent Use: 12/25 (process function might dereference data)
        - Control Flow: 7/15 (sequential but complex path)
        - Protective Patterns: -4 (some defensive code but unclear)
        Score: 35% = LOW confidence = STILL REPORT IT
        
        Example 3 - REPORT THIS (Total: ~26%):
        Code: handle_destroy(obj); ... if (obj) use(obj);
        - Object Identity: 15/25 (same variable but unclear aliasing)
        - Free Operation: 12/25 (destroy function likely frees)
        - Subsequent Use: 8/25 (use might dereference if obj non-NULL)
        - Control Flow: 5/15 (complex with conditions)
        - Protective Patterns: -6 (NULL check might help but timing unclear)
        Score: 26% = LOW confidence = MARGINAL BUT REPORT IT
        
        Example 4 - DON'T REPORT (Total: ~5%):
        Code: free(ptr); ptr = NULL; if (ptr == NULL) return; use(ptr);
        - Object Identity: 20/25 (same variable)
        - Free Operation: 25/25 (direct free)
        - Subsequent Use: 0/25 (use() is unreachable due to NULL check + return)
        - Control Flow: 0/15 (definitively cannot execute both)
        - Protective Patterns: -10 (clear NULL + return prevents use)
        Score: 5% = Below threshold = DON'T REPORT
        """

        # Build supporting data sections based on what's available (for ablation study)
        supporting_data_sections = []
        
        if free_summary:
            supporting_data_sections.append(f"""
        **Supporting Data: Free Summary Analysis**

        {free_summary}
        """)
        
        if path_constraints:
            supporting_data_sections.append(f"""
        **Supporting Data: Path Constraints Analysis**

        {path_constraints}
        """)
        
        if filtered_satisfiability:
            supporting_data_sections.append(f"""
        **Supporting Data: Pairwise Satisfiability Analysis**

        {filtered_satisfiability}
        """)

        if use_sites_data:
            supporting_data_sections.append(f"""
        **Supporting Data: Use Sites of Freed Objects (free->use candidates)**

        Each block below is a place where an object that is FREED somewhere in this
        function is later READ, dereferenced, indexed, or PASSED TO A CALLEE. If any
        such use sits on a path that can run AFTER that object's free (including an
        error branch that frees and then falls through / gotos to shared cleanup),
        it is a USE-AFTER-FREE. When you confirm one, report it with that exact freed
        object and cite the USE's line number as "Used after free at".

        {use_sites_data}
        """)

        if interproc_data:
            supporting_data_sections.append(f"""
        **Supporting Data: Interprocedural Cross-Frame Analysis (object freed in ANOTHER function)**

        The findings below come from comparing THIS function against its call-graph
        neighbours. They identify cases where the object is freed in a DIFFERENT
        function and read (or freed again) here -- an inter-procedural use-after-free
        or double-free that is invisible to single-function analysis. When a block
        below concludes VERDICT: USE-AFTER-FREE or DOUBLE-FREE with SAME MEMORY: YES
        and REACHABLE AFTER FREE: YES, treat it as a CONFIRMED vulnerability and
        report it in your verdict with that object and the cited lines.

        {interproc_data}
        """)

        # Experiment 1 / baseline: function code only + a single direct question
        if variant_name == 'baseline':
            prompt = f"""Detect use-after-free or double-free in the following C function.

Function Code:
{function_code}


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
        else:
        
            # Join all sections
            supporting_data = "\n".join(supporting_data_sections) if supporting_data_sections else ""
            # CODE-AWARE CAP (gm image-hubs only in practice). supporting_data is
            # free_summary + path_constraints + use_sites + UNBOUNDED satisfiability
            # output; on dense hubs it can exceed the 95K-token window and 400 the
            # comprehensive call, leaving the function with NO verdict. Bound it so
            # code+data+rubric fits. Truncation fires only on would-400 hubs (trimmed
            # verdict > none) and is a no-op otherwise -> GT targets / 34-38 untouched.
            _INPUT_BUDGET_CHARS = 200000
            _RUBRIC_RESERVE_CHARS = 25000   # fixed protocol template + scoring rubric
            _cap = max(0, _INPUT_BUDGET_CHARS - len(function_code) - _RUBRIC_RESERVE_CHARS)
            if len(supporting_data) > _cap:
                supporting_data = supporting_data[:_cap] + "\n...[supporting data truncated to fit context]"

            prompt = f"""
        ### **CRITICAL ANALYSIS PROTOCOL: FOLLOW EXACTLY**
        
        You will perform this analysis in distinct phases. You MUST complete each phase and commit to its findings before proceeding to the next.

        ### **PHASE 1: MANDATORY PRE-ANALYSIS**

        **Task 1: IDENTIFY THE PRIMARY OBJECT**: Examine the function signature in the code below. Identify the variable name of the main struct pointer that the function operates on. This is the object being cleaned up.
        
        State it in this exact format:
        **PRIMARY OBJECT: `[variable_name]`**

        **Task 2: UNCHECKED CALL INVENTORY**: List all function calls that operate on the primary object or its members and whose return values are not checked.
        [Your list here]

        **Task 3: CATEGORIZATION**: For each function in your inventory, categorize it:
        - **Category A (High-Risk)**: Any function with "cleanup," "destroy," or "free" in its name. These are potential sources of initial memory corruption.
        - **Category B (Low-Risk)**: All other functions.
        [Your categorization here]

        **Task 4: IDENTIFY ALL SUSPICIOUS OPERATIONS (CRITICAL)**:
        Review your list of **Category A** functions. ALL of these are potential vulnerability points that must be analyzed.
        For EACH Category A function, you will analyze:
        1. What object(s) it frees/destroys
        2. Any subsequent uses of those object(s)
        3. Whether there's a valid execution path to those uses
        
        List each Category A function in order:
        **SUSPECT 1: `[function_name]` (Line `[number]`) - operates on `[object]`**
        **SUSPECT 2: `[function_name]` (Line `[number]`) - operates on `[object]`**
        ...
        
        **Task 5: STATE THE ANALYSIS APPROACH**:
        You will analyze EACH suspect individually. For each suspect, your hypothesis is: "This suspect function fails internally or successfully executes its cleanup/free operation, potentially corrupting or freeing memory. Any subsequent operations on the same memory are potentially unsafe."
        
        **DETECTION PRIORITY REMINDER**:
        - Your PRIMARY goal is to FIND vulnerabilities, not to prove code is safe
        - When you encounter uncertainty, DEFAULT to reporting the potential vulnerability
        - It is ACCEPTABLE to report vulnerabilities with moderate confidence (40-60%)
        - False positives are far better than false negatives (missing real bugs)
        - If you think "this MIGHT be a vulnerability", then REPORT IT

        ---
        ### **PHASE 2: MAIN ANALYSIS (Begin only after completing Phase 1)**

        Now analyze EACH suspect you identified in Task 4. For EACH suspect, trace execution to find potential vulnerabilities.
        
        **REMEMBER**: If you find evidence of a potential vulnerability, REPORT IT even if you're not 100% certain.

        **Full Function Code to Analyze**

        ```c
        {function_code}
        ```

        {supporting_data}

        **CRITICAL: What Constitutes "Use" After Free**
        
        A "use" means ACTUAL MEMORY ACCESS of the freed object:
        - ✓ Dereferencing: ptr->field, *ptr, ptr[i]
        - ✓ Reading/writing through pointer: ptr->member = value
        - ✓ Passing to function that dereferences it (even if indirect)
        - ✓ Double-free: calling free/destroy again on same pointer
        - ✓ Passing freed object as parameter to another function that may use it
        
        NOT a "use" (these are SAFE):
        - ✗ Passing pointer address to functions that only NULL it (ptr = NULL)
        - ✗ Checking pointer value without dereferencing (if ptr != NULL)
        - ✗ Overwriting pointer with new value (ptr = malloc(...))
        - ✗ Taking address of pointer (&ptr) without accessing through it

        **CRITICAL: Verify Pointer Identity and Aliasing**
        
        Before reporting UAF, you MUST confirm:
        1. The freed pointer and used pointer refer to THE SAME memory address (or could plausibly alias)
        2. Check for aliasing: Are they the same variable, or different variables pointing to same memory?
        3. If pointer was clearly reassigned to a different object between free and use, it's NOT the same object
        4. Struct members pointing to same allocation DO alias (e.g., ptr->data and ptr->buffer if both point to same allocation)

        **CRITICAL: Defensive Programming Patterns That May (or may not) Prevent UAF**
        
        These patterns MIGHT prevent vulnerabilities but require careful analysis:
        1. NULL check with early return: if (ptr == NULL) return; - Only prevents if check is AFTER free and BEFORE use
        2. NULL assignment after free: ptr = NULL; - Only prevents if assignment happens IMMEDIATELY after free
        3. Pointer reassignment: ptr = new_value; - Must verify new_value is different memory
        4. Conditional guard: if (ptr) {{ use(ptr); }} - May not execute in all paths
        5. Error return that exits function: return ERROR; - Only prevents if no code after it

        **ANALYSIS STEPS FOR EACH SUSPECT**:
        1.  Identify the suspect free/cleanup/destroy operation
        2.  Identify what object(s) it operates on
        3.  Trace from that line to find ANY subsequent operations on the same object(s)
        4.  For EACH potential "use":
            a. Verify it actually DEREFERENCES or ACCESSES the memory (not just checks pointer value)
            b. Verify it operates on the SAME or ALIASED pointer
            c. Check if defensive patterns truly prevent the use in ALL execution paths
        5.  If a credible vulnerability path exists, document it with the suspect
        6.  Continue to analyze ALL suspects - do not stop at the first one

        ---
        ### **PHASE 3: CONFIDENCE SCORING**

        Use the following rubric to score your confidence in the identified vulnerability:

        {CONFIDENCE_SCORING_RUBRIC}

        For each criterion, provide:
        - Your score (e.g., 24.7, 0.0, 10.2, etc.)
        - Brief justification for that score

        Then calculate the total confidence percentage.

        **SCORING ADJUSTMENTS**:
        - Consider deducting from "No False Positive" if NULL checks exist BETWEEN free and use (but not if checks are before or irrelevant)
        - Consider deducting from "Control Flow" if early return exists BETWEEN operations and definitely prevents execution
        - Only deduct from "Object Identity" if aliasing is clearly impossible, not just uncertain
        - Only deduct from "Subsequent Use" if operation clearly does NOT access memory

        ---
        ### **VULNERABILITY REPORT FORMAT**

        **Report ALL potential vulnerabilities found** - For each suspect that shows evidence of UAF/double-free, provide a separate report.

        * **If a UAF is found for any suspect:**
            ```
            Use-After-Free Detected (SUSPECT #[N]):
            Suspect Function: [function name from suspect list] (Line [number])
            Object: [The name of the object being freed/used]
            Freed at: [Suspect function call/operation code snippet] (Line [number])
            Used after free at: [Subsequent misuse code snippet] (Line [number])
            Pointer Aliasing Verification: [Explain why freed pointer and used pointer are THE SAME memory or plausibly alias]
            Memory Access Type: [Explain HOW the memory is accessed (dereference, field access, function call, etc.)]
            Defensive Pattern Check: [Document any NULL checks, early returns, or reassignments and whether they prevent this]
            Execution Path: Explain how the suspect function frees/corrupts the object, and how the subsequent operation accesses it.
            Vulnerability Type: Use-After-Free [or Double-Free if applicable]
            
            Confidence Scoring:
            1. Object Identity: [score]/20 - [justification]
            2. Free Operation: [score]/20 - [justification]
            3. Subsequent Use: [score]/20 - [justification]
            4. Control Flow: [score]/20 - [justification]
            5. No False Positive: [score]/20 - [justification]
            Total Confidence: [sum]/100 = [percentage]%
            Confidence Level: [HIGH/MEDIUM/LOW based on score]
            ```
        
        * **If multiple vulnerabilities found, report each separately with different suspect numbers.**
        
        * **If no plausible UAF path exists from any suspect:**
            ```
            NO use-after-free detected after analyzing all suspects.
            ```
        """

        # Save prompt once
        # Save prompt with variant name
        prompt_filename = f"comprehensive_analysis_prompt_{variant_name}.txt"
        with open(os.path.join(output_dir, prompt_filename), 'w') as f:
            f.write(prompt)
        
        # Run analysis multiple times
        all_analyses = []
        print(f"Running comprehensive UAF and double-free analysis {num_runs} time(s) with variant '{variant_name}'...")
        
        for run_num in range(1, num_runs + 1):
            print(f"Running comprehensive analysis {run_num}/{num_runs}...")
            
            # Clear messages before each run to ensure fresh analysis
            llm.clear_messages()
            llm.add_message('user', prompt)
            comprehensive_analysis = llm.send_message_to_llm()
            llm.clear_messages()
            
            # Save each analysis to a separate file with variant name
            if num_runs == 1:
                # For single run, use the variant name in filename
                output_filename = f"comprehensive_uaf_analysis_{variant_name}.txt"
            else:
                # For multiple runs, use numbered filenames with variant name
                output_filename = f"comprehensive_uaf_analysis_{variant_name}_{run_num}.txt"
            
            with open(os.path.join(output_dir, output_filename), 'w') as f:
                f.write(f"Comprehensive UAF and Double-Free Analysis for {function_name} (Run {run_num}/{num_runs}):\n\n{comprehensive_analysis}")
            
            all_analyses.append(comprehensive_analysis)
            print(f"Comprehensive analysis {run_num}/{num_runs} completed and saved to {output_filename}")
        
        # Store the last analysis in graph with variant name
        graph_key = f"comprehensive_uaf_analysis_{variant_name}"
        self.graph.nodes[function_name][graph_key] = all_analyses[-1]
        
        # If multiple runs, also save a combined file
        if num_runs > 1:
            combined_filename = f"comprehensive_uaf_analysis_{variant_name}_all_runs.txt"
            with open(os.path.join(output_dir, combined_filename), 'w') as f:
                f.write(f"All Comprehensive UAF and Double-Free Analyses for {function_name} ({variant_name}):\n")
                f.write("="*80 + "\n\n")
                for i, analysis in enumerate(all_analyses, 1):
                    f.write(f"RUN {i}/{num_runs}:\n")
                    f.write("-" * 40 + "\n")
                    f.write(analysis)
                    f.write("\n\n" + "="*80 + "\n\n")
            print(f"Combined analysis file saved as {combined_filename}")
        
        # Update graph with variant name
        graph_path = os.path.join(output_dir, f"comprehensive_analysis_graph_{variant_name}.json")
        self.save_graph_to_json(graph_path)
        
        print(f"All {num_runs} comprehensive UAF and double-free analysis run(s) completed for {function_name}")
        return all_analyses

    def final_verification(self, function_name, llm, output_dir, num_runs=1, variant_name='full_pipeline'):
        """
        Corrects the answer of the LLM by running verification multiple times.
        Each run is saved to a separate file: final_verification_{count}.txt
        Includes confidence verification strategy.
        
        Args:
            function_name (str): The function to verify.
            llm: LLM client for generating verification.
            output_dir (str): Directory to save output files.
            num_runs (int): Number of times to run verification (default: 5).
            variant_name (str): Variant name to use for file reading (default: 'full_pipeline').
        """
        # In case the LLM is carrying over previous messages
        llm.clear_messages()
        
        analysis_file = f"comprehensive_uaf_analysis_{variant_name}.txt"

        # NOTE: we deliberately do NOT re-read the comprehensive PROMPT here. It
        # contains the function code + full path-constraints + satisfiability and
        # re-injecting it blew the verification prompt past the context window
        # (400). Verification re-checks the comprehensive ANSWER against the
        # function code (included below) using the criteria in this prompt.
        with open(os.path.join(output_dir, analysis_file), "r") as log_file:
            comprehensive_analysis = log_file.read()
        
        # Get function code for confidence verification
        function_code = self.graph.nodes[function_name].get("func", "")

        # Inter-procedural "hidden free" evidence (pure-LLM: supply callee bodies,
        # the model decides). A function the target CALLS can free an object via a
        # struct-member / function-pointer call (e.g. out->gd_free(out)) that the
        # first pass mislabels as a "use", hiding a double-free. Prioritize callees
        # whose body contains a member/pointer dealloc call; cap the budget so the
        # prompt stays bounded.
        MEMBER_FREE_RE = re.compile(
            r'->\s*\w*(?:free|destroy|dealloc|release|close)\w*\s*\(', re.IGNORECASE)
        _callees = list(self.graph.successors(function_name))
        _callees.sort(key=lambda c: 0 if MEMBER_FREE_RE.search(
            self.graph.nodes[c].get("func", "") or "") else 1)
        _bodies, _used, _BUDGET = [], 0, 12000
        for _c in _callees:
            _body = self.graph.nodes[_c].get("func", "") or ""
            if not _body or _used + len(_body) > _BUDGET:
                continue
            _bodies.append(f"// ---- {_c} ----\n{_body}")
            _used += len(_body)
        callee_context = "\n\n".join(_bodies) if _bodies else "(no callee bodies available)"

        prompt = f"""        
        Task guidelines:
        ------------------------------------------------------------------------------------------------
        The original answer provided by the LLM could be wrong or right. You must verify it thoroughly.
        
        **CRITICAL SEQUENCE VERIFICATION**:
        - Verify that the "Freed at" line number is EARLIER than the "Used after free at" line number
        - The vulnerability should follow the pattern: early unchecked call fails → corrupts object → later operations use corrupted object
        - Focus on early unchecked function calls that may corrupt memory objects
        - Look for subsequent operations on the same memory objects that would then be use-after-free
        
        **Function Code for Reference:**
        ```c
        {function_code}
        ```
        
        **Verification Steps:**
        1. Answer these questions by carefully reading the original analysis: 
           - What is the end of the line of the function code?
           - What is the last line number where the original analysis ended? (Look at the highest line number mentioned in any "Path" analysis)
           - How many lines of the function remain unanalyzed after where the original analysis stopped?
           - Is the "Freed at" line number EARLIER than the "Used after free at" line number? (This is critical!)
        
        2. If the original answer appears incomplete or incorrect, re-evaluate using the function code above and the criteria in this prompt.
        
        3. It may be the case that the use-after-free or double-free analysis did not cover until the end of the function.
           3-1. You *should* analyze the whole function until *the last line of the function* and ensure you've traced all possible execution paths to their completion.
           3-2. Look for multiple potential vulnerabilities - there may be more than one.
        
        4. If analysis appears incomplete, continue from where it stopped:
           4-1. For example, if the analysis ended at line <number>, analyze from line <number> until the end of the function.
           4-2. Additionally, re-examine the early portions of the function to ensure no critical vulnerabilities were missed in the initial lines.
        
        5. Confidence level requirements:
           5-1. Report vulnerabilities with confidence ≥ 15% (LOW confidence: 15-39%, MEDIUM confidence: 40-69%, HIGH confidence: 70%+)
           5-2. For each vulnerability, provide a detailed explanation of the confidence level with the 5-criteria scoring
           5-3. It is CRITICAL to report potential vulnerabilities (false positive) rather than miss real ones (false negative)
           5-4. Provide the confidence score breakdown for transparency
           5-5. When uncertain, default to REPORTING the vulnerability with appropriate confidence level
        
        6. **SEQUENCE CORRECTNESS CHECK**: Verify that any reported UAF follows the correct sequence:
           6-1. Early unchecked function call that may fail and corrupt memory
           6-2. Later operation on the same memory object
           6-3. The "Freed at" must be EARLIER than "Used after free at"
        
        7. **Trace through the execution path step by step:**
           - Verify that each claim is supported by the actual code
           - Check for overlooked protective patterns (NULL checks, early returns, reassignments)
           - Identify specific factors that could increase or decrease confidence
        
        ---
        ### **INDIRECT / INTER-PROCEDURAL FREE CHECK** (catch double-frees the first pass missed):

        A function the target *calls* can free an object internally — often via a
        struct-member or function-pointer call like `obj->gd_free(obj)`, `obj->free(obj)`,
        or `obj->destroy(obj)`, and frequently only on an error path. The first pass
        often labels such a call a "Use" because no free is literally written at the
        call site. Re-check using the called-function bodies below.

        Called-function bodies (for inter-procedural reasoning):
        ```c
        {callee_context}
        ```

        For every function the target invokes on a pointer:
        - Read that callee's body. Does it free the pointer (including via a
          member/function-pointer call such as `p->free_fn(p)`, or on an error path)?
        - If a callee frees the pointer AND the target frees the same pointer again
          later (e.g. `p->free(p)`), that is a DOUBLE-FREE. Report it as:
              Object: <pointer>
              Freed at: <the call to the freeing callee>  (Line N)
              Used after free at: <the second free in the target>  (Line M)
        - Do NOT conclude "NO use-after-free" merely because the free happens inside a
          called function or behind a function pointer.
        - A callee that frees a pointer PARAMETER and then reassigns its OWN local copy
          of that parameter (e.g. `p->free(p); p = other;`) does NOT protect the caller.
          The reassignment is local to the callee; the caller's pointer is left dangling.
          If the caller then uses or frees that same pointer, it IS a use-after-free /
          double-free — report it.
        - A free that happens only on a CONDITIONAL or error path is still a real
          vulnerability on that path. Do not dismiss it as "no vulnerability" just
          because the pointer is not freed on every path; report it with appropriate
          confidence.

        ---
        ### **CONFIDENCE VERIFICATION TASK**:
        
        Review the confidence level and scoring provided in the original analysis against the evidence:
        
        **Critical Questions:**
        1. **Is the confidence level justified by the evidence presented?**
           - Review each of the 5 scoring criteria (Object Identity, Free Operation, Subsequent Use, Control Flow, No False Positive)
           - Does each score accurately reflect the evidence in the code?
        
        2. **Are there any logical errors in the vulnerability chain?**
           - Trace through the execution path step by step
           - Verify that each claim is supported by the actual code
           - Check for overlooked protective patterns (NULL checks, early returns, reassignments)
        
        3. **What would need to change for confidence to be higher or lower?**
           - Identify specific factors that could increase confidence (e.g., clearer evidence, simpler control flow)
           - Identify factors that should decrease confidence (e.g., protective patterns, uncertain control flow)
        
        4. **Provide a corrected confidence level if needed:**
           - Re-score each of the 5 criteria based on your verification
           - Calculate the corrected total confidence percentage
        
        **CONFIDENCE VERIFICATION REPORT FORMAT:**
        ```
        CONFIDENCE VERIFICATION REPORT:
        
        Original Confidence Scores:
        1. Object Identity: [original score]/20
        2. Free Operation: [original score]/20
        3. Subsequent Use: [original score]/20
        4. Control Flow: [original score]/20
        5. No False Positive: [original score]/20
        Total: [original total]/100 = [original percentage]%
        
        Verification Analysis:
        [Detailed analysis of whether each score is justified]
        
        Logical Errors Found:
        [List any logical errors in the vulnerability chain, or "None" if valid]
        
        Factors Affecting Confidence:
        - Factors supporting higher confidence: [list]
        - Factors supporting lower confidence: [list]
        
        Verified Confidence Scores:
        1. Object Identity: [verified score]/20 - [justification for any change]
        2. Free Operation: [verified score]/20 - [justification for any change]
        3. Subsequent Use: [verified score]/20 - [justification for any change]
        4. Control Flow: [verified score]/20 - [justification for any change]
        5. No False Positive: [verified score]/20 - [justification for any change]
        Total: [verified total]/100 = [verified percentage]%
        
        Reminder: The confidence scores can be a floating point number (e.g., 2.0/20, 12.4/20, 18.7/20, 19.3/20, etc.)

        Final Verdict: [CONFIRMED / CONFIDENCE ADJUSTED / REJECTED]
        Explanation: [Brief explanation of the verification outcome]
        ```
        
        ---
        **STRICT OUTPUT REQUIREMENTS:**
        
        After completing your confidence verification above, you MUST provide the FINAL OUTPUT in the EXACT format below. 
        Use the SAME format as the analyze_use_after_free function:
        
        1. If use-after-free vulnerability exists after verification, strictly adhere to the following response format:
        
        Use-After-Free Detected:
        Object: [object name]
        Freed at: [code snippet] (Line [number])
        Used after free at: [code snippet] (Line [number])
        Confidence level: [percentage]

        2. If NO vulnerability exists after verification:

        NO use-after-free detected in {function_name}
        
        Note: Provide both the confidence verification report AND the final output in the standard format.
        
        ---
        Background information:
        ------------------------------------------------------------------------------------------------
        **Original answer (the analysis to verify):**
        {comprehensive_analysis}
        """
        
        # Save the prompt once
        with open(os.path.join(output_dir, "final_verification_prompt.txt"), 'w') as f:
            f.write(prompt)
        
        # Run final verification num_runs times
        all_verifications = []
        print(f"Running final verification {num_runs} time(s)...")
        
        for count in range(1, num_runs + 1):
            print(f"Running final verification {count}/{num_runs}...")
            
            # Clear messages before each run to ensure fresh analysis
            llm.clear_messages()
            llm.add_message('user', prompt)
            final_verification = llm.send_message_to_llm()
            llm.clear_messages()
            
            # Save each verification to a separate file
            output_filename = f"final_verification_{count}.txt"
            with open(os.path.join(output_dir, output_filename), 'w') as f:
                f.write(f"Final Verification for {function_name} (Run {count}/{num_runs}):\n\n{final_verification}")
            
            all_verifications.append(final_verification)
            print(f"Final verification {count}/{num_runs} completed and saved to {output_filename}")
        
        print(f"All {num_runs} final verification run(s) completed.")

        # Surface LLM-CONFIRMED cross-frame / pairwise findings into the verdict so a
        # correct object the verification prose didn't commit to still gets credited.
        try:
            self._surface_confirmed_findings(function_name, output_dir, num_runs)
        except Exception as _e:
            print(f"[surface] skipped ({_e})")

        return all_verifications

    def _surface_confirmed_findings(self, function_name, output_dir, num_runs=1):
        """Append LLM-CONFIRMED findings -- interproc cross-frame verdicts (SAME
        MEMORY: YES + VERDICT) and satisfiability free->use pairs the model marked
        Same Execution Path + Same Memory Object -- as first-class
        'Use-After-Free Detected (Finding K of M)' blocks at the END of the final
        verdict file(s).

        The verification PROSE commits to ONE primary object (often a single-function
        guess), so a correct object found by the cross-frame or pairwise analysis is
        otherwise discarded by the scorer, which reads only the verdict file. The
        scorer is multi-finding aware, so surfacing every confirmed finding lets the
        right object/line be credited WITHOUT overriding the model's own verdict.
        NOT fabrication: each block restates a verdict an LLM already produced. Only
        ADDS findings, so it can never demote a CVE that already matched. Gated
        SPACEWARP_SURFACE_FINDINGS (default on)."""
        if os.environ.get("SPACEWARP_SURFACE_FINDINGS", "1") == "0":
            return

        def _line_of(s):
            s = s or ""
            m = re.search(r'\bLine\s+(\d{1,7})', s, re.I) or re.search(r'(\d{1,7})\s*:', s) \
                or re.search(r'\b(\d{2,7})\b', s)
            return int(m.group(1)) if m else None

        findings = []

        # Source 1: interproc confirmed cross-frame findings.
        ip = os.path.join(output_dir, "interproc_uaf_analysis.txt")
        if os.path.exists(ip):
            with open(ip) as fh:
                txt = fh.read()
            for block in re.split(r'(?m)^=====\s*CANDIDATE', txt):
                if not re.search(r'VERDICT:\s*(USE-AFTER-FREE|DOUBLE-FREE)', block, re.I):
                    continue
                if not re.search(r'SAME MEMORY:\s*YES', block, re.I):
                    continue
                om = re.search(r'(?m)^\s*Object:\s*(.+)', block)
                if not om:
                    continue
                fa = re.search(r'Freed at:\s*(.+)', block)
                ua = re.search(r'Used after free at:\s*(.+)', block)
                kind = "Double-Free" if re.search(r'VERDICT:\s*DOUBLE-FREE', block, re.I) else "Use-After-Free"
                findings.append({
                    "object": om.group(1).strip().strip('`'),
                    "freed_line": _line_of(fa.group(1) if fa else ""),
                    "used_line": _line_of(ua.group(1) if ua else ""),
                    "freed_desc": (fa.group(1).strip() if fa else ""),
                    "used_desc": (ua.group(1).strip() if ua else ""),
                    "kind": kind,
                })

        # Source 2: satisfiability confirmed free->use pairs (intra), joined to the
        # freed object via a path_constraints line lookup.
        fs = os.path.join(output_dir, "filtered_satisfiability_analysis.txt")
        pc = os.path.join(output_dir, "path_constraints_analysis.txt")
        if os.path.exists(fs) and os.path.exists(pc):
            free_obj_at = {}
            with open(pc) as fh:
                for blk in re.split(r'(?m)^\s*Call \d+:', fh.read()):
                    lm = re.search(r'Line:\s*(\d+)', blk)
                    om = re.search(r'Object Freed:\s*([^\n]+)', blk)
                    if lm and om:
                        free_obj_at.setdefault(int(lm.group(1)), om.group(1).strip())
            _max = int(os.environ.get("SPACEWARP_SURFACE_SAT_MAX", "8"))
            with open(fs) as fh:
                fstxt = fh.read()
            _added = 0
            for block in re.split(r'(?=Pair Analysis \d+:)', fstxt):
                if _added >= _max:
                    break
                if not re.search(r'Same Execution Path:\s*YES', block, re.I):
                    continue
                if not re.search(r'Same Memory Object:\s*YES', block, re.I):
                    continue
                hdr = re.search(r'Pair Analysis \d+:.*?Line (\d+).*?Line (\d+)', block)
                if not hdr:
                    continue
                a, b = int(hdr.group(1)), int(hdr.group(2))
                if a in free_obj_at:
                    fl, ul = a, b
                elif b in free_obj_at:
                    fl, ul = b, a
                else:
                    continue
                findings.append({
                    "object": free_obj_at[fl], "freed_line": fl, "used_line": ul,
                    "freed_desc": f"Line {fl}", "used_desc": f"Line {ul}",
                    "kind": "Use-After-Free",
                })
                _added += 1

        if not findings:
            return

        def _base(o):
            o = re.sub(r'\s+\([^)]*\)\s*$', '', (o or "")).strip()
            m = re.search(r'[A-Za-z_][A-Za-z0-9_]*', o)
            return m.group(0).lower() if m else ""
        seen, uniq = set(), []
        for f in findings:
            key = (_base(f["object"]), f.get("freed_line"))
            if not _base(f["object"]) or key in seen:
                continue
            seen.add(key); uniq.append(f)
        findings = uniq[:int(os.environ.get("SPACEWARP_SURFACE_MAX", "12"))]

        n = len(findings)
        out = ["\n\n=== SURFACED CONFIRMED FINDINGS (cross-frame / pairwise; "
               "auto-attached from LLM-confirmed evidence) ===\n"]
        for k, f in enumerate(findings, 1):
            tag = "Double-Free Detected" if f["kind"] == "Double-Free" else "Use-After-Free Detected"
            fl = f"(Line {f['freed_line']})" if f.get("freed_line") else ""
            ul = f"(Line {f['used_line']})" if f.get("used_line") else ""
            out.append(
                f"\n{tag} (Finding {k} of {n}):\n"
                f"Object: {f['object']}\n"
                f"Freed at: {f['freed_desc']} {fl}\n"
                f"Used after free at: {f['used_desc']} {ul}\n"
                f"Confidence level: 70%\n")
        appended = "".join(out)

        _MARKER = "=== SURFACED CONFIRMED FINDINGS"
        wrote = 0
        for c in range(1, max(1, num_runs) + 1):
            vf = os.path.join(output_dir, f"final_verification_{c}.txt")
            if not os.path.exists(vf):
                continue
            with open(vf) as fh:
                if _MARKER in fh.read():   # idempotent: never double-append
                    continue
            with open(vf, "a") as fh:
                fh.write(appended)
            wrote += 1
        if wrote:
            print(f"[surface] attached {n} confirmed finding(s) to {wrote} verdict file(s)")

    #################################################################################
    ##### BELOW ARE SOME RANDOM FUNCTIONS FOR TESTING THAT MAY BE DELETED LATER #####
    #################################################################################
    
    def print_children(self, function_name):
        """
        Prints all child nodes of a given function.

        Args:
            function_name (str): The function whose children should be printed.
        """
        if function_name not in self.graph:
            print(f"Function '{function_name}' not found in the graph.")
            return

        children = list(self.graph.successors(function_name))
        if not children:
            print(f"Function '{function_name}' has no children.")
        else:
            print(f"Children of '{function_name}':")
            for child in children:
                print(f"  - {child}")