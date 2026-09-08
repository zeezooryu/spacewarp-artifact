# SpaceWarp — Artifact

SpaceWarp is a graph-guided, multi-stage framework that uses a local open-weights LLM
(Llama 3.3 70B) to detect **inter-procedural use-after-free (UAF) and double-free (DF)**
vulnerabilities in C code under context-window constraints. It traverses the call graph
bottom-up to build compact free-summaries, then composes them with path constraints,
use-site enumeration, a cross-frame join, a feasibility screen, a comprehensive verdict,
and a secondary-validation stage (7 stages total).

This artifact lets you **reproduce every table in the paper** from the shipped model
outputs — *without* re-running the 70B model — and inspect/run the full pipeline.

## Layout
```
spacewarp/
  agents/                       per-codebase pipeline agents (the 7-stage analysis)
  main_process_all.py           pipeline driver (runs stages over a codebase)
  client_vllm.py                LLM client (vLLM/OpenAI-compatible)
  preprocessing/                LLVM call-graph extraction + the 18 benchmark call graphs
    results/*_final_output.json  the 18 codebases' call graphs
  check_benchmark_results.py    authoritative CVE-recall scorer
  generate_summary_table.py     7-stage x 18-codebase ablation table
  verify_numbers.py             one-shot: recall, per-stage ablation, alert density (writes verified_numbers.json)
  benchmark30.py                the 30-CVE benchmark membership + self-check
  {analyze_ablation_consistent,extract_alerts,apply_surfacing}.py   scoring helpers
  ground_truth_config.json      ground-truth CVEs (freed object, sites, functions)
  doc/benchmark_table.json      per-codebase metrics (functions, LOC, context)
  binutils_component_targets.txt  the 553-function binutils component sweep list
  baselines/                    baseline-tool detection outputs (agents / web LLMs)
results/
  verdicts.tar.gz               model outputs for all 18 codebases x 7 stages (verdict files only)
  verified_numbers.json         reference values every number in the paper traces to
reproduce.sh                    one command: unpack verdicts + regenerate all tables
```

## Reproduce the results (no GPU / no model needed)
Scoring is pure Python 3 (standard library only).
```bash
bash reproduce.sh
```
This unpacks `results/verdicts.tar.gz` into `spacewarp/output_sweep/` and runs the scorers,
printing: the headline recall (29/30), the 7-stage ablation table (recall / alerts / KLOC),
and the alert-density figures. Compare against the shipped `results/verified_numbers.json`.

## Re-run the pipeline from scratch (optional; needs a GPU + the model)
```bash
pip install -r requirements.txt
# Serve Llama 3.3 70B locally (e.g., vLLM) and point client_vllm.py at it, then:
cd spacewarp
python main_process_all.py --library <codebase_key> --experiment "7,6,5,2,1;3;4" --output-dir output_sweep
```
`<codebase_key>` is any graph under `preprocessing/results/` (e.g., `cups_2.4.5`, `curl_8.18.0`).
Experiments 1–7 correspond to the cumulative stages Baseline → Secondary Validation.

## Prompts (for reviewers)
The full LLM prompts for every pipeline stage are shipped **verbatim, embedded in the
per-codebase agent scripts** at `spacewarp/agents/llama3_agent_<codebase>.py` (21 agents).
All 21 are byte-identical except `llama3_agent_gm.py` (GraphicsMagick), which additionally
lists the project's custom allocator wrapper `MagickFreeMemory` in the deallocator-keyword
set — an allocator-API fact, not a hint about any specific bug. Within any agent, the stage
prompts are the string literals:

| Prompt variable / literal | Pipeline stage |
|---------------------------|----------------|
| the `Analyze use-after-free …` prompt | S1 Baseline / S2 Free Summary |
| `_pc_template` | S3 Path Constraints |
| `_us_template` | S4 Use-Site |
| the comprehensive full-pipeline prompt | S5 Cross-Frame / S6 Feasibility |
| the `final_verification` prompt | S7 Secondary Validation |

For a concrete rendered example, any function directory produced by a full run contains the
exact prompt text sent to the model (`*_prompt*.txt` / `comprehensive_analysis_prompt_full_pipeline.txt`).

## Notes
- **binutils** is component-scoped for the ablation (the CVE-bearing readelf / libiberty-demangler
  components, 553 functions); the full graph is still ingested for propagation.
- Verdicts are the model's textual analyses; no scoring step calls a network or an LLM.
