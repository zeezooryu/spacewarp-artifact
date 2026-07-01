#!/usr/bin/env python3
"""Apply the confirmed-finding surfacing post-pass to existing COMPLETED outputs
without re-running the LLM (no GPU).

It reads the interproc + satisfiability + path_constraints artifacts already on
disk and appends LLM-confirmed findings (cross-frame verdicts with SAME MEMORY:
YES, and satisfiability pairs marked Same Execution Path + Same Memory Object) to
each final_verification_1.txt, so the multi-finding scorer can credit the right
object/line. Idempotent (skips files already surfaced) and safe to run while a
benchmark run is in progress -- it only touches functions that already have a
final_verification_1.txt (i.e. ones the run has finished and won't re-touch).

Usage:
    python3 apply_surfacing.py                # output/, experiment 5
    python3 apply_surfacing.py --experiment 5 --output-dir output
"""
import os, sys, json, glob, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
from llama3_agent_curl import Agent

exp, root = "5", "output"
for i, a in enumerate(sys.argv):
    if a == "--experiment" and i + 1 < len(sys.argv): exp = sys.argv[i + 1]
    if a == "--output-dir" and i + 1 < len(sys.argv): root = sys.argv[i + 1]

# Minimal agent -- the surfacing method uses only output_dir, not the graph.
_d = tempfile.mkdtemp(); _gp = os.path.join(_d, "g.json")
open(_gp, "w").write(json.dumps({"directed": True, "multigraph": False, "graph": {},
    "nodes": [{"id": "x", "func": "1: x", "file": "a.c"}], "links": []}))
agent = Agent(_gp)

n = 0
for vf in glob.glob(f"{root}/*/experiment_{exp}/*/final_verification_1.txt"):
    od = os.path.dirname(vf)
    try:
        agent._surface_confirmed_findings(os.path.basename(od), od, 1)
        n += 1
    except Exception as e:
        print("skip", od, e)
print(f"surfacing pass complete over {n} completed function dirs (experiment {exp})")
