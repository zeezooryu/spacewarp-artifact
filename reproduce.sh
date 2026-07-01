#!/usr/bin/env bash
# Reproduce the paper's tables from the shipped model outputs. No GPU / no model needed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "[1/2] Unpacking model verdicts into spacewarp/output_sweep/ ..."
tar xzf results/verdicts.tar.gz -C spacewarp/
echo "     done ($(find spacewarp/output_sweep -maxdepth 1 -type d | wc -l) codebase dirs)"

cd spacewarp
PY="${PYTHON:-python3}"

echo "[2/2] Scoring ..."
echo "=== Headline recall + per-stage ablation + alert density (verify_numbers.py) ==="
"$PY" verify_numbers.py --output-dir output_sweep || true
echo
echo "=== 7-stage x 18-codebase ablation table (generate_summary_table.py) ==="
"$PY" generate_summary_table.py --output-dir output_sweep || true
echo
echo "=== CVE-recall detail at the verification stage (check_benchmark_results.py) ==="
"$PY" check_benchmark_results.py --output-dir output_sweep --experiment 7 || true
echo
echo "Reference values are in results/verified_numbers.json (should match the above)."
