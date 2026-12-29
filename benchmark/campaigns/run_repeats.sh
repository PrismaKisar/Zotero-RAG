#!/usr/bin/env bash
# Rerun the generative rows of the dev campaign to measure run-to-run variation.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROWS="${ROWS:-reader,oracle_context_generative,delivered_hybrid}"
CORPORA="${CORPORA:-qasper qasa}"
for rep in 1 2 3; do
  for c in $CORPORA; do
    out="runs/dev/repeat/rep$rep/$c"
    mkdir -p "$out"
    uv run python -m benchmark.campaigns.ablation \
      --golden-dir "data/dev/$c" --hash-map "data/dev/$c/pdf_hash_map.json" \
      --work-dir data/dev/grobid --collection-suffix _dev --only "$ROWS" \
      --out-file "$out/ablation_results.csv" --strata-file "$out/strata.md" \
      >"$out/run.log" 2>&1
    echo "rep$rep $c exit $?"
  done
done
