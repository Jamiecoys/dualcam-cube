#!/bin/sh
# Read and evaluate sessions one after another: scripts/batch_eval.sh data/sessions/<id> ...
set -u
for s in "$@"; do
  echo "=== $s"
  [ -f "$s/readings.jsonl" ] || uv run dualcam read "$s" 2>&1 | grep -v "Context leak\|onnxruntime:" | grep -v "/.*frames,"
  uv run dualcam eval "$s" 2>&1 | grep -v "Context leak"
done
