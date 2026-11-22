#!/usr/bin/env bash
# CFM own penalty on the small sets (author request 2026-11-22 22:15 CET): CFM's deployed recipe is dense L2 with a
# selected strength, so sweep (5 lambdas, LPR only, 20 % held-out corrupted rows) + final at the selected lambda
# (all controls, full 10x5 grid) on CUB, SkinCon, Derm7pt. GPU 1, minutes each. Marker: /workspace/CFM_SMALL_DONE.
X=/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily; cd $X; mkdir -p /workspace/logs
PY=/workspace/env/bin/python
log() { echo "[$(date '+%F %T')] $*" >> /workspace/logs/orchestrate4.log; }
log "orchestrator4 started (pid $$)"
for ds in cub skincon derm7pt; do
  log "GPU1: sweep cfm $ds"; GPU=1 bash run_controls.sh sweep cfm $ds >> /workspace/logs/orchestrate4.log 2>&1
  $PY select_lambda.py $ds cfm >> /workspace/logs/orchestrate4.log 2>&1
  l2=$($PY -c "import json;print(json.load(open('/workspace/logs/selected_lambda_$ds.json'))['cfm'])")
  log "GPU1: final cfm $ds l2=$l2"; GPU=1 bash run_controls.sh final cfm $l2 $ds >> /workspace/logs/orchestrate4.log 2>&1
done
log "CFM small-set own penalty done"; touch /workspace/CFM_SMALL_DONE
