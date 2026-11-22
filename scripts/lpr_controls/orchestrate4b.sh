#!/usr/bin/env bash
# Grid-edge extension for CFM on the small sets (2026-11-22 22:35 CET): the first sweep selected the grid minimum on
# CUB (1e-6) and the grid maximum on SkinCon / Derm7pt (0.1). Extend the grid outward, reselect, and rerun the final
# only if the selection moved. GPU 1. Marker: /workspace/CFM_SMALL_EXT_DONE.
X=/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily; cd $X; mkdir -p /workspace/logs
PY=/workspace/env/bin/python
log() { echo "[$(date '+%F %T')] $*" >> /workspace/logs/orchestrate4b.log; }
sel() { $PY -c "import json;print(json.load(open('/workspace/logs/selected_lambda_$1.json'))['cfm'])"; }
log "orchestrator4b started (pid $$)"
for ds in cub skincon derm7pt; do
  old=$(sel $ds)
  if [[ $ds == cub ]]; then grid="1e-8 1e-7"; else grid="0.3 1 3"; fi
  log "GPU1: sweep cfm $ds extra grid: $grid (selected so far $old)"
  GPU=1 L2S="$grid" bash run_controls.sh sweep cfm $ds >> /workspace/logs/orchestrate4b.log 2>&1
  $PY select_lambda.py $ds cfm >> /workspace/logs/orchestrate4b.log 2>&1
  new=$(sel $ds)
  if [[ $new != $old ]]; then log "GPU1: selection moved $old -> $new, final cfm $ds"; GPU=1 bash run_controls.sh final cfm $new $ds >> /workspace/logs/orchestrate4b.log 2>&1
  else log "selection unchanged ($old) for $ds"; fi
done
log "CFM small-set grid extension done"; touch /workspace/CFM_SMALL_EXT_DONE
