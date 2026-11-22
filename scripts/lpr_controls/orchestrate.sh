#!/usr/bin/env bash
# Autonomous pipeline on the Vast instance (2026-11-22). Waits for the sentinels the cluster-side push
# creates (/workspace/DONE_P0, DONE_P1, DONE_P2) and drives run_controls.sh on two GPU lanes.
# Progress: /workspace/logs/orchestrate.log ; per-run logs: /workspace/logs/<name>.log
X=/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily; cd $X; mkdir -p /workspace/logs
PY=/workspace/env/bin/python
log() { echo "[$(date '+%F %T')] $*" >> /workspace/logs/orchestrate.log; }
wait_for() { until [[ -f /workspace/$1 ]]; do sleep 60; done; log "sentinel $1 present"; }
log "orchestrator started (pid $$)"
# ---- GPU 1 lane: CUB (needs P0) -> imagenet lfcbm, salfcbm controls (need P1) -> lfcbm sweep
( wait_for DONE_P0; log "GPU1: cub queue";              GPU=1 bash run_controls.sh cub >> /workspace/logs/orchestrate.log 2>&1
  wait_for DONE_P1; log "GPU1: imagenet lfcbm controls"; GPU=1 bash run_controls.sh imagenet lfcbm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU1: imagenet salfcbm controls";                 GPU=1 bash run_controls.sh imagenet salfcbm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU1: lfcbm sweep";                               GPU=1 bash run_controls.sh sweep lfcbm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU1 lane done"; touch /workspace/LANE1_DONE ) &
# ---- GPU 0 lane: gate (needs P1) -> imagenet cfm controls -> cfm sweep -> salfcbm sweep
( wait_for DONE_P1; log "GPU0: gate";                    GPU=0 bash run_controls.sh gate >> /workspace/logs/orchestrate.log 2>&1
  $PY $X/gate_check.py >> /workspace/logs/orchestrate.log 2>&1
  log "GPU0: imagenet cfm controls";                     GPU=0 bash run_controls.sh imagenet cfm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU0: cfm sweep";                                 GPU=0 bash run_controls.sh sweep cfm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU0: salfcbm sweep";                             GPU=0 bash run_controls.sh sweep salfcbm >> /workspace/logs/orchestrate.log 2>&1
  log "GPU0 lane done"; touch /workspace/LANE0_DONE ) &
wait
# ---- final: selected lambda, full pool, full grid (needs P2)
$PY $X/select_lambda.py >> /workspace/logs/orchestrate.log 2>&1
wait_for DONE_P2
l2() { $PY -c "import json;print(json.load(open('/workspace/logs/selected_lambda.json'))['$1'])"; }
( log "GPU0: final cfm l2=$(l2 cfm)";   GPU=0 SEVS=1,2,3,4,5 bash run_controls.sh final cfm $(l2 cfm) >> /workspace/logs/orchestrate.log 2>&1 ) &
( log "GPU1: final lfcbm l2=$(l2 lfcbm)";   GPU=1 SEVS=1,2,3,4,5 bash run_controls.sh final lfcbm $(l2 lfcbm) >> /workspace/logs/orchestrate.log 2>&1
  log "GPU1: final salfcbm l2=$(l2 salfcbm)"; GPU=1 SEVS=1,2,3,4,5 bash run_controls.sh final salfcbm $(l2 salfcbm) >> /workspace/logs/orchestrate.log 2>&1 ) &
wait
log "ALL DONE"; touch /workspace/ALL_DONE
