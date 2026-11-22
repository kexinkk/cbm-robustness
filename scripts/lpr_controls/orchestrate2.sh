#!/usr/bin/env bash
# Extension stage (2026-11-22 22:00 CET, after the author's 20:50 decision). Runs beside orchestrate.sh.
#  GPU1 now: CUB ctrl rerun (per-family own recipes, adapters saved) after the skin queue; then explain + exploss
#            for CUB x 6 and skin x 12 on the saved _ctrl adapters.
#  after ALL_DONE (both ImageNet lanes + finals): ImageNet dcbm, pcbm ctrl on GPU0; explain + exploss for
#            ImageNet x 5 split over both GPUs. Marker: /workspace/EXT_DONE.
X=/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily; cd $X; mkdir -p /workspace/logs
log() { echo "[$(date '+%F %T')] $*" >> /workspace/logs/orchestrate2.log; }
wait_for() { until [[ -f /workspace/$1 ]]; do sleep 60; done; log "marker $1 present"; }
log "orchestrator2 started (pid $$)"
( until tail -1 /workspace/logs/skin_queue.log 2>/dev/null | grep -qE "(ok|FAILED) ctrl_derm7pt_dcbm"; do sleep 30; done
  log "GPU1: cub ctrl rerun (own recipes)";  GPU=1 bash run_controls.sh cub >> /workspace/logs/orchestrate2.log 2>&1
  for ds in cub skincon derm7pt; do for fam in lfcbm pcbm cfm salfcbm slcbm dcbm; do
    GPU=1 bash run_controls.sh explain $ds $fam >> /workspace/logs/orchestrate2.log 2>&1
    GPU=1 bash run_controls.sh exploss $ds $fam >> /workspace/logs/orchestrate2.log 2>&1
  done; done
  log "GPU1: cub + skin explain/exploss done"; touch /workspace/SMALL_SETS_DONE ) &
( wait_for ALL_DONE
  log "GPU0: imagenet dcbm ctrl";  GPU=0 bash run_controls.sh ctrl imagenet dcbm >> /workspace/logs/orchestrate2.log 2>&1
  log "GPU0: imagenet pcbm ctrl";  GPU=0 bash run_controls.sh ctrl imagenet pcbm >> /workspace/logs/orchestrate2.log 2>&1
  ( for fam in cfm lfcbm dcbm; do GPU=0 bash run_controls.sh explain imagenet $fam; GPU=0 bash run_controls.sh exploss imagenet $fam; done >> /workspace/logs/orchestrate2.log 2>&1 ) &
  ( for fam in salfcbm pcbm;    do GPU=1 bash run_controls.sh explain imagenet $fam; GPU=1 bash run_controls.sh exploss imagenet $fam; done >> /workspace/logs/orchestrate2.log 2>&1 ) &
  wait; log "imagenet explain/exploss done" ) &
wait
log "EXT DONE"; touch /workspace/EXT_DONE
