#!/usr/bin/env bash
# Hold-out stage (author agreed 2026-11-22 21:45 CET): (A) small sets, all controls, 18 pairs x 12 splits on GPU 1 now
# (after SMALL_SETS_DONE); (B) ImageNet x 5, dense LPR at the selected lambda, after EXT_DONE on both GPUs.
# The ImageNet own-recipe hold-outs are NOT run (decision: only if the explain results make that head the headline).
X=/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily; cd $X; mkdir -p /workspace/logs
PY=/workspace/env/bin/python
log() { echo "[$(date '+%F %T')] $*" >> /workspace/logs/orchestrate3.log; }
wait_for() { until [[ -f /workspace/$1 ]]; do sleep 60; done; log "marker $1 present"; }
log "orchestrator3 started (pid $$)"
( wait_for SMALL_SETS_DONE
  for ds in cub skincon derm7pt; do for fam in lfcbm pcbm cfm salfcbm slcbm dcbm; do
    log "GPU1: holdout ctrl $ds $fam"; GPU=1 bash run_controls.sh holdout $ds $fam ctrl >> /workspace/logs/orchestrate3.log 2>&1
  done; done; log "small-set hold-outs done"; touch /workspace/HOLDOUT_SMALL_DONE ) &
( wait_for EXT_DONE
  l2() { $PY -c "import json;print(json.load(open('/workspace/logs/selected_lambda.json')).get('$1', 1e-4))"; }
  ( for fam in cfm lfcbm dcbm; do log "GPU0: holdout l2sel imagenet $fam l2=$(l2 $fam)"; GPU=0 bash run_controls.sh holdout imagenet $fam l2sel $(l2 $fam); done >> /workspace/logs/orchestrate3.log 2>&1 ) &
  ( for fam in salfcbm pcbm;    do log "GPU1: holdout l2sel imagenet $fam l2=$(l2 $fam)"; GPU=1 bash run_controls.sh holdout imagenet $fam l2sel $(l2 $fam); done >> /workspace/logs/orchestrate3.log 2>&1 ) &
  wait; log "imagenet hold-outs done"; touch /workspace/HOLDOUT_IMN_DONE ) &
wait; log "HOLDOUT DONE"; touch /workspace/HOLDOUT_DONE
