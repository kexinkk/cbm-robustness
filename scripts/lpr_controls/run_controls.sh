#!/usr/bin/env bash
# Ch 7 control runs on the Vast.ai instance (2026-11-22, v2 after the author's 20:50 decision).
# Every run is --tag'ged; production recovery/<ds>/<fam>.json files are never touched. Logs: /workspace/logs/<name>.log
#   bash run_controls.sh gate                      # G0: reproduce imagenet cfm b0/lpr (sev 3,5) within 0.001
#   bash run_controls.sh ctrl <ds> <fam>           # controls (full pool) + saved adapters, tag _ctrl
#   bash run_controls.sh cub | skin                # ctrl for every family of CUB / SkinCon + Derm7pt
#   bash run_controls.sh imagenet <fam>            # = ctrl imagenet <fam>, sev 3,5 unless SEVS set
#   bash run_controls.sh sweep <fam> [ds]          # lambda sweep (CR + LPR only), 20 % held-out corrupted slice
#   bash run_controls.sh final <fam> <l2> [ds]     # selected lambda, full pool, full grid, all controls, adapters saved
#   bash run_controls.sh explain <ds> <fam> [tag]  # --mode explain on the saved _ctrl (or <tag>) adapters
#   bash run_controls.sh exploss <ds> <fam> [tag]  # --mode exploss on the saved adapters
# GPU: env GPU=0|1 (default 0)
set -uo pipefail
export DCBM_REPO=/workspace/DCBM
export DCBM_CFM_FEATURES=/workspace/dcbm-robustness/data/cfm_features   # feature_family FEAT_ROOT (cluster-absolute default)
cd /workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily
PY=/workspace/env/bin/python; mkdir -p /workspace/logs
export CUDA_VISIBLE_DEVICES=${GPU:-0}
run() { local name=$1; shift; echo "[$(date +%T)] start $name (gpu $CUDA_VISIBLE_DEVICES)"
        local t0=$SECONDS; $PY run_recovery_xfamily.py "$@" > /workspace/logs/$name.log 2>&1 \
          && echo "[$(date +%T)] ok $name ($((SECONDS-t0)) s)" || echo "[$(date +%T)] FAILED $name ($((SECONDS-t0)) s)"; }
# --- own-recipe refit per (dataset, family): "lam,alpha" of CE + lam*(alpha*L1 + (1-alpha)/2*L2) ---
# LF-CBM / SALF-CBM / PCBM: GLM-SAGA elastic net of their genericity configs. DCBM: L1 (lambda_1 of the
# deployed data/checkpoints/<exp>/manifest.json; 1e-3 on Derm7pt). CFM / LP: dense L2 with lambda selected on
# held-out rows (= the sweep), SL-CBM: joint training -> no own-recipe refit for those three.
own_recipe() {  # $1 ds $2 fam -> echo "lam,alpha" or ""
  case $2 in
    lfcbm|salfcbm|pcbm) [[ $1 == imagenet ]] && echo 1e-4,0.99 || echo 2e-4,0.99 ;;
    dcbm) [[ $1 == derm7pt ]] && echo 1e-3,1.0 || echo 1e-4,1.0 ;;
    *) echo "" ;;
  esac
}
ctrl_flags() {  # $1 ds $2 fam
  local en; en=$(own_recipe "$1" "$2")
  if [[ -n $en ]]; then echo "--extra-methods lpr_clean,cr_id,lpr_en --lpr-en $en --save-adapters"
  else echo "--extra-methods lpr_clean,cr_id --save-adapters"; fi
}
sevs_for() { [[ $1 == imagenet ]] && echo "--eval-severities ${SEVS:-3,5}" || echo ""; }
case ${1:-} in
  gate)     run gate_imagenet_cfm --dataset imagenet --family cfm --tag _vast_gate --eval-severities 3,5 ;;
  ctrl)     run ctrl_$2_$3 --dataset $2 --family $3 --tag _ctrl $(ctrl_flags $2 $3) $(sevs_for $2) ;;
  cub)      for fam in lfcbm pcbm cfm salfcbm slcbm dcbm; do bash "$0" ctrl cub $fam; done ;;
  skin)     for ds in skincon derm7pt; do for fam in lfcbm pcbm cfm salfcbm slcbm dcbm; do bash "$0" ctrl $ds $fam; done; done ;;
  imagenet) bash "$0" ctrl imagenet $2 ;;
  sweep)    ds=${3:-imagenet}; for l2 in 1e-6 1e-5 1e-3 1e-2 1e-1; do
              run sweep_${ds}_$2_$l2 --dataset $ds --family $2 --tag _l2_$l2 --lpr-l2 $l2 --lpr-val-frac 0.2 --fit-only-lpr $(sevs_for $ds); done ;;
  final)    ds=${4:-imagenet}; run final_${ds}_$2 --dataset $ds --family $2 --tag _final_l2_$3 --lpr-l2 $3 $(ctrl_flags $ds $2) --eval-severities ${SEVS:-1,2,3,4,5} ;;
  explain)  tag=${4:-_ctrl}; run explain_$2_$3$tag --dataset $2 --family $3 --tag $tag --mode explain --adapters recovery/$2/adapters/$3$tag.pt ;;
  exploss)  tag=${4:-_ctrl}; run exploss_$2_$3$tag --dataset $2 --family $3 --tag $tag --mode exploss --adapters recovery/$2/adapters/$3$tag.pt ;;
  *) echo "usage: see header"; exit 1 ;;
esac
