#!/usr/bin/env bash
# Download the released checkpoints from the GitHub releases of this repository and unpack them in
# place: data/checkpoints/<dataset>_baseline*/ for DCBM, experiments/<exp>/<model>/ for the other
# models (the directories registered in src/cbm/families.yaml).
#
#   bash scripts/download_checkpoints.sh                       # every set
#   bash scripts/download_checkpoints.sh imagenet cub           # a subset
#
# Sets: imagenet, cifar10, cub, zs_lp_imagenet (DCBM / LF-CBM / PCBM and the zero-shot / linear-probe
# references), skincon, derm7pt (the skin-set models), cfm, slcbm, salfcbm (the CFM, SL-CBM and
# SALF-CBM heads on every dataset).
#
# The release assets follow; until a set is published its download fails with HTTP 404. The SHA-256
# of each archive is filled in when it is published; an empty entry skips the check with a warning.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="https://github.com/kexinkk/cbm-robustness/releases/download"
TAG=v1.0
SETS=(imagenet cifar10 cub zs_lp_imagenet skincon derm7pt cfm slcbm salfcbm)
declare -A SHA=(
  [imagenet]=""
  [cifar10]=""
  [cub]=""
  [zs_lp_imagenet]=""
  [skincon]=""
  [derm7pt]=""
  [cfm]=""
  [slcbm]=""
  [salfcbm]=""
)
for d in "${@:-${SETS[@]}}"; do
  [[ -v SHA[$d] ]] || { echo "unknown set: $d (choose from ${SETS[*]})" >&2; exit 1; }
  f="checkpoints_${d}.tar.gz"
  curl -fL -o "$f" "${BASE}/${TAG}/${f}"
  if [ -n "${SHA[$d]}" ]; then
    echo "${SHA[$d]}  $f" | sha256sum -c -
  else
    echo "warning: no SHA-256 recorded for $f yet, integrity not checked" >&2
  fi
  tar xzf "$f" && rm "$f"
done
