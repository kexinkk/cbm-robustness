#!/usr/bin/env bash
# Download the released checkpoints from the GitHub releases of this repository and unpack them in
# place: data/checkpoints/<dataset>_baseline*/ for DCBM, experiments/<exp>/<model>/ for the other
# models (the directories registered in src/cbm/families.yaml).
#
#   bash scripts/download_checkpoints.sh                       # every set
#   bash scripts/download_checkpoints.sh imagenet cub           # a subset
#
# Sets: imagenet, cifar10, cub, skincon, derm7pt (DCBM / LF-CBM / PCBM per dataset), zs_lp (the CLIP
# zero-shot / linear-probe references on every dataset), cfm, slcbm, salfcbm (the CFM with its LAION-2B
# references, SL-CBM and SALF-CBM heads on every dataset). About 128 MB in all.
#
# Until a set is published its download fails with HTTP 404. Each archive is checked against its
# SHA-256 below; an empty entry skips the check with a warning.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="https://github.com/kexinkk/cbm-robustness/releases/download"
TAG=v1.0
SETS=(imagenet cifar10 cub skincon derm7pt zs_lp cfm slcbm salfcbm)
declare -A SHA=(
  [imagenet]=daa9810f5a38cf8ce212105cdbd489de247bd156e4d51e316e6715722fcca4a6
  [cifar10]=9a841dd386f0dafd674b3e2b876a73e1a42e0ad8da920102e046d7213df3170d
  [cub]=57b1860278fa99f5ea10c2cc4cc5a358bdc1cbc527d538931677ad30c6add40c
  [skincon]=7913871677a00adbabe1a7116d2c433a21dc1d980b67c2725919b3e04868a82b
  [derm7pt]=547053a974a1b224f0501ad8245a147a8eaf670daa6ff4c10dfeb5da8e0f1012
  [zs_lp]=9281c15039499527162d214a6a3acb08390200863a1752dcd1dddb5fc0841b1e
  [cfm]=935b27bd7c651a3e7dde526904e41a3c246df1fb771590ab9b71bded994830d2
  [slcbm]=7186b954e8d6f4c17b9a9fa1476f0f998466bc39cc7046dca96f84d4b2d50baf
  [salfcbm]=76a46007a0080403316a7ef7f59482c65173750098cb1f3155ddbc194ca140bb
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
