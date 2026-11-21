#!/usr/bin/env bash
# Download the released checkpoints from the GitHub releases and unpack them in place
# (data/checkpoints/<dataset>_baseline/ for DCBM, experiments/<exp>/model*/ for the others).
#
#   bash scripts/download_checkpoints.sh                       # everything
#   bash scripts/download_checkpoints.sh imagenet cub           # a subset
#
# Sets: imagenet, cifar10 (release v1.0); cub, zs_lp_imagenet (release v1.1, the
# later additions: CUB DCBM / LF-CBM / PCBM and the ImageNet zero-shot and
# linear-probe reference heads).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="https://github.com/kexinkk/cbm-in-the-wild/releases/download"
declare -A TAG=(
  [imagenet]=v1.0
  [cifar10]=v1.0
  [cub]=v1.1
  [zs_lp_imagenet]=v1.1
)
declare -A SHA=(
  [imagenet]=19aa20849c4b90fcb09db9e2007ee9ed7ba0d8b6021f1cee30e3b94dae8006db
  [cifar10]=955eec0baa3904c9176c75a9d9e0de5148d6ccec1e8f1f1724401c71422dd10b
  [cub]=235f445d52f4fe7015e60222f45fbb77a8835ecf572809a2dde617b06488d543
  [zs_lp_imagenet]=ed473a60d8904050441bf2f9603c47f278b3313d9b90cd9d9a60000e329cb40a
)
for ds in "${@:-imagenet cifar10 cub zs_lp_imagenet}"; do
  for d in $ds; do
    f="checkpoints_${d}.tar.gz"
    curl -fL -o "$f" "${BASE}/${TAG[$d]}/${f}"
    echo "${SHA[$d]}  $f" | sha256sum -c -
    tar xzf "$f" && rm "$f"
  done
done
