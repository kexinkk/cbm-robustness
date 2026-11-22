#!/bin/bash
# Parts 1 + 2 of the Derm7pt mask re-audit (CPU): mask variants + proxy, then the contact sheets.
set -euo pipefail
python experiments/derm7pt_mask_reaudit/build_mask_variants.py
python experiments/derm7pt_mask_reaudit/contact_sheets.py
