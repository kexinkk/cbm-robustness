# Ch 7 LPR / CR control runs (2026-11-22)

Queue scripts used for the control experiments behind `run_recovery_xfamily.py`'s `--extra-methods`,
`--lpr-l2`, `--lpr-val-frac`, `--save-adapters` flags (own-recipe head refit, clean-only refit, CR with
identity pairs, lambda sweep selected on held-out corrupted fit rows). Paths (`/workspace/...`) are those
of the rented 2x A100 instance the runs were made on; adapt `cd`, `PY`, `DCBM_REPO`, `DCBM_CFM_FEATURES`.
`run_controls.sh` is the entry point (see its header); `orchestrate*.sh` chain the queues behind data
sentinels; `select_lambda.py` picks lambda per family from the sweep; `gate_check.py` verifies that the
production numbers reproduce; `summarize_controls.py` prints every `_ctrl` / `_final` file next to production.
