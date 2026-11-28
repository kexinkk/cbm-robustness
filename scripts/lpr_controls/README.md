# Ch 7 LHR / CR control runs

The command lines behind the Ch 7 controls of `experiments/post_hoc_adaptation_xfamily/run_recovery_xfamily.py`
(flags `--extra-methods`, `--lpr-en`, `--lpr-l2`, `--lpr-val-frac`, `--fit-only-lpr`, `--save-adapters`). They cover the
own-recipe head refit, the clean-only refit, CR with identity pairs, the lambda sweep selected on held-out corrupted fit
rows, and the hold-out refits. In the code and the result files, `lpr` is the method the thesis calls LHR (linear head
retraining).

- `run_controls.sh` is the entry point (subcommands in its header: `ctrl`, `cub`, `skin`, `imagenet`, `sweep`, `final`,
  `explain`, `exploss`, `holdout`). Set `PY`, `LOG_DIR`, `DCBM_REPO` and `DCBM_CFM_FEATURES` if the defaults do not fit.
- `select_lambda.py` picks lambda per model from the sweep: the argmax of held-out corrupted validation accuracy,
  never a test number. It writes `recovery/<ds>/selected_lambda.json`. The selections used in the thesis are in
  those files.
- `summarize_controls.py` prints every `_ctrl` / `_final` result next to the production result of the same model.
