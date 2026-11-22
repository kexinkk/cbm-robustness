"""CBM failure analysis under corruption: output-robustness metrics and the
oracle-probe failure decomposition.

Added 2026-10-03 for the (RQ1: how badly does each CBM fail, and
where in the pipeline). Family-generic: every family enters through its
`<family>.core` API (load_artifacts / raw_acts_from_emb / std_acts_from_emb /
logits_from_std), resolved from the xfamily recovery config so this analysis
and the recovery runs read the same deployed models.
"""
