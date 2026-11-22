"""CFM / LAION-CLIP shared feature pass (see experiments/cfm_features/config.yaml).

plan.py   — stdlib/numpy/yaml only; imported by both envs.
pixels.py — project env: exact corrupted/clean uint8 pixels.
model.py  — the CFM env: CFM stack + LAION global-embedding hook.
"""
