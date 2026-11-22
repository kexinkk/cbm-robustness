"""skincon DCBM: RQ1 propagation (50 cells) + RQ3 ReStd + bootstrap CIs (cache-only).
Logic: src/cbm/dcbm/skin_eval.py. Outputs -> dcbm/ (this dir).
"""
from cbm.dcbm.skin_eval import run

if __name__ == "__main__":
    run("skincon")
