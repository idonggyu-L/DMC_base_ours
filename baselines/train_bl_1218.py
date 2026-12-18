"""Command line of the common baseline policy training (bl_common_1218.train, DMC_SETUP_1218.txt [5]).
usage: python baselines/train_bl_1218.py <vila|reviwo|kyc|class> <task> <seed> [--max-steps N (smoke only)]
  one fixed-length stage (official counts, 12-18) -> runs/<task>/s<seed>/<method>/policy_last.pt (final weights); BL_CAP = number of demos (smoke only)
  adapter configuration: vila / reviwo / class = {"seed": seed} = the method's pre-trained encoder of the
  same training seed; kyc = {"variant": $KYC_VARIANT} (early | late, must be set explicitly)"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from baselines.bl_common_1218 import train, METHODS

p = argparse.ArgumentParser(); p.add_argument("method", choices=METHODS); p.add_argument("task"); p.add_argument("seed", type=int)
p.add_argument("--max-steps", type=int, default=None); a = p.parse_args(); cap = int(os.environ["BL_CAP"]) if os.environ.get("BL_CAP") else None
assert (a.max_steps is None) == (cap is None), "--max-steps and BL_CAP are for smoke runs only and go together"
if a.method == "kyc":
    v = os.environ.get("KYC_VARIANT"); assert v in ("early", "late"), "set KYC_VARIANT=early or late (DMC_SETUP_1218.txt [5])"; cfg = dict(variant=v)
else: cfg = dict(seed=a.seed)
train(a.method, a.task, a.seed, cfg, cap=cap, max_steps=a.max_steps)
