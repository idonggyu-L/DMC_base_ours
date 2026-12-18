"""Progress and final results of the baselines (= report.py for Ours): mean return per training seed over the views x evaluation seeds, then mean +- SD
over the training seeds.   usage: python baselines/report_bl_1218.py [methods ...]"""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import numpy as np
import config as C
from baselines.bl_common_1218 import METHODS

PRE = {"vila": ("lapo.pt", "bc.pt"), "reviwo": ("tokenizer.pt",), "class": ("pretrain.pt",), "kyc": ()}
LOGS = (("policy.log", "policy"), ("bc.log", "latent BC"), ("lapo.log", "LAPO"), ("tokenizer.log", "tokenizer"), ("pretrain.log", "pre-training"))


def status(d, m):
    if os.path.exists(f"{d}/policy_last.pt"): return "training done"
    for f, n in LOGS:
        if os.path.exists(f"{d}/{f}"):
            L = open(f"{d}/{f}").read().strip().splitlines(); return f"{n}: {L[-1].strip()[:150] if L else '(empty log)'}"
    return "not started"


def final(d, c, views):
    Z = [np.load(f)["ret"].mean() for v in views for e in C.FINAL_SEEDS for f in [f"{d}/final_{c}/ev{e}_v{v:02d}.npz"] if os.path.exists(f)]
    return (np.mean(Z) if Z else np.nan), len(Z)


for m in (sys.argv[1:] or METHODS):
    for task in C.TASKS:
        runs = sorted(d for d in glob.glob(f"{C.RUNS}/{task}/s*/{m}") if not d.split("/")[-2].startswith("s999"))     # s999 = smoke-test seed
        if not runs: continue
        print(f"\n== {m} {task}")
        for d in runs: print(f"  {d.split('/')[-2]}: {status(d, m)}")
        for c in ("last",):                                       # official fixed schedules: final weights only (12-18)
            full = {"seen": len(C.TRAIN_V) * len(C.FINAL_SEEDS), "unseen": len(C.UNSEEN_V) * len(C.FINAL_SEEDS)}
            r = {k: [final(d, c, v) for d in runs] for k, v in (("seen", C.TRAIN_V), ("unseen", C.UNSEEN_V))}
            if not any(n for x in r.values() for _, n in x): continue
            for k, x in r.items():
                a = np.array([v for v, n in x if n == full[k]]); part = [f"{d.split('/')[-2]} {n}/{full[k]} files" for d, (_, n) in zip(runs, x) if 0 < n < full[k]]
                print(f"  policy_{c} {k:6s}: " + (f"{a.mean():.1f} +- {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a.mean():.1f}" if len(a) else "-") + f" (n = {len(a)}: {', '.join(f'{v:.1f}' for v in a)})" + (f", unfinished: {', '.join(part)}" if part else ""))
