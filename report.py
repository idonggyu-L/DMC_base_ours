"""Progress and results of everything in runs/.   usage: python report.py
Final results: mean return per training seed, then mean +- SD over the training seeds."""
import glob, json, os, re
import h5py, numpy as np
import config as C


def status(d):
    if os.path.exists(f"{d}/policy_last.pt"): return "training done"
    for f, n in (("policy_stage2.log", "policy stage 2"), ("policy_stage1.log", "policy stage 1"), ("policy_data.log", "policy data"), ("wm.log", "world model"), ("detect.log", "fusion"), ("kpd.log", "KP-D")):
        if os.path.exists(f"{d}/{f}"): return f"{n}: {open(f'{d}/{f}').read().strip().splitlines()[-1].strip()[:150]}"
    return "not started"


def final(d, c, views):
    """-> mean return over the views x evaluation seeds, number of files"""
    Z = [np.load(f)["ret"].mean() for v in views for e in C.FINAL_SEEDS for f in [f"{d}/final_{c}/ev{e}_v{v:02d}.npz"] if os.path.exists(f)]
    return (np.mean(Z) if Z else np.nan), len(Z)


for task in C.TASKS:
    f = f"{C.DATA}/{task}/demos.hdf5"; print(f"\n== {task}" + (f" (demos: {h5py.File(f)['reward'][()].sum(1).mean():.0f} in {C.T} steps)" if os.path.exists(f) else " (no demos yet)"))
    runs = sorted(glob.glob(f"{C.RUNS}/{task}/s*"))
    for d in runs: print(f"  {os.path.basename(d)}: {status(d)}")
    for c in ("best", "last", "stage1"):                     # stage1 = no dev rollout involved (= robosuite "last"), 12-18
        r = {k: [final(d, c, v) for d in runs] for k, v in (("seen", C.TRAIN_V), ("unseen", C.UNSEEN_V))}; full = {"seen": 24, "unseen": 45}
        if not any(n for x in r.values() for _, n in x): continue
        for k, x in r.items():
            m = np.array([a for a, n in x if n == full[k]]); part = [f"{os.path.basename(d)} {n}/{full[k]} files" for d, (_, n) in zip(runs, x) if 0 < n < full[k]]
            print(f"  policy_{c} {k:6s}: " + (f"{m.mean():.1f} +- {m.std(ddof=1):.1f}" if len(m) > 1 else f"{m.mean():.1f}" if len(m) else "-") + f" (n = {len(m)}: {', '.join(f'{a:.1f}' for a in m)})" + (f", unfinished: {', '.join(part)}" if part else ""))
