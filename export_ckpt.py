"""Copies what the final evaluation needs (kpd.pt, wm.pt, policy_best.pt, policy_last.pt, policy_stage1.pt without the optimizer) to another folder, to be sent to the
evaluation server: about 10 MB per task and seed.   usage: python export_ckpt.py <output folder>"""
import glob, os, sys
import torch
import config as C

out = sys.argv[1]
for d in sorted(glob.glob(f"{C.RUNS}/*/s*")):
    o = f"{out}/{os.path.relpath(d, C.RUNS)}"; files = [f for f in ("kpd.pt", "wm.pt", "policy_best.pt", "policy_last.pt", "policy_stage1.pt") if os.path.exists(f"{d}/{f}")]
    if len(files) < 5: print(f"{d}: training not finished, skipped"); continue
    os.makedirs(o, exist_ok=True)
    for f in files:
        z = torch.load(f"{d}/{f}", map_location="cpu", weights_only=False); torch.save({k: v for k, v in z.items() if k != "opt"}, f"{o}/{f}")
    print(f"{o}: {sum(os.path.getsize(f'{o}/{f}') for f in files) / 1e6:.0f} MB")
