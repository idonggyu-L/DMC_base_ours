"""Smoke test of one DMC baseline adapter inside the common policy training (DMC_SETUP [5] criteria):
  data alignment (window frames / commands vs the stored demo), finite loss that falls, gradient only where intended (frozen = none), checkpoint reload gives the
  same output, the deployed BLPolicy history equals the training window (fed the demo's executed commands), dev rollout of 200 decisions from fixed starts.
usage: python baselines/smoke_bl_1218.py <method> <task> '<cfg json>' [steps] [rollout episodes]"""
import os, sys, json, time, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import config as C
import numpy as np, torch
from common import dev, Demos
import baselines.bl_common_1218 as B
method, task, cfg = sys.argv[1], sys.argv[2], json.loads(sys.argv[3] if len(sys.argv) > 3 else "{}"); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 30; neps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
torch.manual_seed(0); t0 = time.time(); fr = B.Frames(task, cap=12); print(f"[1] data: {len(fr.views)} views x {fr.n} demos, rgb {tuple(fr.rgb.shape)}, depth {tuple(fr.dep.shape)} range {float(fr.dep.float().min()):.3f}-{float(fr.dep.float().max()):.3f} ({time.time() - t0:.0f} s)")
D = Demos(task); i0, t0_ = 3, 5; ft, ia, m = B.window(torch.tensor([t0_], device=dev)); cm = B.commands(fr.A, torch.tensor([i0], device=dev), torch.tensor([t0_], device=dev)).view(C.HIST - 1, -1).cpu().numpy()
assert ft[0].tolist() == [5, 4, 3, 2, 1, 0, 0, 0] and np.allclose(cm[:5], D.A[i0, [4, 3, 2, 1, 0]]) and np.allclose(cm[5:], 0), (ft, cm)
assert np.allclose(fr.Y[i0, t0_].cpu().numpy(), D.Y[i0, t0_]) and fr.rgb.shape[2] == fr.T + 1; print("    window: frames t..t-7 clamped, commands t-1..t-7 zero before the start, target = action_label(t): OK")
ad = B.make_adapter(method, task, **cfg); net = B.Net(ad, fr.adim).to(dev); own = {id(p) for g in ad.enc_groups() for p in g["params"]}
groups = [dict(params=[p for p in net.parameters() if p.requires_grad and id(p) not in own], lr=B.LR)] + [dict(params=list(g["params"]), lr=g["lr"]) for g in ad.enc_groups()]
opt = torch.optim.AdamW(groups, B.LR, weight_decay=B.WD); frozen = [n for n, p in net.named_parameters() if not p.requires_grad]
print(f"[2] adapter {ad.cfg}: groups " + ", ".join(f"{len(g['params'])} tensors lr {g['lr']:.0e}" for g in groups) + f", frozen tensors {len(frozen)}")
g_ = torch.Generator(dev).manual_seed(1); L = []; tt = time.time(); BS = int(os.environ.get("SMOKE_BS", 32)); before = {n: p.detach().clone() for n, p in net.named_parameters()}
for s in range(steps):
    for g in opt.param_groups: g["lr"] = g.get("initial_lr", g["lr"])
    r = lambda k: torch.randint(0, k, (BS,), generator=g_, device=dev); vi, i, t = r(len(fr.views)), r(fr.n), r(fr.T)
    loss = ((net(fr, vi, i, t) - fr.Y[i, t]) ** 2).mean(); opt.zero_grad(set_to_none=True); loss.backward()
    if s == 0:
        ng = {n: (p.grad is not None and float(p.grad.abs().sum()) > 0) for n, p in net.named_parameters()}
        enc_tr = [n for n, p in net.named_parameters() if n.startswith("ad.") and p.requires_grad]; mlp = [n for n in ng if n.startswith("mlp.")]
        print(f"    gradient: MLP {sum(ng[n] for n in mlp)}/{len(mlp)} tensors, adapter trainable {sum(ng[n] for n in enc_tr)}/{len(enc_tr)}, frozen with gradient {sum(ng[n] for n in frozen)}/{len(frozen)}")
        assert not any(ng[n] for n in frozen)
    opt.step(); L.append(float(loss)); assert np.isfinite(L[-1])
moved = {n: float((p.detach() - before[n]).abs().max()) for n, p in net.named_parameters()}
print(f"[3] {steps} steps batch {BS}: loss {L[0]:.4f} -> {np.mean(L[-5:]):.4f} ({(time.time() - tt) / steps * 1000:.0f} ms / step); frozen moved {max([moved[n] for n in frozen] or [0]):.1e}, "
      f"own-lr groups moved {max([moved[n] for n, p in net.named_parameters() if id(p) in own] or [0]):.1e}")
out = B.bl_dir(task, 999, method); ck = f"{out}/smoke_policy.pt"; [os.remove(x) for x in (ck,) if os.path.exists(x)]
B.save(ck, net, None, steps, task, 999, 12); net.eval(); pi = B.BLPolicy(ck); vi = torch.zeros(4, dtype=torch.long, device=dev); ii = torch.arange(4, device=dev); err = 0.0
with torch.no_grad():
    y1 = net(fr, vi, ii, torch.full((4,), 7, device=dev)); y2 = pi.net(fr, vi, ii, torch.full((4,), 7, device=dev)); print(f"[4] reload: max |output difference| {float((y1 - y2).abs().max()):.2e}")
    for t in range(12):
        rgb, dep, vid = fr.get(vi, ii, torch.full((4,), t, device=dev)); u = pi.act(rgb, dep, vid); pi.a[:, 0] = fr.A[ii, t]   # feed the demo's executed command as "my last command"
        err = max(err, float((u - net(fr, vi, ii, torch.full((4,), t, device=dev))).abs().max()))
print(f"    deployed history vs training window over 12 decisions (demo commands fed back): max |difference| {err:.2e}")
tt = time.time(); env = dict(os.environ); r = subprocess.run([sys.executable, f"{HERE}/rollout_bl_1218.py", method, task, "999", "dev", "--ckpt", ck, "--views", "4", "--episodes", str(neps), "--workers", "1", "--out", f"{out}/smoke_dev.json"], capture_output=True, text=True, env=env)
print(f"[5] dev rollout view 04 x {neps} episodes x {C.T} decisions: exit {r.returncode} ({time.time() - tt:.0f} s) {r.stdout.strip()[-200:]} {r.stderr.strip()[-600:] if r.returncode else ''}")
