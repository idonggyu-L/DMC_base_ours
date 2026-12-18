"""Policy: keypoint features of the last config.HIST decisions + its own last HIST - 1 commands -> the command of this step. A plain MLP trained to imitate the demos (mean squared error). The same network and loss
are used for every method in the comparison; only the input features differ (class MLP, train). The Plateau stopping here is Ours only (baselines: fixed official counts).

  data   the demos passed through the deployed pipeline (stored images -> KP-D -> GDMC -> features) for the 8 training views, so the policy is
         trained on exactly the kind of errors it meets in closed loop
  train  stage 1 until the validation loss stops improving, then stage 2 until the return on the dev views stops improving
usage: python policy.py <task> <seed> data | train | finetune          (--true: true keypoints and camera, only to find the upper limit)"""
import argparse, json, os, subprocess, sys
import numpy as np, torch, torch.nn as nn
import config as C
from common import Demos, Log, Plateau, dev

HID, BATCH, LR, WD, WARM, EPOCH = 512, 256, 1e-3, 1e-4, 500, 1000     # EPOCH = iterations between checks


class MLP(nn.Module):
    def __init__(s, F, A):
        super().__init__(); s.F, s.A = F, A
        s.net = nn.Sequential(nn.Linear(F, HID), nn.LayerNorm(HID), nn.SiLU(), nn.Linear(HID, HID), nn.LayerNorm(HID), nn.SiLU(), nn.Linear(HID, HID), nn.SiLU(), nn.Linear(HID, A), nn.Tanh())
    def forward(s, x): return s.net(x)


# ------------------------------------------------------------------ data: the deployed pipeline on the demos' stored images
def tag(true): return "_true" if true else ""


@torch.no_grad()
def make_data(task, seed, true=False):
    """-> policy_data.npz: f (views, N, T, F) features, mean and scale. One scale per 3-D vector, so directions keep their geometry."""
    import wm
    out = C.run_dir(task, seed); log = Log(f"{out}/policy_data{tag(true)}.log"); D = Demos(task); n, T = D.A.shape[:2]; A = torch.tensor(D.A, device=dev); X = torch.tensor(D.X, device=dev); eye = torch.eye(3, device=dev)
    ftrue = torch.stack([wm.features(X[:, t], X[:, max(t - 1, 0)], X[:, 0], eye.expand(n, 3, 3)) for t in range(T)], 1)
    if true: F = ftrue[None].cpu().numpy()
    else:
        net = wm.load(task, seed); pr = np.load(f"{out}/detect.npz")["pr"]; F = []
        for i, v in enumerate(C.TRAIN_V):
            flt = wm.Filter(net, n, T); p = torch.tensor(pr[i], device=dev); f = torch.stack([flt.push(p[:, t], A[:, t - 1] if t else None) for t in range(T)], 1); F.append(f.cpu().numpy()); R = torch.tensor(C.cam_R(*C.VIEWS[v]), dtype=torch.float32, device=dev)
            e = (f - ftrue).view(n, T, -1, 3).norm(dim=-1) * 100 / D.s; k = D.K - 1; ang = torch.rad2deg(torch.arccos((((flt.R * R).sum((1, 2)) - 1) / 2).clamp(-1, 1)))
            log(f"  view {v:02d}: feature error (cm) position {e[..., :k].mean():.2f}, root change {e[..., k].mean():.2f}, relative change {e[..., k + 1:-1].mean():.2f}, root since start {e[..., -1].mean():.2f} | camera at the end: median {ang.median():.1f} deg, over 10 deg {100 * (ang > 10).float().mean():.0f} %")
        F = np.stack(F)
    tr = F[:, D.train].reshape(-1, F.shape[-1]); mean = tr.mean(0); sc = np.repeat(np.sqrt(tr.var(0).reshape(-1, 3).mean(1)) + 1e-6, 3); np.savez(f"{out}/policy_data{tag(true)}.npz", f=F.astype(np.float32), mean=mean, scale=sc); log(f"{task} seed {seed}: features {F.shape}")


def window(f, a, i, j, t):
    """policy input at decision t (B,) of feature sequence i (B,) and command sequence j (B,): features of t, t - 1, .., t - HIST + 1 (the first decision
    repeated before the start) and the executed commands of t - 1, .., t - HIST + 1 (zeros before the start).
    f (n, T, F) normalised features, a (m, T, A) executed commands -> (B, HIST F + (HIST - 1) A)"""
    k = torch.arange(C.HIST, device=f.device); ia = t[:, None] - 1 - k[:-1]
    return torch.cat([f[i[:, None], (t[:, None] - k).clamp(min=0)].flatten(1), (a[j[:, None], ia.clamp(min=0)] * (ia >= 0)[..., None]).flatten(1)], 1)


class Batches:
    """(input window, command label) of all views, demos and decisions"""
    def __init__(s, task, seed, split, true):
        z = np.load(f"{C.run_dir(task, seed)}/policy_data{tag(true)}.npz"); D = Demos(task); sel = D.train if split == "train" else D.val; s.mean, s.scale = z["mean"], z["scale"]
        s.f = torch.tensor((z["f"][:, sel] - s.mean) / s.scale, dtype=torch.float32, device=dev); s.a = torch.tensor(D.A[sel], dtype=torch.float32, device=dev); s.y = torch.tensor(D.Y[sel], dtype=torch.float32, device=dev); s.V, s.n, s.T = s.f.shape[:3]
        s.F = s.f.shape[-1] * C.HIST + s.a.shape[-1] * (C.HIST - 1)
    def get(s, B, g): r = lambda m: torch.randint(0, m, (B,), generator=g, device=dev); v, i, t = r(s.V), r(s.n), r(s.T); return window(s.f.flatten(0, 1), s.a, v * s.n + i, i, t), s.y[i, t]
    def loss(s, net):
        t = torch.arange(s.T, device=dev).repeat(s.n); i = torch.arange(s.n, device=dev).repeat_interleave(s.T)
        return float(np.mean([((net(window(s.f[v], s.a, i, i, t)) - s.y[i, t]) ** 2).mean().item() for v in range(s.V)]))


# ------------------------------------------------------------------ training
def save(path, net, opt, step, b, task, seed, **kw):
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, A=net.A, F=net.F, Fb=b.f.shape[-1], H=C.HIST, mean=b.mean, scale=b.scale, task=task, seed=seed, **kw), path)


def dev_return(task, seed, ck, true, workers):
    """closed-loop return on the dev views (rollout.py in its own processes)"""
    o = f"{ck[:-3]}_dev.json"; cmd = [sys.executable, f"{C.ROOT}/rollout.py", task, str(seed), "dev", "--ckpt", ck, "--out", o, "--workers", str(workers)] + (["--true"] if true else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not os.path.exists(o): raise RuntimeError(f"dev rollouts failed: {r.stdout[-800:]} {r.stderr[-1500:]}")
    m = json.load(open(o))["mean"]; os.remove(o); return m


def train(task, seed, stage, true=False, workers=2, cap=1000):
    """stage 1 -> policy_stage1.pt (best validation loss); stage 2 goes on from there -> policy_best.pt (best dev return) and policy_last.pt"""
    out = C.run_dir(task, seed); u = tag(true); log = Log(f"{out}/policy{u}_stage{stage}.log"); torch.manual_seed(seed); b, bv = Batches(task, seed, "train", true), Batches(task, seed, "val", true)
    net = MLP(b.F, b.y.shape[-1]).to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=WD); step = 0; g = torch.Generator(dev).manual_seed(seed + 100 * (stage - 1))
    log(f"policy {task} seed {seed} stage {stage}: {b.V} views x {b.n} demos x {b.T} steps, input {net.F} = {C.HIST} x {b.f.shape[-1]} features + {C.HIST - 1} x {b.a.shape[-1]} commands, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    if stage == 2:
        z = torch.load(f"{out}/policy{u}_stage1.pt", map_location=dev, weights_only=False); net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); step = z["step"]
        P = Plateau(rel=0.0, pat=3, minit=0, higher=True); r0 = dev_return(task, seed, f"{out}/policy{u}_stage1.pt", true, workers); P.update(step // EPOCH, r0, net); save(f"{out}/policy{u}_best.pt", net, opt, step, b, task, seed, dev=r0); log(f"stage 2 starts at epoch {step // EPOCH}: dev return {r0:.1f}")
    else: P = Plateau()
    first = step // EPOCH
    for ep in range(first + 1, first + cap + 1):
        net.train()
        for _ in range(EPOCH):
            step += 1
            for q in opt.param_groups: q["lr"] = LR * P.fac * min(1.0, step / WARM)
            f, y = b.get(BATCH, g); loss = ((net(f) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = bv.loss(net)
        if stage == 1:
            log(f"epoch {ep}: train {loss.item():.5f} {P.update(step, v, net)}")
            if P.best_it == step: save(f"{out}/policy{u}_stage1.part", net, opt, step, b, task, seed)
        else:
            log(f"epoch {ep}: train {loss.item():.5f} val {v:.5f}")
            if (ep - first) % 10 == 0:
                ck = f"{out}/policy{u}_ep{ep}.pt"; save(ck, net, opt, step, b, task, seed); r = dev_return(task, seed, ck, true, workers); m = P.update(ep, r, net); log(f"epoch {ep}: DEV return {r:.1f} | {m}")
                if P.best_it == ep: save(f"{out}/policy{u}_best.pt", net, opt, step, b, task, seed, dev=r)
                os.remove(ck)
        if P.stop: break
    if stage == 1: os.rename(f"{out}/policy{u}_stage1.part", f"{out}/policy{u}_stage1.pt")
    else: save(f"{out}/policy{u}_last.pt", net, opt, step, b, task, seed, hist=P.hist)
    log(f"stage {stage} finished at epoch {ep}, best at {P.best_it // (EPOCH if stage == 1 else 1)}")


class Policy:
    """deployed use, one object per batch of episodes: features of this decision (B, Fb) -> commands (B, A). It keeps the last HIST features and its own
    last HIST - 1 commands (the commands it gives are the ones executed), as window() builds them in training."""
    def __init__(s, path):
        z = torch.load(path, map_location=dev, weights_only=False); s.net = MLP(z["F"], z["A"]).to(dev); s.net.load_state_dict(z["net"]); s.net.eval(); s.m, s.s = [torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ("mean", "scale")]
        s.H, s.f, s.a = int(z["H"]), None, None
    @torch.no_grad()
    def act(s, f):
        f = (f - s.m) / s.s
        if s.f is None: s.f, s.a = f[:, None].repeat(1, s.H, 1), torch.zeros(len(f), s.H - 1, s.net.A, device=dev)
        else: s.f = torch.cat([f[:, None], s.f[:, :-1]], 1)
        u = s.net(torch.cat([s.f.flatten(1), s.a.flatten(1)], 1)); s.a = torch.cat([u[:, None], s.a[:, :-1]], 1); return u


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("task"); p.add_argument("seed", type=int); p.add_argument("mode", choices=["data", "train", "finetune"]); p.add_argument("--true", action="store_true"); p.add_argument("--workers", type=int, default=2); p.add_argument("--cap", type=int, default=1000); a = p.parse_args()
    d = {"data": f"policy_data{tag(a.true)}.npz", "train": f"policy{tag(a.true)}_stage1.pt", "finetune": f"policy{tag(a.true)}_last.pt"}[a.mode]
    if os.path.exists(f"{C.run_dir(a.task, a.seed)}/{d}"): print(d, "exists, nothing to do")
    elif a.mode == "data": make_data(a.task, a.seed, a.true)
    else: train(a.task, a.seed, 1 if a.mode == "train" else 2, a.true, a.workers, a.cap)
