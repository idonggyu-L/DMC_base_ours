"""Shared parts of the four DMC baselines (VILA, ReViWo, KYC, CLASS), DMC_SETUP_1218.txt [1] / [5]  (written 2026-12-18).

  data      Frames: the 10 baseline views (TRAIN_V + DEV_V) x all demos (100 %), rgb uint8 + depth = common.prep_depth (scaled metric depth clipped at FAR,
            the same depth every network of this repo sees); host memory (or the GPU with BL_DATA_GPU=1)
  adapter   per method: (rgb in [0, 1], depth, view id) -> frame feature of FEAT = 64 dims (method encoder + Linear to 64, = robomimic VisualCore of the
            robosuite runs). The view id is only used by KYC (Plücker map of that camera, = KYC's privileged true pose)
  policy    the common plain MLP of policy.py on the features of the last HIST decisions (t, t - 1, .., clamped at 0) and the last HIST - 1 executed commands
            (zeros before the start) = policy.window; target = action_label, loss MSE. The encoder runs inside the loop (all HIST frames re-encoded every step,
            gradient to the encoder unless BL_HIST_GRAD=current); parameter groups keep each method's own learning rate (adapter.enc_groups), the MLP and the
            Linear-to-64 head use policy.LR; AdamW WD, batch BATCH (from policy.py)
  schedule  (12-18 user: baselines use their OFFICIAL fixed counts; the plateau / dev-return rule is for Ours only) ONE fixed-length stage = the robomimic
            stage 2 of the robosuite runs: POLICY_STEPS = 50,000 (encoder fine-tuned: VILA, KYC, CLASS = finetune config 50 epochs x 1000 steps) or 100,000
            (frozen encoder: ReViWo = frozen config 100 epochs x 1000 steps), warm-up WARM (500) + cosine to 0 (robomimic "cosine", num_cycles 0.5, stepped
            every update) on every group's own base lr -> policy_last.pt = FINAL weights (no dev selection, no best checkpoint). The MSE of a FIXED training
            sample (NMON windows) is logged every EPOCH steps; it selects nothing
  outputs   runs/<task>/s<seed>/<method>/ (Ours lives in runs/<task>/s<seed>/ itself)
  shared augmentation (12-18 final; user: same demos + the SAME augmentation for every method): shared_aug_dmc_1218 = Ours' KP-D augmentation (orbit 20 deg,
            shift, occluder at a visible KP-D label) on every image an encoder is trained on, in every training stage (pre-training and policy); one virtual
            camera per policy window (the HIST frames share it, reference = the current frame); monitoring / validation / dev and test rollouts see raw
            images. KYC gets the virtual camera's Plücker map (its true-pose input). Frames keeps the KP-D labels only to place the occluder. SHARED_AUG=0 =
            ablation only."""
import os, sys, json, time, math, importlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C                                     # first: it sets the torch.compile cache folders
import numpy as np, torch, torch.nn as nn
from common import Demos, Log, dev, load_view
from policy import MLP, BATCH, LR, WD, WARM, EPOCH
from baselines import shared_aug_dmc_1218 as SAD

VIEWS10 = tuple(C.TRAIN_V) + tuple(C.DEV_V)
FEAT = 64
NMON = 4096                                            # windows in the fixed monitoring sample (logged only, selects nothing)
METHODS = ("vila", "reviwo", "kyc", "class")
POLICY_STEPS = {"vila": 50_000, "kyc": 50_000, "class": 50_000, "reviwo": 100_000}     # = robomimic stage 2 of the robosuite runs (finetune 50 / frozen 100 epochs x 1000)
HIST_GRAD = os.environ.get("BL_HIST_GRAD", "all")     # all = the DMC_SETUP design; current = history frames encoded without gradient (speed option, report if used)
AMP = os.environ.get("BL_AMP", "0") == "1"            # bf16 autocast for the encoder (speed option, report if used)
SAON = os.environ.get("SHARED_AUG", "1") == "1"     # the shared augmentation (final design); 0 = ablation only


def bl_dir(task, seed, method):
    d = f"{C.run_dir(task, seed)}/{method}"; os.makedirs(d, exist_ok=True); return d


# ------------------------------------------------------------------ data
class Frames:
    """rgb (V, n, T + 1, 64, 64, 3) uint8 and depth (V, n, T + 1, 64, 64) float16 of the baseline views; executed commands A and targets Y (n, T, adim);
    KP-D labels kp (V, n, T + 1, K, 3), vis / inn (only to place the shared augmentation's occluder)"""
    def __init__(s, task, cap=None, views=VIEWS10, on_gpu=None):
        D = Demos(task); n = len(D.ids) if cap is None else min(int(cap), len(D.ids)); s.task, s.views, s.n, s.T = task, tuple(views), n, D.A.shape[1]
        on_gpu = os.environ.get("BL_DATA_GPU", "0") == "1" if on_gpu is None else on_gpu; s.dd = dev if on_gpu else torch.device("cpu"); s.rgb = s.dep = s.kp = None
        for vi, v in enumerate(views):
            r, d, k, vs, ins = load_view(task, v)        # whole file, then cut (h5py index lists are slow)
            r, d, k, vs, ins = r[:n], d[:n], k[:n], vs[:n], ins[:n]
            if s.rgb is None:
                s.rgb = torch.empty((len(views),) + r.shape, dtype=torch.uint8, device=s.dd); s.dep = torch.empty((len(views),) + d.shape, dtype=torch.float16, device=s.dd)
                s.kp = torch.empty((len(views),) + k.shape, dtype=torch.float32, device=s.dd); s.vis = torch.empty((len(views),) + vs.shape, dtype=torch.bool, device=s.dd); s.inn = torch.empty_like(s.vis)
            s.rgb[vi] = torch.from_numpy(r); s.dep[vi] = torch.from_numpy(d); s.kp[vi] = torch.from_numpy(k); s.vis[vi] = torch.from_numpy(vs); s.inn[vi] = torch.from_numpy(ins); del r, d, k, vs, ins
        s.A = torch.tensor(D.A[:n], dtype=torch.float32, device=dev); s.Y = torch.tensor(D.Y[:n], dtype=torch.float32, device=dev); s.adim = s.A.shape[-1]
        s.vid = torch.tensor(views, device=dev); s.ids = D.ids[:n]

    def get(s, vi, i, t):
        """view index (into s.views), demo, frame: long tensors of one shape -> rgb in [0, 1] (N, 3, 64, 64), depth (N, 1, 64, 64), view id (N,), on dev"""
        f = lambda x: x.reshape(-1).to(s.dd)
        r = s.rgb[f(vi), f(i), f(t)].to(dev, non_blocking=True); d = s.dep[f(vi), f(i), f(t)].to(dev, non_blocking=True)
        return r.permute(0, 3, 1, 2).float() / 255.0, d[:, None].float(), s.vid[vi.reshape(-1).to(dev)]

    def get_aug(s, vi, i, t, ref=0):
        """= get with the shared augmentation; vi, i, t (G, T): the T frames of a row share one virtual camera (reference frame ref) -> rgb in [0, 1] (G T, 3, 64, 64),
        depth (G T, 1, 64, 64), view id (G T,), cam (per group: R, zc, dx, dy)"""
        G, T = vi.shape; f = lambda x: x.reshape(-1).to(s.dd); a, b, c = f(vi), f(i), f(t); g = lambda x: x[a, b, c].to(dev, non_blocking=True).view((G, T) + tuple(x.shape[3:]))
        r2, d2, cam = SAD.augment(g(s.rgb), g(s.dep).float(), g(s.kp), g(s.inn), g(s.vis), ref=ref)
        return r2.reshape(G * T, C.N, C.N, 3).permute(0, 3, 1, 2) / 255.0, d2.reshape(G * T, 1, C.N, C.N), s.vid[vi.reshape(-1).to(dev)], cam


KH = torch.arange(C.HIST, device=dev)


def window(t):
    """decision t (B,) -> frame indices (B, HIST) = t, t - 1, .. clamped at 0; command indices (B, HIST - 1) = t - 1, .., t - HIST + 1 and their mask (>= 0) = policy.window"""
    ia = t[:, None] - 1 - KH[:-1]
    return (t[:, None] - KH).clamp(min=0), ia.clamp(min=0), ia >= 0


def commands(A, i, t):
    _, ia, m = window(t); return (A[i[:, None], ia] * m[..., None]).flatten(1)


# ------------------------------------------------------------------ adapters
class Adapter(nn.Module):
    """method encoder -> (N, FEAT). Subclasses set self.cfg (rebuild arguments) and implement encode(rgb01, dep, vid) and enc_groups()."""
    method = None
    uses_pose = False                                  # True: encode() takes cam= (the virtual camera of the shared augmentation)
    def enc_groups(s):
        """[dict(params=[...], lr=...)] for parameters that keep their own learning rate; every other trainable parameter goes with the MLP (policy.LR)"""
        return []
    def forward(s, rgb01, dep, vid, cam=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            z = s.encode(rgb01, dep, vid, cam=cam) if (cam is not None and s.uses_pose) else s.encode(rgb01, dep, vid)
        return z.float()


def make_adapter(method, task, rebuild=False, **cfg):
    """rebuild = True: the structure only (no pre-trained weights are read; a policy checkpoint's state dict follows)"""
    return importlib.import_module(f"baselines.{method}_1218").make(task, rebuild=rebuild, **cfg)


class Net(nn.Module):
    def __init__(s, ad, A):
        super().__init__(); s.ad, s.A = ad, A; s.mlp = MLP(C.HIST * FEAT + (C.HIST - 1) * A, A)

    def encode_window(s, fr, vi, i, t):
        """features of the HIST frames of each window -> (B, HIST * FEAT)"""
        ft, _, _ = window(t); B = len(t); V = vi[:, None].expand_as(ft); I = i[:, None].expand_as(ft)
        if SAON and s.training:   # one virtual camera per window (reference = the current frame, column 0)
            rgb, dep, vid, cam = fr.get_aug(V, I, ft, ref=0); cam = {k: v.repeat_interleave(C.HIST, 0) for k, v in cam.items()}
        else: (rgb, dep, vid), cam = fr.get(V, I, ft), None
        if HIST_GRAD == "current" and s.training:
            sel = lambda x, cur: x.view((B, C.HIST) + tuple(x.shape[1:]))[:, slice(0, 1) if cur else slice(1, None)].flatten(0, 1)
            cs = lambda cur: None if cam is None else {k: sel(v, cur) for k, v in cam.items()}
            z0 = s.ad(sel(rgb, 1), sel(dep, 1), sel(vid, 1), cam=cs(1))
            with torch.no_grad(): zh = s.ad(sel(rgb, 0), sel(dep, 0), sel(vid, 0), cam=cs(0))
            return torch.cat([z0.view(B, 1, FEAT), zh.view(B, C.HIST - 1, FEAT)], 1).flatten(1)
        return s.ad(rgb, dep, vid, cam=cam).view(B, C.HIST * FEAT)

    def forward(s, fr, vi, i, t):
        return s.mlp(torch.cat([s.encode_window(fr, vi, i, t), commands(fr.A, i, t)], 1))


def save(path, net, opt, step, task, seed, cap, **kw):
    z = dict(method=net.ad.method, task=task, seed=seed, cfg=net.ad.cfg, net=net.state_dict(), step=step, A=net.A, H=C.HIST, FEAT=FEAT, views=VIEWS10, cap=cap,
             hist_grad=HIST_GRAD, amp=AMP, shared_aug=SAON, **kw)
    if opt is not None: z["opt"] = opt.state_dict()
    torch.save(z, path + ".part"); os.replace(path + ".part", path)


def load_net(path):
    z = torch.load(path, map_location=dev, weights_only=False); net = Net(make_adapter(z["method"], z["task"], rebuild=True, **z["cfg"]), z["A"]).to(dev)
    net.load_state_dict(z["net"]); net.eval(); return net, z


# ------------------------------------------------------------------ training
def monitor_loss(net, fr, M):
    net.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(M[0]), 256):
            vi, i, t = (x[a:a + 256] for x in M); out.append(((net(fr, vi, i, t) - fr.Y[i, t]) ** 2).mean(1))
    net.train(); return float(torch.cat(out).mean())


def cosine_warm(it, warm, total):            # = robomimic torch_utils lr scheduler "cosine" (diffusers, num_cycles 0.5): LambdaLR factor of update `it` (from 0)
    if it < warm: return it / max(1, warm)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (it - warm) / max(1, total - warm))))


def train(method, task, seed, cfg, cap=None, max_steps=None):
    """one fixed-length stage (official robomimic stage-2 counts of the robosuite runs) -> policy_last.pt (final weights, nothing selected)"""
    out = bl_dir(task, seed, method); path = f"{out}/policy_last.pt"; assert max_steps is not None or not os.path.exists(path), f"exists: {path}"
    log = Log(f"{out}/policy.log"); torch.manual_seed(seed); np.random.seed(seed)
    total = POLICY_STEPS[method] if max_steps is None else int(max_steps); warm = WARM if max_steps is None else max(1, min(WARM, total // 10))
    every = EPOCH if max_steps is None else max(1, total // 3)
    fr = Frames(task, cap); log(f"{method} {task} seed {seed}: {len(fr.views)} views x {fr.n} demos x {fr.T} decisions, data on {fr.dd}, hist_grad {HIST_GRAD}, amp {AMP}, shared aug {SAON}; "
                                f"official fixed schedule {total} steps{' (SMOKE)' if max_steps is not None else ''}, warm-up {warm} + cosine to 0, final weights; monitor every {every} (log only)")
    ad = make_adapter(method, task, **cfg); net = Net(ad, fr.adim).to(dev); own = {id(p) for g in ad.enc_groups() for p in g["params"]}
    groups = [dict(params=[p for p in net.parameters() if p.requires_grad and id(p) not in own], lr=LR)] + [dict(params=list(g["params"]), lr=g["lr"]) for g in ad.enc_groups()]
    for g in groups: g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, LR, weight_decay=WD); g_ = torch.Generator(dev).manual_seed(seed)
    nt = sum(p.numel() for p in net.parameters() if p.requires_grad); nf = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    log(f"  adapter {ad.cfg} | groups " + ", ".join(f"{len(g['params'])} tensors lr {g['lr']:.0e}" for g in groups) + f" | trainable {nt / 1e6:.2f} M, frozen {nf / 1e6:.2f} M")
    gm = torch.Generator(dev).manual_seed(10_000 + seed); M = (torch.randint(0, len(fr.views), (NMON,), generator=gm, device=dev), torch.randint(0, fr.n, (NMON,), generator=gm, device=dev), torch.randint(0, fr.T, (NMON,), generator=gm, device=dev))
    t0, hist = time.time(), []; net.train()
    for step in range(1, total + 1):
        for g in opt.param_groups: g["lr"] = g["base_lr"] * cosine_warm(step - 1, warm, total)
        r = lambda m: torch.randint(0, m, (BATCH,), generator=g_, device=dev); vi, i, t = r(len(fr.views)), r(fr.n), r(fr.T)
        loss = ((net(fr, vi, i, t) - fr.Y[i, t]) ** 2).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if not torch.isfinite(loss): raise RuntimeError(f"loss not finite at step {step}")
        if step % every == 0 or step == total:
            v = monitor_loss(net, fr, M); hist.append((step, v))
            log(f"step {step}/{total}: train {loss.item():.5f} lr {opt.param_groups[0]['lr']:.3e} monitor {v:.5f} ({time.time() - t0:.0f} s)")
    save(path, net, None, total, task, seed, cap, steps_planned=total, warm=warm, monitor=hist[-1][1], hist=hist, smoke=max_steps is not None)
    log(f"saved {path}: final weights after {total} steps (monitor {hist[-1][1]:.5f}, {time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ deployed use
class BLPolicy:
    """one object per batch of episodes: (rgb in [0, 1], depth, view id) of this decision -> commands; keeps the last HIST features and its own last
    HIST - 1 commands exactly as window() builds them in training"""
    def __init__(s, path):
        s.net, z = load_net(path); s.H, s.f, s.a = int(z["H"]), None, None

    @torch.no_grad()
    def act(s, rgb01, dep, vid):
        f = s.net.ad(rgb01, dep, vid)
        if s.f is None: s.f, s.a = f[:, None].repeat(1, s.H, 1), torch.zeros(len(f), s.H - 1, s.net.A, device=dev)
        else: s.f = torch.cat([f[:, None], s.f[:, :-1]], 1)
        u = s.net.mlp(torch.cat([s.f.flatten(1), s.a.flatten(1)], 1)); s.a = torch.cat([u[:, None], s.a[:, :-1]], 1); return u
