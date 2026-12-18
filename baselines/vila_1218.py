"""VILA baseline for DMC: "Learning to Act Robustly with View-Invariant Latent Actions" (arXiv 2601.02994). = our robosuite RGB-D VILA (vila-code/vila_stage1,
configs/stage1_rgbd_1215) on the DMC data; model / loss code = baselines/third_party/vila (verbatim copies).
  stage 1a  LAPO (LAOMWithLabels): latent action 128, encoder (16, 32, 32) x 1 with 2 residual blocks, heads 1024, batch 16 instances x 8 of the 10 views
            (metric_learning_collate_fn: K views drawn without replacement, obs and future from the same view), future offset ~ U{1..10} decisions drawn once per
            batch (set_fixed_offset), instance decisions t in 0 .. T - 10 (DCSMVInMemoryDataset moments); action sequence = executed commands t .. t + offset - 1;
            loss = FDM MSE to the EMA target encoder + weighted InfoNCE (temperature 1.0, beta 0.05) + Gram alignment (1.0) (+ 0 x labelled); Augmenter on obs and
            future separately; Adam lr 1e-4, clip 1.0, bf16 autocast, EMA tau 0.01 every step. Data: all 1000 demos (DMC has no public config; robosuite used 200)
  stage 1b  latent BC Actor (encoder (16, 32, 32) x 32, 2 residual blocks): one frame (1 of the 10 views) -> lapo.label(frame t, frame t + 10) of the same
            view, MSE, batch 256, AdamW lr 5e-5, wd 0, bf16, no augmentation (BC config)
  schedule  both stages = the OFFICIAL fixed schedule (12-18 user: baselines use their official fixed counts; the plateau rule is for Ours only):
            100 epochs, warm-up 5 epochs, then linear decay to 0 (vila_stage1/scheduler.linear_annealing_with_warmup, stepped every update), FINAL weights.
            1 epoch = one pass over the moments (demo, t), t in 0 .. T - 10: LAPO ceil(moments / 16) (DataLoader without drop_last), BC floor(moments / 256)
            (drop_last). 1000 walker demos (T 200): LAPO 11938 x 100 = 1,193,800 steps, BC 746 x 100 = 74,600 steps. The loss on FIXED monitoring batches
            (LAPO without augmentation) is logged every 1000 steps; it selects nothing
  policy    Actor encoder + spatial mean + actor_mean (128) (= robosuite LAOMEncoderRGBD) fine-tuned with lr 1e-5 + Linear 128 -> 64 + the common MLP;
            input RGB in [-1, 1] (normalize_img), depth raw (common.prep_depth)
usage: python baselines/vila_1218.py lapo|bc <task> <seed> [max_steps]      -> runs/<task>/s<seed>/vila/lapo.pt, bc.pt"""
import os, sys, copy, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C
from baselines.bl_common_1218 import Adapter, FEAT, Frames, bl_dir, SAON
from baselines.third_party.vila.nn import LAOMWithLabels, Actor
from baselines.third_party.vila.augmentations import Augmenter
from baselines.third_party.vila.utils import compute_gram_loss, soft_update, get_optim_groups
from common import Log, dev

LAPO = dict(P=16, K=8, max_off=10, latent=128, act_head=1024, obs_head=1024, scale=1, res=2, lr=1e-4, temp=1.0, beta=0.05, gram=1.0, labeled=0.0, tau=0.01, clip=1.0)
BC = dict(B=256, off=10, scale=32, res=2, lr=5e-5, wd=0.0)
EPOCHS, WARM_EP, EVERY, NMONB, FT_LR = 100, 5, 1000, 20, 1e-5      # official: num_epochs 100, warmup_epochs 5 (configs/stage1_rgbd_1215, VILA defaults)


def lin_warm_decay(it, warm, total):          # = vila_stage1/scheduler._linear_decay_warmup: LambdaLR factor of update `it` (counted from 0)
    return it / warm if it < warm else 1.0 - (it - warm) / (total - warm)


def plan(moments, batch, drop_last, max_steps):
    """official steps: epoch = one pass over the moments; smoke (max_steps): the same schedule shape scaled to max_steps"""
    spe = moments // batch if drop_last else -(-moments // batch); total, warm = spe * EPOCHS, spe * WARM_EP
    if max_steps is not None: total = int(max_steps); warm = max(1, total * WARM_EP // EPOCHS)
    return spe, total, warm


def norm_img(rgb01, dep): return torch.cat([(rgb01 - 0.5) * 2.0, dep], 1)        # = normalize_img (RGB / 255 -> [-1, 1], depth raw)


def make_lapo(adim):
    return LAOMWithLabels(shape=(4, C.N, C.N), true_act_dim=adim, latent_act_dim=LAPO["latent"], act_head_dim=LAPO["act_head"], obs_head_dim=LAPO["obs_head"],
                          encoder_scale=LAPO["scale"], encoder_channels=(16, 32, 32), encoder_num_res_blocks=LAPO["res"], encoder_dropout=0.0, encoder_norm_out=True)


def make_actor():
    return Actor(shape=(4, C.N, C.N), num_actions=LAPO["latent"], encoder_scale=BC["scale"], encoder_channels=(16, 32, 32), encoder_num_res_blocks=BC["res"], dropout=0.0)


def pair_get(fr, vi, i, t0, t1, aug):
    """frames t0 and t1 of the same (view, demo): raw (fr.get) or with the shared augmentation, ONE virtual camera for the pair (reference = t0)"""
    if not aug: o, od, _ = fr.get(vi, i, t0); f, fd, _ = fr.get(vi, i, t1); return o, od, f, fd
    st = lambda a, b: torch.stack([a.reshape(-1), b.reshape(-1)], 1)
    r, d, _, _ = fr.get_aug(st(vi, vi), st(i, i), st(t0, t1), ref=0); r, d = r.view(-1, 2, 3, C.N, C.N), d.view(-1, 2, 1, C.N, C.N)
    return r[:, 0], d[:, 0], r[:, 1], d[:, 1]


def lapo_batch(fr, g, aug=False):
    P, K, mo = LAPO["P"], LAPO["K"], LAPO["max_off"]; off = int(torch.randint(1, mo + 1, (1,), generator=g, device=dev))
    i = torch.randint(0, fr.n, (P,), generator=g, device=dev); t = torch.randint(0, fr.T + 1 - mo, (P,), generator=g, device=dev)
    vi = torch.rand(P, len(fr.views), generator=g, device=dev).argsort(1)[:, :K]; I, Tt = i[:, None].expand(P, K), t[:, None].expand(P, K)
    o, od, f, fd = pair_get(fr, vi, I, Tt, Tt + off, aug)
    seq = fr.A[i[:, None], t[:, None] + torch.arange(off, device=dev)[None]].flatten(1).repeat_interleave(K, 0)      # executed commands t .. t + off - 1, per sample
    return norm_img(o, od), norm_img(f, fd), fr.A[i, t].repeat_interleave(K, 0), seq


def lapo_loss(lapo, target, obs, fut, act, seq, aug=None):
    if aug is not None: obs, fut = aug(obs), aug(fut)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        nxt, za, pa, _ = lapo(obs, fut, predict_true_act=True)
        with torch.no_grad(): tgt = target.encoder(fut).flatten(1)
        l0 = F.mse_loss(nxt, tgt.detach()); l1 = F.mse_loss(pa, act)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sim = torch.matmul(za, za.T) / LAPO["temp"]; sim.fill_diagonal_(-1e9); mx = torch.max(sim, dim=1, keepdim=True)[0]
        lse = torch.log(torch.sum(torch.exp(sim - mx), dim=1, keepdim=True)) + mx; logp = sim - lse
        with torch.no_grad(): w = F.softmax(-torch.cdist(seq, seq, p=2.0) ** 2 / LAPO["beta"], dim=1); w.fill_diagonal_(0)
        lc = -torch.sum(w * logp) / za.shape[0]; lg = compute_gram_loss(za, seq)
    return l0 + LAPO["labeled"] * l1 + 1.0 * lc + LAPO["gram"] * lg, dict(fdm=float(l0), con=float(lc), gram=float(lg))


def train_lapo(task, seed, max_steps=None, cap=None):
    out = bl_dir(task, seed, "vila"); path = f"{out}/lapo.pt"; assert max_steps is not None or not os.path.exists(path), path
    log = Log(f"{out}/lapo.log"); torch.manual_seed(seed); np.random.seed(seed); fr = Frames(task, cap); lapo = make_lapo(fr.adim).to(dev); target = copy.deepcopy(lapo)
    for p in target.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(params=get_optim_groups(lapo, 0.0), lr=LAPO["lr"]); aug = Augmenter(C.N); g = torch.Generator(dev).manual_seed(seed)
    gm = torch.Generator(dev).manual_seed(30_000 + seed); MON = [lapo_batch(fr, gm) for _ in range(NMONB)]
    spe, total, warm = plan(fr.n * (fr.T + 1 - LAPO["max_off"]), LAPO["P"], False, max_steps); every = EVERY if max_steps is None else max(1, max_steps // 3)
    log(f"VILA LAPO {task} seed {seed}: {fr.n} demos x {len(fr.views)} views, {LAPO}, {sum(p.numel() for p in lapo.parameters()) / 1e6:.2f} M parameters; official schedule "
        f"{EPOCHS} epochs x {spe} steps = {total} steps{' (SMOKE)' if max_steps is not None else ''}, warm-up {warm}, linear decay to 0, final weights; monitor {NMONB} batches every {every} (log only)")
    step, t0, hist = 0, time.time(), []
    while step < total:
        step += 1
        for q in opt.param_groups: q["lr"] = LAPO["lr"] * lin_warm_decay(step - 1, warm, total)
        loss, parts = lapo_loss(lapo, target, *lapo_batch(fr, g, aug=SAON), aug=aug); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(lapo.parameters(), max_norm=LAPO["clip"]); opt.step(); soft_update(target, lapo, tau=LAPO["tau"])
        if not math.isfinite(float(loss)): raise RuntimeError(f"loss not finite at step {step}")
        if step % every == 0 or step == total:
            with torch.no_grad(): m = float(np.mean([float(lapo_loss(lapo, target, *b)[0]) for b in MON]))
            hist.append((step, m)); log(f"step {step}/{total}: loss {float(loss):.4f} {parts} lr {opt.param_groups[0]['lr']:.3e} | monitor {m:.5f} ({time.time() - t0:.0f} s)")
    torch.save(dict(lapo=lapo.state_dict(), target=target.state_dict(), adim=fr.adim, cfg=LAPO, shared_aug=SAON, step=step, steps_planned=total, warm=warm, epochs=EPOCHS, monitor=hist[-1][1], hist=hist,
                    task=task, seed=seed, smoke=max_steps is not None), path + ".part"); os.replace(path + ".part", path)
    log(f"saved {path}: final weights after {step} of {total} steps (monitor {hist[-1][1]:.5f})"); return path


def bc_batch(fr, g, B, aug=False):
    i = torch.randint(0, fr.n, (B,), generator=g, device=dev); t = torch.randint(0, fr.T + 1 - BC["off"], (B,), generator=g, device=dev); vi = torch.randint(0, len(fr.views), (B,), generator=g, device=dev)
    o, od, f, fd = pair_get(fr, vi, i, t, t + BC["off"], aug); return norm_img(o, od), norm_img(f, fd)


def train_bc(task, seed, max_steps=None, cap=None):
    out = bl_dir(task, seed, "vila"); path = f"{out}/bc.pt"; assert max_steps is not None or not os.path.exists(path), path
    log = Log(f"{out}/bc.log"); torch.manual_seed(seed); np.random.seed(seed); fr = Frames(task, cap); z = torch.load(f"{out}/lapo.pt", map_location=dev, weights_only=False)
    lam = make_lapo(fr.adim).to(dev); lam.load_state_dict(z["lapo"]); lam.eval(); [p.requires_grad_(False) for p in lam.parameters()]
    actor = make_actor().to(dev); opt = torch.optim.AdamW(params=get_optim_groups(actor, BC["wd"]), lr=BC["lr"]); g = torch.Generator(dev).manual_seed(seed + 1)
    B = int(os.environ.get("SMOKE_BS", BC["B"])) if max_steps is not None else BC["B"]
    gm = torch.Generator(dev).manual_seed(40_000 + seed); MON = [bc_batch(fr, gm, B) for _ in range(NMONB)]; MONY = [lam.label(o, f) for o, f in MON]
    spe, total, warm = plan(fr.n * (fr.T + 1 - BC["off"]), B, True, max_steps); every = EVERY if max_steps is None else max(1, max_steps // 3)
    log(f"VILA latent BC {task} seed {seed}: {fr.n} demos x {len(fr.views)} views, {BC}, batch {B}, {sum(p.numel() for p in actor.parameters()) / 1e6:.1f} M parameters, LAPO step "
        f"{z['step']}; official schedule {EPOCHS} epochs x {spe} steps = {total} steps{' (SMOKE)' if max_steps is not None else ''}, warm-up {warm}, linear decay to 0, final weights; "
        f"monitor {NMONB} batches every {every} (log only)")
    step, t0, hist = 0, time.time(), []
    while step < total:
        step += 1
        for q in opt.param_groups: q["lr"] = BC["lr"] * lin_warm_decay(step - 1, warm, total)
        o, f = bc_batch(fr, g, B, aug=SAON); y = lam.label(o, f)
        with torch.autocast("cuda", dtype=torch.bfloat16): pred, _ = actor(o); loss = F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if not math.isfinite(float(loss)): raise RuntimeError(f"loss not finite at step {step}")
        if step % every == 0 or step == total:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): m = float(np.mean([float(F.mse_loss(actor(o)[0].float(), y)) for (o, _), y in zip(MON, MONY)]))
            hist.append((step, m)); log(f"step {step}/{total}: loss {float(loss):.5f} lr {opt.param_groups[0]['lr']:.3e} | monitor {m:.5f} ({time.time() - t0:.0f} s)")
    torch.save(dict(actor=actor.state_dict(), cfg=BC, shared_aug=SAON, step=step, steps_planned=total, warm=warm, epochs=EPOCHS, monitor=hist[-1][1], hist=hist, task=task, seed=seed,
                    smoke=max_steps is not None), path + ".part"); os.replace(path + ".part", path)
    log(f"saved {path}: final weights after {step} of {total} steps (monitor {hist[-1][1]:.5f})"); return path


class VILA(Adapter):
    method = "vila"
    def __init__(s, task, seed, rebuild=False):
        super().__init__(); s.cfg = dict(seed=seed); s.actor = make_actor(); s.head = nn.Linear(LAPO["latent"], FEAT)
        if not rebuild:
            p = f"{bl_dir(task, seed, 'vila')}/bc.pt"; z = torch.load(p, map_location="cpu", weights_only=False); s.actor.load_state_dict(z["actor"], strict=True)
            print(f"[vila] latent BC actor {p} (final weights, step {z['step']} of {z['steps_planned']}, monitor {z['monitor']:.5f})", flush=True)
    def enc_groups(s): return [dict(params=list(s.actor.parameters()), lr=FT_LR)]
    def encode(s, rgb01, dep, vid):                      # = robosuite LAOMEncoderRGBD: encoder -> spatial mean -> actor_mean
        x = s.actor.encoder(norm_img(rgb01, dep)); return s.head(s.actor.actor_mean(x.flatten(2).mean(-1)))


def make(task, rebuild=False, **cfg): return VILA(task, rebuild=rebuild, **cfg)


if __name__ == "__main__":
    ms = int(sys.argv[4]) if len(sys.argv) > 4 else None; cap = int(os.environ["BL_CAP"]) if os.environ.get("BL_CAP") else None
    assert (ms is None) == (cap is None), "BL_CAP and [max_steps] are for smoke runs only and go together (unset BL_CAP for real runs)"
    {"lapo": train_lapo, "bc": train_bc}[sys.argv[1]](sys.argv[2], int(sys.argv[3]), ms, cap)
