"""CLASS baseline for DMC: "CLASS: Contrastive Learning via Action Sequence Supervision for Robot Manipulation" (Lee et al., CoRL 2025). Ported from our robosuite
port (CLASS_robosuite_1218/port_1218: class_backbone_1218 + class_pretrain_1218, both checked against the CLASS code).
  encoder    ResNet18 ImageNet, BatchNorm -> GroupNorm (CLASS replace_bn_with_gn), conv1 widened to RGB-D (RGB weights copied, depth weights 0), SpatialSoftmax
             over the feature map (num_kp None -> one keypoint per channel, learnable temperature, noise 0.001 in training) -> 1024; input: RGB ImageNet-normalised,
             depth raw; training transform = RandomCrop 56 (one offset per batch, CLASS T.RandomCrop) + Gaussian RGB noise std 5 / 255, eval = CenterCrop 56
  pre-train  CLASS soft InfoNCE (pretrain_model_step), temperature 0.05, batch 160 samples (demo, decision) each with ONE random view of the 10 (CLASS "dynamic"
             cameras); positives weighted by the DTW distance (aeon dtw_distance: cumulative squared Euclidean) of the 16-decision EXECUTED-command windows
             (index clamped at the demo end), commands min-max normalised to [-1, 1] on the training data (SafeLimitsNormalizer); weight = max(0, 1 - F(d) / q) with
             F = the CDF of the pair distance estimated from 1,000,000 random pairs (CLASS sparse threshold) and q = 0.01; LARS lr 0.4 (encoder only),
             momentum 0.9, trust 0.001, weight decay 0 (CLASS stack_three config); OFFICIAL fixed schedule (12-18 user: baselines use their official fixed counts,
             the plateau rule is for Ours only) = the data-family rule of the robosuite port (class_pretrain_1218: 200 human PH demos -> square_ph config,
             1000 generated demos -> stack_three config; DMC = 1000 planner demos -> stack_three, user 12-18): q 0.01, 10 epochs, wd 0,
             steps = ceil(samples x 10 / 160) (1000 demos x 200 decisions -> 12,500), diffusers cosine with warm-up min(500, 5 epochs) stepped every update, FINAL weights. The same loss over
             20 FIXED monitoring batches (eval transforms) is logged every 1000 steps; it selects nothing
  policy     pre-trained encoder fine-tuned with lr 1e-5 (CLASS vision_lr) + Linear 1024 -> 64 + the common MLP
usage: python baselines/class_1218.py pretrain <task> <seed> [max_steps]      -> runs/<task>/s<seed>/class/pretrain.pt"""
import os, sys, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import torchvision.transforms as T
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C
from baselines.bl_common_1218 import Adapter, FEAT, Frames, bl_dir, SAON
from common import Log, dev

Q, BS, TEMP, HOR, NPAIR, VISION_LR, WDP, EPOCHS, EVERY, NMONB, FT_LR = 0.01, 160, 0.05, 16, 1_000_000, 0.4, 0.0, 10, 1000, 20, 1e-5    # q / wd / epochs = CLASS stack_three (1000-demo family)


def cosine_warm(it, warm, total):          # = diffusers get_cosine_schedule_with_warmup (num_cycles 0.5): LambdaLR factor of update `it` (counted from 0)
    if it < warm: return it / max(1, warm)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (it - warm) / max(1, total - warm))))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def replace_bn_with_gn(current_module):                 # = CLASS model/vision.py
    for name, child_module in list(current_module.named_children()):
        if isinstance(child_module, nn.BatchNorm2d):
            num_channels = child_module.num_features; num_groups = 16
            if num_channels % num_groups != 0:
                power_of_2 = 2 ** (num_groups.bit_length() - 1)
                while power_of_2 > 0 and num_channels % power_of_2 != 0: power_of_2 //= 2
                num_groups = max(1, power_of_2)
            setattr(current_module, name, nn.GroupNorm(num_groups=num_groups, num_channels=num_channels))
        elif len(list(child_module.children())) > 0: replace_bn_with_gn(child_module)
    return current_module


class SpatialSoftmaxCLASS(nn.Module):                     # = CLASS model/vision.py SpatialSoftmax (num_kp None, learnable temperature)
    def __init__(s, input_shape, temperature=1.0, noise_std=0.0):
        super().__init__(); s._c, s._h, s._w = input_shape; s.noise_std = noise_std; s.temperature = nn.Parameter(torch.ones(1) * temperature, requires_grad=True)
        px, py = np.meshgrid(np.linspace(-1., 1., s._w), np.linspace(-1., 1., s._h))
        s.register_buffer("pos_x", torch.from_numpy(px.reshape(1, s._h * s._w)).float()); s.register_buffer("pos_y", torch.from_numpy(py.reshape(1, s._h * s._w)).float())
    def forward(s, feature):
        a = F.softmax(feature.reshape(-1, s._h * s._w) / s.temperature, dim=-1)
        kp = torch.cat([torch.sum(s.pos_x * a, dim=1, keepdim=True), torch.sum(s.pos_y * a, dim=1, keepdim=True)], 1).reshape(-1, s._c * 2)
        return kp + torch.randn_like(kp) * s.noise_std if s.training else kp


class Encoder(nn.Module):
    def __init__(s, imagenet=True, crop=56, noise_std=0.001, rgb_noise=5.0 / 255.0):
        super().__init__()
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if imagenet else None)
        w = m.conv1.weight.data; c1 = nn.Conv2d(4, w.shape[0], kernel_size=m.conv1.kernel_size, stride=m.conv1.stride, padding=m.conv1.padding, bias=False)
        with torch.no_grad(): c1.weight.zero_(); c1.weight[:, :3] = w
        m.conv1 = c1; m = replace_bn_with_gn(m); trunk = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        with torch.no_grad(): fs = tuple(trunk(torch.zeros(1, 4, crop, crop)).shape[1:])
        s.enc = nn.Sequential(trunk, SpatialSoftmaxCLASS(fs, noise_std=noise_std)); s.out_dim = fs[0] * 2; s.fs = fs
        s.crop_train, s.crop_eval = T.RandomCrop(size=(crop, crop)), T.CenterCrop(size=(crop, crop)); s.rgb_noise = rgb_noise
        s.register_buffer("mean", MEAN.clone()); s.register_buffer("std", STD.clone())
    def forward(s, rgb01, dep):
        x = torch.cat([rgb01, dep], 1)
        if s.training: x = s.crop_train(x); rgb = (x[:, :3] + torch.randn_like(x[:, :3]) * s.rgb_noise).clamp(0.0, 1.0)
        else: x = s.crop_eval(x); rgb = x[:, :3]
        return s.enc(torch.cat([(rgb - s.mean) / s.std, x[:, 3:]], 1))


class CLASS(Adapter):
    method = "class"
    def __init__(s, task, seed, rebuild=False):
        super().__init__(); s.cfg = dict(seed=seed); s.encoder = Encoder(imagenet=not rebuild); s.head = nn.Linear(s.encoder.out_dim, FEAT)
        if not rebuild:
            p = f"{bl_dir(task, seed, 'class')}/pretrain.pt"; z = torch.load(p, map_location="cpu", weights_only=False); s.encoder.enc.load_state_dict(z["encoder"], strict=True)
            print(f"[class] pre-trained encoder {p} (final weights, step {z['step']} of {z['steps_planned']}, monitor {z['monitor']:.4f})", flush=True)
    def enc_groups(s): return [dict(params=list(s.encoder.parameters()), lr=FT_LR)]
    def encode(s, rgb01, dep, vid): return s.head(s.encoder(rgb01, dep))


def make(task, rebuild=False, **cfg): return CLASS(task, rebuild=rebuild, **cfg)


# ------------------------------------------------------------------ pre-training
class LARS(torch.optim.Optimizer):                       # = CLASS util/optim.py
    def __init__(s, params, lr=0, weight_decay=0, momentum=0.9, trust_coefficient=0.001):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, trust_coefficient=trust_coefficient))
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g['params']:
                dp = p.grad
                if dp is None: continue
                if p.ndim > 1:
                    dp = dp.add(p, alpha=g['weight_decay']); pn = torch.norm(p); un = torch.norm(dp); one = torch.ones_like(pn)
                    q = torch.where(pn > 0., torch.where(un > 0, (g['trust_coefficient'] * pn / un), one), one); dp = dp.mul(q)
                st = s.state[p]
                if 'mu' not in st: st['mu'] = torch.zeros_like(p)
                mu = st['mu']; mu.mul_(g['momentum']).add_(dp); p.add_(mu, alpha=-g['lr'])


def dtw(X, Y):
    """X, Y (P, T, D) -> (P,) = aeon 1.0.0 dtw_distance (cost[i+1, j+1] = |x_i - y_j|^2 + min of the three predecessors, full window, no square root)"""
    Cm = ((X[:, :, None, :] - Y[:, None, :, :]) ** 2).sum(-1); P, Tn, _ = Cm.shape; inf = torch.full((P,), float("inf"), device=X.device, dtype=Cm.dtype); prev = [torch.zeros_like(inf)] + [inf] * Tn
    for i in range(Tn):
        cur = [inf]
        for j in range(Tn): cur.append(Cm[:, i, j] + torch.minimum(torch.minimum(prev[j + 1], cur[j]), prev[j]))
        prev = cur
    return prev[Tn]


def class_loss(enc, rgb, dep, w):
    """CLASS pretrain_model_step: soft InfoNCE with weights w (B, B), zero diagonal; anchors without a positive are left out -> (loss, share of anchors with a positive)"""
    denom = w.sum(1); valid = denom > 1e-6
    if not valid.any(): return None, 0.0
    feats = F.normalize(enc(rgb, dep).flatten(start_dim=1), dim=1); sim = feats @ feats.T / TEMP; eye = torch.eye(len(w), device=w.device, dtype=torch.bool)
    with torch.no_grad(): lmax, _ = torch.max(sim.masked_fill(eye, -float("inf")), dim=1, keepdim=True)
    sc = sim - lmax; logp = sc - torch.logsumexp(sc.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
    return -((w[valid] * logp[valid]).sum(1) / denom[valid]).mean(), float(valid.float().mean())


def pretrain(task, seed, max_steps=None, cap=None):
    out = bl_dir(task, seed, "class"); path = f"{out}/pretrain.pt"; assert max_steps is not None or not os.path.exists(path), f"exists: {path}"
    log = Log(f"{out}/pretrain.log"); torch.manual_seed(seed); np.random.seed(seed); fr = Frames(task, cap); n, Tn = fr.n, fr.T
    t_ = torch.arange(Tn, device=dev); W = fr.A[:, (t_[:, None] + torch.arange(HOR, device=dev)[None]).clamp(max=Tn - 1)]          # (n, T, HOR, A): commands t .. t + 15, clamped at the end
    Wf = W.reshape(-1, HOR, fr.adim); mn, mx = Wf.reshape(-1, fr.adim).min(0).values, Wf.reshape(-1, fr.adim).max(0).values; const = mn == mx; mn = torch.where(const, mn - 0.1, mn); mx = torch.where(const, mx + 0.1, mx)
    Wn = 2 * (Wf - mn) / (mx - mn) - 1; N_ = len(Wn)                                                                                     # sample k = demo k // T, decision k % T
    g = torch.Generator(device="cpu").manual_seed(seed); S = []
    while sum(len(x) for x in S) < NPAIR:
        ij = torch.randint(0, N_, (2, 400_000), generator=g); ij = ij[:, ij[0] < ij[1]]
        S.append(torch.cat([dtw(Wn[ij[0, k:k + 100_000].to(dev)], Wn[ij[1, k:k + 100_000].to(dev)]) for k in range(0, ij.shape[1], 100_000)]).cpu())
    S = torch.cat(S)[:NPAIR].sort().values.to(dev); thr = float(S[int(Q * NPAIR) - 1])
    weight = lambda d: (1.0 - torch.searchsorted(S, d.contiguous(), right=True).float() / (Q * NPAIR)).clamp(min=0.0)
    iu = torch.triu_indices(BS, BS, 1, device=dev)
    def batch(gen, aug=False):   # aug: the shared augmentation, one virtual camera per image
        k = torch.randint(0, N_, (BS,), generator=gen, device=dev); vi = torch.randint(0, len(fr.views), (BS,), generator=gen, device=dev)
        rgb, dep = fr.get_aug(vi[:, None], (k // Tn)[:, None], (k % Tn)[:, None])[:2] if aug else fr.get(vi, k // Tn, k % Tn)[:2]
        with torch.no_grad():
            w = torch.zeros(BS, BS, device=dev); w[iu[0], iu[1]] = weight(dtw(Wn[k[iu[0]]], Wn[k[iu[1]]])); w = w + w.T; w[k[:, None] == k[None, :]] = 0.0
        return rgb, dep, w
    gm = torch.Generator(dev).manual_seed(20_000 + seed); MON = [batch(gm) for _ in range(NMONB)]
    enc = Encoder().to(dev).train(); opt = LARS([{"params": list(enc.parameters()), "lr": VISION_LR}], lr=0, weight_decay=WDP); gt = torch.Generator(dev).manual_seed(seed)
    total = int(math.ceil(N_ * EPOCHS / BS)); warm = min(500, int(total / EPOCHS * 5)); every = EVERY
    if max_steps is not None: total = int(max_steps); warm = max(1, min(warm, total // 10)); every = max(1, max_steps // 3)     # smoke: same shape, scaled
    log(f"CLASS pre-training {task} seed {seed}: {n} demos x {Tn} decisions = {N_} samples x {len(fr.views)} views, command dim {fr.adim}, q {Q} -> DTW threshold {thr:.4f} "
        f"(pair median {float(S[NPAIR // 2]):.3f}), batch {BS}, LARS lr {VISION_LR} wd {WDP}; official schedule {EPOCHS} epochs = {total} steps{' (SMOKE)' if max_steps is not None else ''}, "
        f"warm-up {warm} + cosine, final weights; monitor {NMONB} fixed batches every {every} (log only)")
    def monitor():
        enc.eval(); v = []
        with torch.no_grad():
            for rgb, dep, w in MON:
                l, _ = class_loss(enc, rgb, dep, w)
                if l is not None: v.append(float(l))
        enc.train(); return float(np.mean(v))
    step, skipped, t0, hist = 0, 0, time.time(), []
    while step < total:
        rgb, dep, w = batch(gt, aug=SAON)
        for q in opt.param_groups: q["lr"] = VISION_LR * cosine_warm(step, warm, total)          # = sch.step() after each update (robosuite port)
        opt.zero_grad(); loss, fv = class_loss(enc, rgb, dep, w)
        if loss is None: skipped += 1; continue
        loss.backward(); opt.step(); step += 1
        if not math.isfinite(float(loss)): raise RuntimeError(f"loss not finite at step {step}")
        if step % every == 0 or step == total:
            m = monitor(); hist.append((step, m))
            log(f"step {step}/{total}: loss {float(loss):.4f} anchors with a positive {fv:.2f} temp {float(enc.enc[1].temperature):.3f} skipped {skipped} lr {opt.param_groups[0]['lr']:.4f} | monitor {m:.4f} ({time.time() - t0:.0f} s)")
    torch.save(dict(encoder=enc.enc.state_dict(), task=task, seed=seed, shared_aug=SAON, step=step, steps_planned=total, warm=warm, epochs=EPOCHS, monitor=hist[-1][1], n=N_, q=Q, thr=thr,
                    act_min=mn.cpu().numpy(), act_max=mx.cpu().numpy(), hist=hist, skipped=skipped, smoke=max_steps is not None), path + ".part"); os.replace(path + ".part", path)
    log(f"saved {path}: final weights after {step} of {total} steps (monitor {hist[-1][1]:.4f}, {time.time() - t0:.0f} s)")
    return path


if __name__ == "__main__":
    ms = int(sys.argv[4]) if len(sys.argv) > 4 else None; cap = int(os.environ["BL_CAP"]) if os.environ.get("BL_CAP") else None
    assert (ms is None) == (cap is None), "BL_CAP and [max_steps] are for smoke runs only and go together (unset BL_CAP for real runs)"
    if sys.argv[1] == "pretrain": pretrain(sys.argv[2], int(sys.argv[3]), ms, cap)
