"""KP-D: keypoint detector. One RGB-D image -> for every keypoint u, v, log depth, depth uncertainty, p(in image), p(visible).
Trained on the 8 training views only; hidden points are trained too (weight 0.5), so the detector always reports every point.

usage: python kpd.py <task> <seed> [max iterations]"""
import os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import config as C
from common import Demos, Log, Plateau, dev, load_view

N, F_PX, C0 = C.N, C.F_PX, C.C0
SHIFT, BIGS, PBIG, PERASE, EBOX, RWIN = 6, 26, 0.2, 0.2, 7, 8     # image shift (px), large shift and its probability, occluder box probability and half size, readout window
DSC, HIDW, ORBIT = 5.0, 0.5, 20.0                                  # depth input scale, weight of hidden points, virtual camera orbit (max degrees)
BATCH, LR, WARM = 192, 3e-4, 300
GV, GU = [g.reshape(-1).float().to(dev) for g in torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")]


# ------------------------------------------------------------------ network
def blk(i, o, s=1): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1), nn.ReLU())
def up(x): return Fn.interpolate(x, scale_factor=2)


def readout(lg):
    """softmax of the heatmap inside a window around its maximum -> (u, v), pixel weights"""
    i = lg.argmax(-1); m = ((GU - GU[i][..., None]).abs() <= RWIN) & ((GV - GV[i][..., None]).abs() <= RWIN)
    p = torch.softmax(lg.masked_fill(~m, -1e9), -1)
    return torch.stack([(p * GU).sum(-1), (p * GV).sum(-1)], -1), p


class KPD(nn.Module):
    def __init__(s, K):
        super().__init__(); s.K = K
        s.c1, s.c2, s.c3 = blk(4, 32), blk(32, 64, 2), blk(64, 128, 2)
        s.u2 = nn.Sequential(nn.Conv2d(192, 64, 3, 1, 1), nn.ReLU()); s.u1 = nn.Sequential(nn.Conv2d(96, 32, 3, 1, 1), nn.ReLU())
        s.hm, s.dz = nn.Conv2d(32, K, 1), nn.Conv2d(32, 2 * K, 1)
        s.pm = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 2 * K, 1))

    def forward(s, x):
        """-> heatmap logits, depth residual, depth log-variance (B, K, pixels), logits of in-image and visible (B, K)"""
        a = s.c1(x); b = s.c2(a); c = s.c3(b)
        y = s.u1(torch.cat([up(s.u2(torch.cat([up(c), b], 1))), a], 1))
        lg, dz, pm = s.hm(y).flatten(2), s.dz(y).flatten(2), s.pm(y).flatten(2); pd = readout(lg)[1].detach()
        return lg, dz[:, :s.K], dz[:, s.K:].clamp(-12, 2), (pd * pm[:, :s.K]).sum(-1), (pd * pm[:, s.K:]).sum(-1)


def net_input(rgb, depth):
    """rgb uint8 (B, 64, 64, 3), depth (B, 64, 64) as common.prep_depth -> input (B, 4, 64, 64), log depth"""
    ld = depth.float().clamp(min=0.05).log(); med = ld.flatten(1).median(-1).values[:, None, None]
    return torch.cat([rgb.permute(0, 3, 1, 2).float() / 255, ((ld - med) * DSC)[:, None]], 1), ld


@torch.no_grad()
def predict(net, rgb, depth):
    """-> (B, K, 6): u, v, log z, its standard deviation, p(in image), p(visible)"""
    x, ld = net_input(rgb, depth); lg, r, lv, pin, pv = net(x); uv, p = readout(lg); lz = (p * (ld.flatten(1)[:, None] + r)).sum(-1)
    return torch.cat([uv, lz[..., None], ((p * lv).sum(-1, keepdim=True) / 2).exp(), torch.sigmoid(pin)[..., None], torch.sigmoid(pv)[..., None]], -1)


def cam_points(pr):
    """detector output -> camera-frame points (x right, y up, z backwards); torch or numpy"""
    z = pr[..., 2].exp() if torch.is_tensor(pr) else np.exp(pr[..., 2]); st = torch.stack if torch.is_tensor(pr) else np.stack
    return st([(pr[..., 0] - C0) * z / F_PX, (C0 - pr[..., 1]) * z / F_PX, -z], -1)


# ------------------------------------------------------------------ augmentation
def finite(uv): return torch.nan_to_num(uv, nan=-1e3).clamp(-1e3, 1e3)
def in_image(uv): return ((uv >= -0.5) & (uv <= N - 0.5)).all(-1)


def orbit(rgb, dep, kp, inn, vis):
    """A new viewing direction made from the training image itself: every pixel is lifted to 3D with its depth, the scene is turned by up to ORBIT
    degrees about the robot (= the camera moves on a sphere around it), and the points are drawn again with a z-buffer. Pixels at the far clip are
    background at infinity: they only turn. Small gaps are filled from their neighbours, large ones become background."""
    B, NN = rgb.shape[0], N * N
    ax = torch.randn(B, 3, device=dev); ax = ax / ax.norm(dim=-1, keepdim=True); th = torch.deg2rad(torch.rand(B, device=dev) * ORBIT)
    Kx = torch.zeros(B, 3, 3, device=dev); Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]; Kx = Kx - Kx.transpose(1, 2)
    R = torch.eye(3, device=dev)[None] + torch.sin(th)[:, None, None] * Kx + (1 - torch.cos(th))[:, None, None] * Kx @ Kx
    z = dep.float().clamp(min=0.05).flatten(1); far = z >= C.FAR * 0.999; ray = torch.stack([(GU - C0) / F_PX, (C0 - GV) / F_PX, -torch.ones_like(GU)], -1)[None]
    c = torch.zeros(B, 1, 3, device=dev); c[:, 0, 2] = -kp[:, 0, 2]                                  # pivot: on the optical axis at the robot's depth
    P = torch.where(far[..., None], torch.einsum("bij,bpj->bpi", R, ray.expand(B, -1, -1)), torch.einsum("bij,bpj->bpi", R, ray * z[..., None] - c) + c)
    z2 = -P[..., 2]; ok = z2 > 0.05; u2 = torch.round(C0 + F_PX * P[..., 0] / z2.clamp(min=0.05)); v2 = torch.round(C0 - F_PX * P[..., 1] / z2.clamp(min=0.05))
    z2 = torch.where(far, torch.full_like(z2, C.FAR), z2.clamp(max=C.FAR)); ok = ok & (u2 >= 0) & (u2 < N) & (v2 >= 0) & (v2 < N)
    idx = torch.where(ok, v2 * N + u2, torch.full_like(u2, NN)).long()
    zb = torch.full((B, NN + 1), 1e9, device=dev); zb.scatter_reduce_(1, idx, torch.where(ok, z2, torch.full_like(z2, 1e9)), reduce="amin", include_self=True)
    win = ok & (z2 <= zb.gather(1, idx) + 1e-6); iw = torch.where(win, idx, torch.full_like(idx, NN))
    col = torch.zeros(B, NN + 1, 3, device=dev); col.scatter_(1, iw[..., None].expand(-1, -1, 3), rgb.float().flatten(1, 2))
    have = torch.zeros(B, NN + 1, device=dev); have.scatter_(1, iw, 1.0); have = have[:, :NN].view(B, 1, N, N)
    zz = torch.where(have > 0, zb[:, :NN].view(B, 1, N, N), torch.full_like(have, 1e9)); nb = Fn.unfold(zz, 3, padding=1).view(B, 9, N, N)
    closer = ((nb < zz - 0.03) & (nb < 1e8)).sum(1, keepdim=True); have = torch.where((have > 0) & (closer >= 7), torch.zeros_like(have), have)   # background seen through a gap of a front surface
    img = torch.cat([col[:, :NN].view(B, N, N, 3).permute(0, 3, 1, 2), zz.clamp(max=1e8)], 1) * have; k3 = torch.ones(4, 1, 3, 3, device=dev)
    for _ in range(4):
        n_ = Fn.conv2d(have, k3[:1], padding=1); fill = (have == 0) & (n_ >= 5); img = torch.where(fill, Fn.conv2d(img, k3, padding=1, groups=4) / n_.clamp(min=1), img); have = torch.where(fill, torch.ones_like(have), have)
    src, bg = rgb.permute(0, 3, 1, 2).float(), far.view(B, 1, N, N); w = bg.float(); mean_bg = torch.where(w.sum((2, 3), keepdim=True) > 0, (src * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp(min=1), src.flatten(2).median(-1).values[..., None, None])
    rgb2 = torch.where(have > 0, img[:, :3], torch.where(bg, src, mean_bg)).permute(0, 2, 3, 1); dep2 = torch.where(have > 0, img[:, 3:], torch.full_like(have, C.FAR))[:, 0]
    q = torch.stack([(kp[..., 0] - C0) * kp[..., 2] / F_PX, (C0 - kp[..., 1]) * kp[..., 2] / F_PX, -kp[..., 2]], -1); q2 = torch.einsum("bij,bkj->bki", R, q - c) + c; zq = -q2[..., 2]
    kp2 = torch.stack([C0 + F_PX * q2[..., 0] / zq, C0 - F_PX * q2[..., 1] / zq, zq], -1); uv2, uv0 = finite(kp2[..., :2]), finite(kp[..., :2]); inn2 = inn & in_image(uv2) & (zq > 0.05)
    b = torch.arange(B, device=dev)[:, None]; at = lambda D, uv: D[b, uv[..., 1].round().long().clamp(0, N - 1), uv[..., 0].round().long().clamp(0, N - 1)]
    gap0 = (kp[..., 2] - at(dep.float(), uv0)).clamp(min=0)                                            # depth of the point below its own surface in the source image
    return rgb2, dep2, kp2, inn2, vis & inn2 & (zq - at(dep2, uv2) <= gap0 + 0.02)


def shift_erase(x, ld, y, tin, tvis):
    """random image shift; with probability PERASE an occluder box over one visible point (median colour, depth just in front)"""
    B = x.shape[0]; s = np.where(np.random.rand(B) < PBIG, BIGS, SHIFT); dx, dy = [torch.as_tensor([np.random.randint(-v, v + 1) for v in s], device=dev) for _ in range(2)]
    xa = Fn.pad(torch.cat([x, ld[:, None]], 1), (BIGS,) * 4, mode="replicate"); r = torch.arange(N, device=dev); rows, cols = (BIGS - dy)[:, None] + r, (BIGS - dx)[:, None] + r
    out = xa[torch.arange(B, device=dev)[:, None, None, None], torch.arange(5, device=dev)[None, :, None, None], rows[:, None, :, None], cols[:, None, None, :]]
    y = y + torch.stack([dx, dy], -1).to(y.dtype)[:, None]; ins = in_image(y).float(); tin, tvis = tin * ins, tvis * ins
    sel = (torch.rand(B, device=dev) < PERASE) & (tvis.sum(1) > 0)
    if sel.any():
        h = torch.multinomial(tvis[sel] + 1e-9, 1)[:, 0]; ys = y[sel]; c = ys[torch.arange(len(ys), device=dev), h]; lo, hi = (c - EBOX).clamp(min=0).floor(), (c + EBOX + 1).clamp(max=N).floor()
        box = ((GU >= lo[:, :1]) & (GU < hi[:, :1]) & (GV >= lo[:, 1:]) & (GV < hi[:, 1:])).view(-1, 1, N, N); o = out[sel]; ldo = o[:, 4:5]
        near = (torch.where(box, ldo, torch.full_like(ldo, 1e3)).flatten(1).min(-1).values.exp() - 0.03).clamp(min=0.05).log()[:, None, None, None]; ldn = torch.where(box, near, ldo); cen = ldo - o[:, 3:4] / DSC
        out = out.clone(); out[sel] = torch.cat([torch.where(box, o[:, :3].flatten(2).median(-1).values[..., None, None], o[:, :3]), (ldn - cen) * DSC, ldn], 1)
        tv = tvis[sel]; tv[((ys >= lo[:, None] - 1) & (ys <= hi[:, None])).all(-1)] = 0; tvis = tvis.clone(); tvis[sel] = tv
    return out[:, :4], out[:, 4], y, tin, tvis


# ------------------------------------------------------------------ training
def loss_fn(net, x, ld, y, logz, tin, tvis):
    lg, r, lv, pin, pv = net(x); sig = F_PX * C.R_PT / logz.exp()
    g = torch.exp(-((GU - y[..., :1]) ** 2 + (GV - y[..., 1:]) ** 2) / (2 * sig[..., None] ** 2)); g = g / (g.sum(-1, keepdim=True) + 1e-12)
    ce = -(g * torch.log_softmax(lg, -1)).sum(-1); l1 = (readout(lg)[0] - y).abs().sum(-1)
    m, s = (g * (ld.flatten(1)[:, None] + r)).sum(-1), (g * lv).sum(-1); nll = 0.5 * ((m - logz) ** 2 * torch.exp(-s) + s)
    bce = Fn.binary_cross_entropy_with_logits(pin, tin, reduction="none") + Fn.binary_cross_entropy_with_logits(pv, tvis, reduction="none")
    return ((ce + 0.1 * l1 + nll) * torch.where(tvis > 0, torch.ones_like(tin), HIDW * tin) + 0.3 * bce).mean()


def targets(rgb, dep, kp, inn, vis):
    x, ld = net_input(rgb, dep); return x, ld, finite(kp[..., :2]), kp[..., 2].clamp(min=0.05).log(), inn.float(), vis.float()


def load_views(task, sel):
    """the training views of the selected demos on the GPU: rgb, depth, kp, vis, in-image, each (views, frames, ...). Filled one view at a time into tensors
    allocated once, so the host holds one view (~4 GB for 1000 demos), not all of them twice (~66 GB with np.stack)"""
    out = None
    for i, v in enumerate(C.TRAIN_V):
        arr = load_view(task, v, sel)
        if out is None: out = [torch.empty((len(C.TRAIN_V), a.shape[0] * a.shape[1]) + a.shape[2:], dtype=torch.from_numpy(a[:1, :1]).dtype, device=dev) for a in arr]
        for o, a in zip(out, arr): o[i] = torch.from_numpy(a).flatten(0, 1).to(dev)
        del arr
    return out


def train(task, seed, cap=150000):
    out = C.run_dir(task, seed); log = Log(f"{out}/kpd.log"); D = Demos(task); torch.manual_seed(seed); np.random.seed(seed)
    tr, va = load_views(task, D.train), load_views(task, D.val); V, F = tr[0].shape[:2]; g = torch.Generator(dev).manual_seed(999)
    VB = [[a[i, j] for a in va] for i, j in [(torch.randint(0, V, (BATCH,), generator=g, device=dev), torch.randint(0, va[0].shape[1], (BATCH,), generator=g, device=dev)) for _ in range(8)]]
    net = KPD(D.K).to(dev); opt = torch.optim.Adam(net.parameters(), LR); P = Plateau(); log(f"KP-D {task} seed {seed}: {V} views x {D.train.sum()} demos = {F:,} frames per view, {D.K} keypoints")
    for it in range(1, cap + 1):
        for q in opt.param_groups: q["lr"] = LR * P.fac * min(1.0, it / WARM)
        i, j = torch.randint(0, V, (BATCH,), device=dev), torch.randint(0, F, (BATCH,), device=dev); rgb, dep, kp, vis, inn = [a[i, j] for a in tr]
        rgb, dep, kp, inn, vis = orbit(rgb, dep, kp, inn, vis); x, ld, y, logz, tin, tvis = targets(rgb, dep, kp, inn, vis); x, ld, y, tin, tvis = shift_erase(x, ld, y, tin, tvis)
        loss = loss_fn(net, x, ld, y, logz, tin, tvis); opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0:
            with torch.no_grad(): v = float(np.mean([loss_fn(net, *targets(r, d, k, n, s)).item() for r, d, k, s, n in VB]))
            log(f"  it {it} loss {loss.item():.4f} | {P.update(it, v, net)}")
            if P.stop: break
    torch.save(dict(net=P.state or net.state_dict(), K=D.K, task=task, seed=seed, hist=P.hist), f"{out}/kpd.pt"); log(f"saved kpd.pt (best iteration {P.best_it}, stopped at {it})")


def load(task, seed):
    z = torch.load(f"{C.run_dir(task, seed)}/kpd.pt", map_location=dev, weights_only=False); net = KPD(z["K"]).to(dev); net.load_state_dict(z["net"]); return net.eval()


if __name__ == "__main__":
    if os.path.exists(f"{C.run_dir(sys.argv[1], int(sys.argv[2]))}/kpd.pt"): print("kpd.pt exists, nothing to do"); sys.exit(0)
    train(sys.argv[1], int(sys.argv[2]), *(int(a) for a in sys.argv[3:4]))
