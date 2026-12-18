"""SHARED AUGMENTATION for every DMC baseline (written 2026-12-18; user: same demos + the SAME augmentation for all methods, the encoders see the shared
augmented inputs). = the KP-D training augmentation of Ours (kpd.py: orbit, then shift_erase), copied, not re-designed:
  orbit     axis uniform on the sphere (camera frame), angle ~ U(0, ORBIT = 20 deg), pivot on the optical axis at the depth of keypoint 0 (the robot);
            pixels at the far clip are background at infinity and only turn; z-buffer splat, bleed-through removal, neighbour fills (>= 5 neighbours),
            remaining holes = background colour / far clip
  shift     +-6 px, with probability 0.2 +-26 px, replicate padding
  occluder  with probability 0.2 a box (half size 7 px) around one VISIBLE keypoint (the KP-D labels of the frame, after orbit and shift):
            median colour, depth 3 cm in front of the nearest surface in the box
Units: RGB 0..255 (float), depth = common.prep_depth (scaled, clipped at FAR) instead of KP-D's network input; same values (selftest(): bit-equal to
kpd.orbit + targets + shift_erase on the same RNG stream in deterministic mode; depth in the occluder box equal up to the exp / log round trip).
GROUPS: frames that must share ONE virtual camera are passed together as (G, T, ...) (a policy window of HIST frames, a LAPO obs / future pair, a ReViWo
camera slot across its batch): one rotation, pivot (reference frame), shift and occluder per group; the occluder is a fixed object of that camera (colour and
depth from the reference frame; drawn on the whole box of the reference frame = KP-D, on other frames only where it is in front). T = 1 = KP-D exactly.
cam = (R, zc, dx, dy) per group = the virtual camera, for KYC (true pose): virtual_c2w + principal point shifted by (dx, dy)."""
import os, sys
import numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C

N, F_PX, C0 = C.N, C.F_PX, C.C0
SHIFT, BIGS, PBIG, PERASE, EBOX = 6, 26, 0.2, 0.2, 7       # = kpd.py
ORBIT = 20.0                                               # = kpd.ORBIT
_GRID = {}


def grid(dev):
    if dev not in _GRID: _GRID[dev] = [g.reshape(-1).float().to(dev) for g in torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")]   # GV, GU
    return _GRID[dev]


def finite(uv): return torch.nan_to_num(uv, nan=-1e3).clamp(-1e3, 1e3)
def in_image(uv): return ((uv >= -0.5) & (uv <= N - 0.5)).all(-1)


def sample_R(B, amax, dev):
    """= the first lines of kpd.orbit (same RNG calls)"""
    ax = torch.randn(B, 3, device=dev); ax = ax / ax.norm(dim=-1, keepdim=True); th = torch.deg2rad(torch.rand(B, device=dev) * amax)
    Kx = torch.zeros(B, 3, 3, device=dev); Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]; Kx = Kx - Kx.transpose(1, 2)
    return torch.eye(3, device=dev)[None] + torch.sin(th)[:, None, None] * Kx + (1 - torch.cos(th))[:, None, None] * Kx @ Kx


def orbit_core(rgb, dep, kp, inn, vis, R, zc):
    """= kpd.orbit after the rotation is drawn (R, pivot depth zc given per image)"""
    B, NN = rgb.shape[0], N * N; dev = rgb.device; GV, GU = grid(dev)
    z = dep.float().clamp(min=0.05).flatten(1); far = z >= C.FAR * 0.999; ray = torch.stack([(GU - C0) / F_PX, (C0 - GV) / F_PX, -torch.ones_like(GU)], -1)[None]
    c = torch.zeros(B, 1, 3, device=dev); c[:, 0, 2] = -zc
    P = torch.where(far[..., None], torch.einsum("bij,bpj->bpi", R, ray.expand(B, -1, -1)), torch.einsum("bij,bpj->bpi", R, ray * z[..., None] - c) + c)
    z2 = -P[..., 2]; ok = z2 > 0.05; u2 = torch.round(C0 + F_PX * P[..., 0] / z2.clamp(min=0.05)); v2 = torch.round(C0 - F_PX * P[..., 1] / z2.clamp(min=0.05))
    z2 = torch.where(far, torch.full_like(z2, C.FAR), z2.clamp(max=C.FAR)); ok = ok & (u2 >= 0) & (u2 < N) & (v2 >= 0) & (v2 < N)
    idx = torch.where(ok, v2 * N + u2, torch.full_like(u2, NN)).long()
    zb = torch.full((B, NN + 1), 1e9, device=dev); zb.scatter_reduce_(1, idx, torch.where(ok, z2, torch.full_like(z2, 1e9)), reduce="amin", include_self=True)
    win = ok & (z2 <= zb.gather(1, idx) + 1e-6); iw = torch.where(win, idx, torch.full_like(idx, NN))
    col = torch.zeros(B, NN + 1, 3, device=dev); col.scatter_(1, iw[..., None].expand(-1, -1, 3), rgb.float().flatten(1, 2))
    have = torch.zeros(B, NN + 1, device=dev); have.scatter_(1, iw, 1.0); have = have[:, :NN].view(B, 1, N, N)
    zz = torch.where(have > 0, zb[:, :NN].view(B, 1, N, N), torch.full_like(have, 1e9)); nb = Fn.unfold(zz, 3, padding=1).view(B, 9, N, N)
    closer = ((nb < zz - 0.03) & (nb < 1e8)).sum(1, keepdim=True); have = torch.where((have > 0) & (closer >= 7), torch.zeros_like(have), have)
    img = torch.cat([col[:, :NN].view(B, N, N, 3).permute(0, 3, 1, 2), zz.clamp(max=1e8)], 1) * have; k3 = torch.ones(4, 1, 3, 3, device=dev)
    for _ in range(4):
        n_ = Fn.conv2d(have, k3[:1], padding=1); fill = (have == 0) & (n_ >= 5); img = torch.where(fill, Fn.conv2d(img, k3, padding=1, groups=4) / n_.clamp(min=1), img); have = torch.where(fill, torch.ones_like(have), have)
    src, bg = rgb.permute(0, 3, 1, 2).float(), far.view(B, 1, N, N); w = bg.float(); mean_bg = torch.where(w.sum((2, 3), keepdim=True) > 0, (src * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp(min=1), src.flatten(2).median(-1).values[..., None, None])
    rgb2 = torch.where(have > 0, img[:, :3], torch.where(bg, src, mean_bg)).permute(0, 2, 3, 1); dep2 = torch.where(have > 0, img[:, 3:], torch.full_like(have, C.FAR))[:, 0]
    q = torch.stack([(kp[..., 0] - C0) * kp[..., 2] / F_PX, (C0 - kp[..., 1]) * kp[..., 2] / F_PX, -kp[..., 2]], -1); q2 = torch.einsum("bij,bkj->bki", R, q - c) + c; zq = -q2[..., 2]
    kp2 = torch.stack([C0 + F_PX * q2[..., 0] / zq, C0 - F_PX * q2[..., 1] / zq, zq], -1); uv2, uv0 = finite(kp2[..., :2]), finite(kp[..., :2]); inn2 = inn & in_image(uv2) & (zq > 0.05)
    b = torch.arange(B, device=dev)[:, None]; at = lambda D, uv: D[b, uv[..., 1].round().long().clamp(0, N - 1), uv[..., 0].round().long().clamp(0, N - 1)]
    gap0 = (kp[..., 2] - at(dep.float(), uv0)).clamp(min=0)
    return rgb2, dep2, kp2, inn2, vis & inn2 & (zq - at(dep2, uv2) <= gap0 + 0.02)


def shift_erase(rgb, dep, kp, vis, G, T, ref):
    """= kpd.shift_erase in raw units, one shift / occluder per group of T frames -> (G T, 4, N, N) [RGB 0..255, depth], dx, dy (G,)"""
    dev = rgb.device; GV, GU = grid(dev); B = G; GT = G * T
    s = np.where(np.random.rand(B) < PBIG, BIGS, SHIFT); dx, dy = [torch.as_tensor([np.random.randint(-v, v + 1) for v in s], device=dev) for _ in range(2)]
    xa = Fn.pad(torch.cat([rgb.permute(0, 3, 1, 2).float(), dep.float()[:, None]], 1), (BIGS,) * 4, mode="replicate"); r = torch.arange(N, device=dev)
    dxt, dyt = dx.repeat_interleave(T), dy.repeat_interleave(T); rows, cols = (BIGS - dyt)[:, None] + r, (BIGS - dxt)[:, None] + r
    out = xa[torch.arange(GT, device=dev)[:, None, None, None], torch.arange(4, device=dev)[None, :, None, None], rows[:, None, :, None], cols[:, None, None, :]]
    y = finite(kp[..., :2]) + torch.stack([dxt, dyt], -1).to(kp.dtype)[:, None]; tvis = vis.float() * in_image(y).float()
    yr, tvr = y.view(G, T, -1, 2)[:, ref], tvis.view(G, T, -1)[:, ref]
    sel = (torch.rand(B, device=dev) < PERASE) & (tvr.sum(1) > 0)
    if sel.any():
        h = torch.multinomial(tvr[sel] + 1e-9, 1)[:, 0]; ys = yr[sel]; c = ys[torch.arange(len(ys), device=dev), h]; lo, hi = (c - EBOX).clamp(min=0).floor(), (c + EBOX + 1).clamp(max=N).floor()
        box = ((GU >= lo[:, :1]) & (GU < hi[:, :1]) & (GV >= lo[:, 1:]) & (GV < hi[:, 1:])).view(-1, 1, 1, N, N)
        o = out.view(G, T, 4, N, N)[sel]; oref = o[:, ref]
        med = oref[:, :3].flatten(2).median(-1).values[:, None, :, None, None]
        zmin = torch.where(box[:, 0], oref[:, 3:4].clamp(min=0.05), torch.full_like(oref[:, 3:4], 1e3)).flatten(1).min(-1).values
        occ = (zmin - 0.03).clamp(min=0.05)[:, None, None, None, None]; isref = (torch.arange(T, device=dev) == ref).view(1, T, 1, 1, 1)
        draw = box & (isref | (occ < o[:, :, 3:4].clamp(min=0.05)))
        o = torch.cat([torch.where(draw, med, o[:, :, :3]), torch.where(draw, occ.expand_as(o[:, :, 3:4]), o[:, :, 3:4])], 2)
        out = out.view(G, T, 4, N, N).clone(); out[sel] = o; out = out.view(GT, 4, N, N)
    return out, dx, dy


@torch.no_grad()
def augment(rgb, dep, kp, inn, vis, ref=0, amax=ORBIT):
    """rgb (G, T, N, N, 3) 0..255, dep (G, T, N, N) prep_depth units, kp (G, T, K, 3) = (u, v, scaled z) of the KP-D labels (keypoint 0 = the pivot),
    inn / vis (G, T, K) bool -> rgb (G, T, N, N, 3) float 0..255, dep (G, T, N, N) float, cam dict per group (R, zc, dx, dy)"""
    G, T = rgb.shape[:2]; dev = rgb.device; assert rgb.shape[2:] == (N, N, 3) and dep.shape == (G, T, N, N), (rgb.shape, dep.shape)
    R = sample_R(G, amax, dev); zc = kp[:, ref, 0, 2].float()
    f = lambda a: a.reshape((G * T,) + tuple(a.shape[2:]))
    rgb2, dep2, kp2, inn2, vis2 = orbit_core(f(rgb), f(dep), f(kp).float(), f(inn).bool(), f(vis).bool(), R.repeat_interleave(T, 0), zc.repeat_interleave(T))
    out, dx, dy = shift_erase(rgb2, dep2, kp2, vis2, G, T, ref)
    return out[:, :3].permute(0, 2, 3, 1).reshape(G, T, N, N, 3), out[:, 3].reshape(G, T, N, N), dict(R=R, zc=zc, dx=dx, dy=dy)


def virtual_c2w(c2w, R, zc):
    """c2w (G, 4, 4) = [camera axes (right, up, back) | position]; the orbited image is seen by M' = M R^T, pos' = pos + M (c - R^T c), c = (0, 0, -zc)"""
    c = torch.zeros(len(R), 3, dtype=c2w.dtype, device=c2w.device); c[:, 2] = -zc.to(c2w.dtype); Rt = R.transpose(1, 2).to(c2w.dtype); M = c2w[:, :3, :3]
    out = c2w.clone(); out[:, :3, :3] = M @ Rt; out[:, :3, 3] = c2w[:, :3, 3] + (M @ (c - (Rt @ c[..., None])[..., 0])[..., None])[..., 0]; return out


def selftest(task="walker-walk", n_demo=30, B=512):
    """bit-equality with kpd (deterministic CUDA), groups (reference frame == T = 1), virtual camera vs moved keypoints"""
    import kpd
    from common import load_view
    torch.use_deterministic_algorithms(True, warn_only=True); dev = torch.device("cuda"); out, ok = [], True
    rgb, dep, kp, vis, inn = load_view(task, C.TRAIN_V[0], np.arange(n_demo)); n = rgb.shape[0] * rgb.shape[1]; pick = np.random.default_rng(0).choice(n, B, replace=False)
    rgb, dep, kp, vis, inn = [torch.from_numpy(np.ascontiguousarray(a.reshape((n,) + a.shape[2:])[pick])).to(dev) for a in (rgb, dep, kp, vis, inn)]
    for s in (5, 6, 7):
        torch.manual_seed(s); np.random.seed(s); r1, d1, k1, n1, v1 = kpd.orbit(rgb, dep, kp, inn, vis); x, ld, y, logz, tin, tvis = kpd.targets(r1, d1, k1, n1, v1); x, ld, *_ = kpd.shift_erase(x, ld, y, tin, tvis)
        torch.manual_seed(s); np.random.seed(s); r2, d2, cam = augment(rgb[:, None], dep[:, None], kp[:, None], inn[:, None], vis[:, None])
        e_rgb = float((x[:, :3] - r2[:, 0].permute(0, 3, 1, 2) / 255).abs().max()); e_ld = float((ld - d2[:, 0].clamp(min=0.05).log()).abs().max())
        out.append(f"A seed {s}: rgb max |diff| {e_rgb:.3g}, log depth max |diff| {e_ld:.3g}"); ok &= e_rgb == 0 and e_ld < 1e-5
    o2 = np.random.default_rng(1).choice(B, (B, 2))
    torch.manual_seed(8); np.random.seed(8); rA, dA, cA = augment(rgb[:, None], dep[:, None], kp[:, None], inn[:, None], vis[:, None])
    g = lambda a: torch.cat([a[:, None], a[torch.from_numpy(o2).to(dev)]], 1)
    torch.manual_seed(8); np.random.seed(8); rB, dB, cB = augment(g(rgb), g(dep), g(kp), g(inn), g(vis))
    eB = max(float((rA[:, 0] - rB[:, 0]).abs().max()), float((dA[:, 0] - dB[:, 0]).abs().max())); out.append(f"B groups of 3: reference frame vs T = 1 max |diff| {eB:.3g}"); ok &= eB == 0
    torch.manual_seed(9); R = sample_R(B, ORBIT, dev); zc = kp[:, 0, 2].float(); _, _, k3, n3, _ = orbit_core(rgb, dep, kp.float(), inn, vis, R, zc)
    v = C.TRAIN_V[0]; Rc = torch.tensor(C.cam_R(*C.VIEWS[v]), dtype=torch.float64, device=dev); c2w = torch.eye(4, dtype=torch.float64, device=dev)[None].repeat(B, 1, 1); c2w[:, :3, :3] = Rc; c2w[:, :3, 3] = C.CAM_DIST * Rc[:, 2]
    kd = kp.double(); q = torch.stack([(kd[..., 0] - C0) * kd[..., 2] / F_PX, (C0 - kd[..., 1]) * kd[..., 2] / F_PX, -kd[..., 2]], -1); Xw = c2w[:, None, :3, 3] + q @ Rc.T
    cv = virtual_c2w(c2w, R.double(), zc.double()); q2 = torch.einsum("bji,bkj->bki", cv[:, :3, :3], Xw - cv[:, None, :3, 3]); z2 = -q2[..., 2]
    uv2 = torch.stack([C0 + F_PX * q2[..., 0] / z2, C0 - F_PX * q2[..., 1] / z2], -1); m = n3 & (z2 > 0.05); eC = float((uv2 - k3[..., :2].double())[m].abs().max())
    out.append(f"C virtual camera vs orbit-moved keypoints: max |diff| {eC:.2e} px over {int(m.sum())} points"); ok &= eC < 1e-3
    torch.use_deterministic_algorithms(False); return ok, out


if __name__ == "__main__":
    ok, lines = selftest(*(sys.argv[1:2] or ["walker-walk"]))
    for l in lines: print(l)
    print("SELFTEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
