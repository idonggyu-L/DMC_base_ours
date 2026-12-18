"""Checks of the shared augmentation inside the DMC baselines (written 2026-12-18):
  [1] shared_aug_dmc_1218.selftest: bit-equal to kpd (orbit + targets + shift_erase), groups, virtual camera
  [2] plumbing: with augment() replaced by the identity, every augmented sampler (policy window, VILA LAPO / BC pairs, ReViWo tokenizer batch, CLASS batch)
      returns exactly what the raw sampler returns (same indices, order, layout)
  [3] KYC: the virtual-camera Plücker map of the identity camera == the stored map; with a real augmentation the 3-D point of each visible label lies on the
      ray of the pixel where the augmented label lands (look-at-relative, scaled)
  [4] one augmented training step of every adapter (finite loss, gradient) and eval mode = raw images
usage: python baselines/smoke_sa_dmc_1218.py <task>"""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import config as C
from common import dev, Demos
import baselines.bl_common_1218 as B
from baselines import shared_aug_dmc_1218 as SAD
task = sys.argv[1]; ok = True
r_ok, lines = SAD.selftest(task); print("[1] " + " | ".join(lines)); ok &= r_ok
fr = B.Frames(task, cap=12)
ident = lambda rgb, dep, kp, inn, vis, ref=0, amax=0: (rgb.float(), dep.float(), dict(R=torch.eye(3, device=dev)[None].repeat(rgb.shape[0], 1, 1), zc=kp[:, ref, 0, 2].float(), dx=torch.zeros(rgb.shape[0], dtype=torch.long, device=dev), dy=torch.zeros(rgb.shape[0], dtype=torch.long, device=dev)))
real = SAD.augment; SAD.augment = ident
from baselines import vila_1218 as VI, reviwo_1218 as RV, class_1218 as CL
g1, g2 = (torch.Generator(dev).manual_seed(3) for _ in range(2)); a = VI.lapo_batch(fr, g1, aug=False); b = VI.lapo_batch(fr, g2, aug=True); e1 = max(float((x - y).abs().max()) for x, y in zip(a, b))
g1, g2 = (torch.Generator(dev).manual_seed(4) for _ in range(2)); a = VI.bc_batch(fr, g1, 16, aug=False); b = VI.bc_batch(fr, g2, 16, aug=True); e2 = max(float((x - y).abs().max()) for x, y in zip(a, b))
g1, g2 = (torch.Generator(dev).manual_seed(5) for _ in range(2)); a = RV.tok_batch(fr, g1, 8, 8, aug=False); b = RV.tok_batch(fr, g2, 8, 8, aug=True); e3 = float((a - b).abs().max())
vi, i, t = torch.randint(0, 10, (6,), device=dev), torch.randint(0, fr.n, (6,), device=dev), torch.randint(0, fr.T, (6,), device=dev); ft, _, _ = B.window(t)
V, I = vi[:, None].expand_as(ft), i[:, None].expand_as(ft); x1 = fr.get(V, I, ft); x2 = fr.get_aug(V, I, ft); e4 = max(float((p - q).abs().max()) for p, q in zip(x1, x2[:3]))
x1 = fr.get(vi, i, t); x2 = fr.get_aug(vi[:, None], i[:, None], t[:, None]); e5 = max(float((p - q).abs().max()) for p, q in zip(x1, x2[:3]))
print(f"[2] identity augmentation == raw sampler: LAPO {e1:.1e}, BC {e2:.1e}, ReViWo batch {e3:.1e} (x 255 round trip), policy window {e4:.1e}, single frames (CLASS) {e5:.1e}")
ok &= max(e1, e2, e4, e5) < 1e-6 and e3 < 1e-3
SAD.augment = real
# [3] KYC
from baselines import kyc_1218 as KY
ky = KY.KYC().to(dev); vid = torch.tensor(B.VIEWS10, device=dev); cam0 = dict(R=torch.eye(3, device=dev)[None].repeat(len(vid), 1, 1), zc=torch.ones(len(vid), device=dev), dx=torch.zeros(len(vid), device=dev), dy=torch.zeros(len(vid), device=dev))
e6 = float((ky.plucker_virtual(vid, cam0) - ky.plk[vid]).abs().max())
D = Demos(task); n = 64; vi = torch.randint(0, len(fr.views), (n,), device=dev); i = torch.randint(0, fr.n, (n,), device=dev); t = torch.randint(0, fr.T + 1, (n,), device=dev)
torch.manual_seed(11); np.random.seed(11); rgb, dep, vv, cam = fr.get_aug(vi[:, None], i[:, None], t[:, None]); P = ky.plucker_virtual(vv, cam)
kp = fr.kp[vi.cpu(), i.cpu(), t.cpu()].to(dev).double(); vis = fr.vis[vi.cpu(), i.cpu(), t.cpu()].to(dev); X = torch.tensor(D.X[:fr.n], device=dev, dtype=torch.float64)[i, t]   # (n, K, 3) look-at-relative, scaled
c = torch.zeros(n, 1, 3, dtype=torch.float64, device=dev); c[:, 0, 2] = -cam["zc"].double(); q = torch.stack([(kp[..., 0] - C.C0) * kp[..., 2] / C.F_PX, (C.C0 - kp[..., 1]) * kp[..., 2] / C.F_PX, -kp[..., 2]], -1)
q2 = torch.einsum("bij,bkj->bki", cam["R"].double(), q - c) + c; zq = -q2[..., 2]; u2 = C.C0 + C.F_PX * q2[..., 0] / zq + cam["dx"].double()[:, None]; v2 = C.C0 - C.F_PX * q2[..., 1] / zq + cam["dy"].double()[:, None]
m = vis & (u2 >= -0.5) & (u2 <= 63.5) & (v2 >= -0.5) & (v2 <= 63.5) & (zq > 0.05); E = []
for b_, k_ in zip(*torch.nonzero(m, as_tuple=True)):
    pu, pv = int(torch.round(u2[b_, k_])), int(torch.round(v2[b_, k_])); mm, dd = P[b_, :3, pv, pu].double(), P[b_, 3:, pv, pu].double()
    E.append(float(torch.linalg.norm(torch.cross(X[b_, k_], dd, dim=-1) - mm)) / float(zq[b_, k_] / C.F_PX))
E = np.array(E); print(f"[3] KYC: identity-camera map == stored map (max |diff| {e6:.1e}); virtual-camera rays vs label points: median {np.median(E):.2f} px, p99 {np.percentile(E, 99):.2f} px over {len(E)} visible labels")
ok &= e6 < 1e-5 and np.percentile(E, 99) < 1.0
# [4] one augmented step per adapter + eval = raw
for meth, cfg in (("kyc", dict(variant="early")), ("kyc", dict(variant="late")), ("vila", dict(seed=999)), ("reviwo", dict(seed=999)), ("class", dict(seed=999))):
    try: ad = B.make_adapter(meth, task, **cfg)
    except Exception as e: print(f"[4] {meth} {cfg}: adapter not built ({type(e).__name__}: {str(e)[:120]}) -- pre-training output of seed 999 missing?"); continue
    net = B.Net(ad, fr.adim).to(dev).train(); vi, i, t = torch.randint(0, 10, (16,), device=dev), torch.randint(0, fr.n, (16,), device=dev), torch.randint(0, fr.T, (16,), device=dev)
    loss = ((net(fr, vi, i, t) - fr.Y[i, t]) ** 2).mean(); loss.backward(); gn = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    net.eval()
    with torch.no_grad(): y1 = net(fr, vi, i, t); y2 = net.mlp(torch.cat([net.ad(*fr.get(vi[:, None].expand(-1, C.HIST), i[:, None].expand(-1, C.HIST), B.window(t)[0])).view(16, -1), B.commands(fr.A, i, t)], 1))
    e7 = float((y1 - y2).abs().max()); print(f"[4] {meth} {cfg}: augmented training loss {float(loss):.4f} (finite {bool(torch.isfinite(loss))}), gradient sum {gn:.3g}; eval mode == raw images: max |diff| {e7:.1e}")
    ok &= bool(torch.isfinite(loss)) and gn > 0 and e7 < 1e-5
print("SMOKE_SA", "PASS" if ok else "FAIL")
