"""GDMC: the world model that cleans the detected keypoints and estimates the camera direction (one GRU).
  prior      P-_t = P+_{t-1} + f(h_{t-1}, P+_{t-1}, a_{t-1})        my last command, no image
  GRU        h_t  = GRU(observation, P-_t, innovation, median memory, a_{t-1})
  posterior  P+_t = P-_t + g(h_t, innovation)                       camera-frame positions of all keypoints
  camera     azimuth (72 bins + offset) and elevation from h_t       -> rotation from camera axes to world axes
Training: whole demos seen from random virtual cameras, detector errors of the held-out dev views added, 4 x 16 steps per demo without observation.

usage: python wm.py <task> <seed> [max iterations]"""
import os, sys
import config as C                               # first: it sets the cache folders of torch.compile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from common import Demos, Log, Plateau, dev

HID, HI, NI, NAZ, BS = 256, 16, 4, 72, 32        # width, length and number of unobserved stretches, azimuth bins, demos per batch
LSMIN, LSMAX = -3.0, 3.0                          # log standard deviation (cm)
LR, WARM = 3e-4, 300


# ------------------------------------------------------------------ network
def slog(x): return torch.sign(x) * torch.log1p(x.abs())
def sfeat(P): return torch.cat([P[:, 0] * 10, ((P[:, 1:] - P[:, :1]) * 10).flatten(1)], -1)          # root position and root-relative vectors (dm)
def head(ni, no, zero=False):
    h = nn.Sequential(nn.Linear(ni, HID), nn.GELU(), nn.Linear(HID, no))
    if zero: nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
    return h


class GDMC(nn.Module):
    def __init__(s, K, A):
        super().__init__(); s.K, s.A = K, A
        s.emb = nn.Sequential(nn.Linear(6 * K - 3 + 2 * K + 1 + 8 * K + 3 * K + 3 * K + A, HID), nn.ELU())
        s.g1, s.g2 = nn.GRUCell(HID, HID), nn.GRUCell(HID, HID)
        s.fdyn, s.fobs = head(HID + 3 * K + A, 6 * K, True), head(HID + 10 * K + 1, 6 * K, True)
        s.cam = head(HID, 2 * NAZ + 2)

    def step(s, st, z, pin, pv, hide, a, mem):
        """st = None at t = 0, else (h1, h2, P+); z (B, K, 3), pin / pv (B, K): detector output; hide (B): 1 = ignore this observation;
        a (B, A): the command executed since the last step; mem: (median, age, valid) -> st, P-, log sigma-, P+, log sigma+, camera output"""
        B, kp = z.shape[0], (1 - hide)[:, None]
        if st is None: h1 = h2 = torch.zeros(B, HID, device=z.device); Pm, lm = z, torch.zeros_like(z)
        else:
            h1, h2, P = st; o = s.fdyn(torch.cat([h2, sfeat(P), a], -1)).view(B, s.K, 6); Pm, lm = P + o[..., :3] / 100, o[..., 3:].clamp(LSMIN, LSMAX)
        med, age, val = mem; fl = hide[:, None]
        iz = (slog((z - Pm) * 100) * kp[..., None]).flatten(1); im = (slog((med - Pm) * 100) * val[..., None]).flatten(1); ag = torch.log1p(age) / 5 * val
        x = [torch.cat([(z * 10).flatten(1), ((z[:, 1:] - z[:, :1]) * 10).flatten(1), pin, pv], -1) * kp, fl, (med * 10 * val[..., None]).flatten(1), im, ag, val, sfeat(Pm), iz, a]
        h1 = s.g1(s.emb(torch.cat(x, -1)), h1); h2 = s.g2(h1, h2)
        o = s.fobs(torch.cat([h2, iz, pin * kp, pv * kp, fl, im, ag, val], -1)).view(B, s.K, 6); Pq, lq = Pm + o[..., :3] / 100, o[..., 3:].clamp(LSMIN, LSMAX)
        return (h1, h2, Pq), Pm, lm, Pq, lq, s.cam(h2)


class Memory:
    """per point the median of all detections reported visible so far (no gradient), steps since the last one, and whether there was one"""
    def __init__(s, B, K, T): s.V = torch.full((B, K, 3, T), float("nan"), device=dev); s.last = torch.full((B, K), -1.0, device=dev); s.t = -1
    def push(s, z, pv, hide):
        s.t += 1; seen = (pv > 0.5) & (hide[:, None] < 0.5); s.V[..., s.t] = torch.where(seen[..., None], z, torch.full_like(z, float("nan")))
        s.last = torch.where(seen, torch.full_like(s.last, float(s.t)), s.last); val = (s.last >= 0).float()
        return torch.nan_to_num(s.V[..., :s.t + 1].nanmedian(-1).values), (s.t - s.last) * val, val


def memory_all(z, pv, hide, chunk=16):
    """Memory for every step of whole sequences at once: z (B, T, K, 3) -> median (B, T, K, 3), age, valid (B, T, K)"""
    B, T, K = pv.shape; seen = (pv > 0.5) & (hide[..., None] < 0.5); nan = torch.tensor(float("nan"), device=dev); ar = torch.arange(T, device=dev)
    V = torch.where(seen[..., None], z, nan).permute(0, 2, 3, 1).contiguous(); med = torch.empty(B, K, 3, T, device=dev)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk); med[..., t0:t1] = torch.where(ar[None, :t1] <= ar[t0:t1, None], V[..., None, :t1], nan).nanmedian(-1).values
    idx = ar[None, :, None].expand(B, T, K).float(); last = torch.where(seen, idx, torch.full_like(idx, -1.0)).cummax(1).values; val = (last >= 0).float()
    return torch.nan_to_num(med.permute(0, 3, 1, 2)), (idx - last) * val, val


SEG = 8                                          # steps per compiled segment


def segment(net, st, z, pin, pv, hide, a, med, age, val):
    O = []
    for t in range(z.shape[1]): st, *o = net.step(st, z[:, t], pin[:, t], pv[:, t], hide[:, t], a[:, t], (med[:, t], age[:, t], val[:, t])); O.append(o)
    return st, [torch.stack(x, 1) for x in zip(*O)]


def run(net, obs, pin, pv, hide, acts, seg=segment):
    """whole sequences: the first step alone, then segments of SEG steps (seg = torch.compile(segment) gives the same numbers faster)"""
    X = (obs, pin, pv, hide, torch.cat([torch.zeros_like(acts[:, :1]), acts[:, :obs.shape[1] - 1]], 1), *memory_all(obs, pv, hide)); st, o = segment(net, None, *(x[:, :1] for x in X)); O = [o]
    for t in range(1, obs.shape[1], SEG): st, o = (seg if t + SEG <= obs.shape[1] else segment)(net, st, *(x[:, t:t + SEG] for x in X)); O.append(o)
    return [torch.cat(x, 1) for x in zip(*O)]


# ------------------------------------------------------------------ camera
def cam_R_t(az, el):
    """rotation from azimuth / elevation (radians) of the camera's backward axis, no roll; columns = right, up, backwards"""
    z = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1); x = torch.stack([-az.sin(), az.cos(), torch.zeros_like(az)], -1)
    return torch.stack([x, torch.cross(z, x, dim=-1), z], -1)


class CameraEstimate:
    """azimuth = the bin with the largest mean log-probability since t = 0 (+ the offset of that bin at this step); elevation = running mean"""
    def __init__(s): s.n, s.lp, s.el = 0, 0.0, 0.0
    def push(s, co):
        s.n += 1; s.lp = s.lp + torch.log_softmax(co[:, :NAZ], -1); s.el = s.el + co[:, 2 * NAZ]; b = s.lp.argmax(-1)
        r = co[:, NAZ:2 * NAZ].gather(1, b[:, None])[:, 0].clamp(-0.5, 0.5); return cam_R_t((b + 0.5 + r) * 2 * np.pi / NAZ, s.el / s.n)


def cam_loss(co, az, el):
    """cross entropy of the azimuth bin + Huber of the offset inside the bin (deg) + Huber and Gaussian NLL of the elevation (deg)"""
    B, T = co.shape[:2]; ab = az / (2 * np.pi) * NAZ; bt = ab.floor().long().clamp(0, NAZ - 1); off = ab - bt.float() - 0.5
    ce = Fn.cross_entropy(co[..., :NAZ].reshape(B * T, NAZ), bt[:, None].expand(B, T).reshape(-1)); rr = co[..., NAZ:2 * NAZ].gather(-1, bt[:, None, None].expand(B, T, 1))[..., 0]
    hr = Fn.huber_loss(rr * 5, off[:, None].expand(B, T) * 5); ed = (co[..., 2 * NAZ] - el[:, None]) * 180 / np.pi; ls = co[..., 2 * NAZ + 1].clamp(-3, 3)
    return ce + hr + Fn.huber_loss(ed, torch.zeros_like(ed)) + (0.5 * (ed / ls.exp()) ** 2 + ls).mean()


# ------------------------------------------------------------------ data
class Sequences:
    """whole demos seen from random virtual cameras (any azimuth, the elevation range of the training views)"""
    def __init__(s, task, seed, split):
        D = Demos(task); z = np.load(f"{C.run_dir(task, seed)}/detect.npz"); sel = D.train if split == "train" else D.val; T_ = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        s.F, s.X, s.A = T_(z["fused"][sel]), T_(D.X[sel]), T_(D.A[sel]); nd = len(C.TRAIN_V); s.n = len(s.F)
        s.res, s.pin, s.pv = T_(z["res"][:, sel]).flatten(0, 1), T_(z["pr"][nd:, sel, ..., 4]).flatten(0, 1), T_(z["pr"][nd:, sel, ..., 5]).flatten(0, 1)   # error tracks: (2 dev views x demos, T + 1, K, ...)
        e = -np.deg2rad([C.VIEWS[v][1] for v in C.TRAIN_V]); s.el = (e.min(), e.max())

    def batch(s, B, g):
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=g, device=dev); i = torch.randint(0, s.n, (B,), generator=g, device=dev); az, el = u(0, 2 * np.pi), u(*s.el); R = cam_R_t(az, el); T1 = s.F.shape[1]
        cam = lambda X: torch.einsum("btkc,bcd->btkd", X, R) - torch.tensor([0, 0, C.CAM_DIST], device=dev)
        j = torch.randint(0, len(s.res), (B,), generator=g, device=dev); t = (torch.randint(0, T1, (B, 1), generator=g, device=dev) + torch.arange(T1, device=dev)) % T1   # one error track per demo, from a random step
        return cam(s.F[i]) + s.res[j[:, None], t], s.pin[j[:, None], t], s.pv[j[:, None], t], cam(s.X[i]), s.A[i], az, el


# ------------------------------------------------------------------ loss and training
def to_state(x): return torch.cat([x[..., :1, :], x[..., 1:, :] - x[..., :1, :]], -2)                 # root position, root-relative vectors
def hub(a, b, w): v = Fn.huber_loss(a * 100, b * 100, reduction="none").mean(-1); return (v * w).sum() / (w.sum() * v.shape[-1] / w.shape[-1]).clamp(min=1)
def nll(x, m, ls, w): v = (0.5 * ((x - m) * 100 / ls.exp()) ** 2 + ls).sum(-1); return (v * w).sum() / (w.sum() * v.shape[-1] / w.shape[-1]).clamp(min=1)


def losses(net, b, g, seg=segment):
    """-> loss, its parts, the value that decides when to stop (Huber terms + camera loss)"""
    obs, pin, pv, gt, acts, az, el = b; B, T1 = obs.shape[:2]; hide = torch.zeros(B, T1, device=dev); t0 = torch.randint(1, T1 - HI + 1, (B, NI), generator=g, device=dev)
    hide.scatter_(1, (t0[..., None] + torch.arange(HI, device=dev)).flatten(1), 1.0)                # step 0 is always observed
    PM, LM, PQ, LQ, CO = run(net, obs, pin, pv, hide, acts, seg); G, M, Q = to_state(gt), to_state(PM), to_state(PQ); one = torch.ones(B, T1 - 1, 1, device=dev); w0, w1 = (1 - hide)[..., None], hide[..., None]
    H = dict(prior=hub(M[:, 1:], G[:, 1:], one), post=hub(Q, G, w0), rollout=hub(Q, G, w1)); L = dict(prior=nll(G[:, 1:], M[:, 1:], LM[:, 1:], one), post=nll(G, Q, LQ, w0), rollout=nll(G, Q, LQ, w1))
    H["change"] = sum(Fn.huber_loss((Q[:, k:, 1:] - Q[:, :-k, 1:]) * 100, (G[:, k:, 1:] - G[:, :-k, 1:]) * 100) for k in (1, 3)); H["camera"] = cam_loss(CO, az, el)
    parts = {k: H[k] + L.get(k, 0.0) for k in H}; return sum(parts.values()), parts, sum(H.values())


def train(task, seed, cap=150000):
    out = C.run_dir(task, seed); log = Log(f"{out}/wm.log"); torch.manual_seed(seed); tr, va = Sequences(task, seed, "train"), Sequences(task, seed, "val"); G = lambda k: torch.Generator(dev).manual_seed(k)
    net = GDMC(tr.X.shape[2], tr.A.shape[2]).to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.01); P = Plateau(); g = G(seed); gv = G(999); seg = torch.compile(segment) if dev == "cuda" else segment; VB = [va.batch(64, gv) for _ in range(4)]
    log(f"GDMC {task} seed {seed}: {tr.n} / {va.n} demos of {tr.A.shape[1]} steps, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    for it in range(1, cap + 1):
        for q in opt.param_groups: q["lr"] = LR * P.fac * min(1.0, it / WARM)
        loss, parts, _ = losses(net, tr.batch(BS, g), g, seg); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if it % 200 == 0 and it % 1000: log(f"  it {it} loss {loss.item():.3f}")
        if it % 1000 == 0:
            with torch.no_grad(): v = float(np.mean([losses(net, b, G(5000 + i), seg)[2].item() for i, b in enumerate(VB)]))
            log(f"  it {it} loss {loss.item():.3f} | " + " ".join(f"{k} {x.item():.3f}" for k, x in parts.items()) + f" | {P.update(it, v, net)}")
            if P.stop: break
    torch.save(dict(net=P.state or net.state_dict(), K=net.K, A=net.A, task=task, seed=seed, hist=P.hist), f"{out}/wm.pt"); log(f"saved wm.pt (best iteration {P.best_it}, stopped at {it})")
    evaluate(task, seed, log)


def load(task, seed):
    z = torch.load(f"{C.run_dir(task, seed)}/wm.pt", map_location=dev, weights_only=False); net = GDMC(z["K"], z["A"]).to(dev); net.load_state_dict(z["net"]); return net.eval()


# ------------------------------------------------------------------ deployed use: one step at a time, many episodes in parallel
class Filter:
    """push(detector output (B, K, 6), last executed command (B, A) or None) -> policy features (B, 6 K)"""
    def __init__(s, net, B, T): s.net, s.mem, s.cam, s.st, s.prev, s.first, s.B = net, Memory(B, net.K, T), CameraEstimate(), None, None, None, B
    @torch.no_grad()
    def push(s, pr, a):
        from kpd import cam_points
        z, pin, pv = cam_points(pr), pr[..., 4], pr[..., 5]; hide = torch.zeros(s.B, device=dev); a = torch.zeros(s.B, s.net.A, device=dev) if a is None else a
        s.st, _, _, P, _, co = s.net.step(s.st, z, pin, pv, hide, a, s.mem.push(z, pv, hide)); s.R = s.cam.push(co); s.P = P
        if s.first is None: s.first = s.prev = P
        f = features(P, s.prev, s.first, s.R); s.prev = P; return f


def features(P, Pp, P0, R):
    """what the policy sees, in world axes (P now, Pp one step ago, P0 at the first step; camera frame): root-relative keypoints, the root's change over one
    step, the change of the relative keypoints, and how far the root has moved since the start (without it a cart drifts off its rail unnoticed)"""
    r, rp = P[:, 1:] - P[:, :1], Pp[:, 1:] - Pp[:, :1]
    return torch.einsum("bkc,bdc->bkd", torch.cat([r, P[:, :1] - Pp[:, :1], r - rp, P[:, :1] - P0[:, :1]], 1), R).flatten(1)


@torch.no_grad()
def evaluate(task, seed, log):
    """validation demos from 8 virtual cameras each, everything observed: error of the root-relative keypoints and of the camera direction"""
    va = Sequences(task, seed, "val"); net = load(task, seed); g = torch.Generator(dev).manual_seed(777); cm = 100 / C.scale(task); E = []
    for _ in range(4):
        obs, pin, pv, gt, acts, az, el = va.batch(40, g); hide = torch.zeros(obs.shape[:2], device=dev); _, _, PQ, _, CO = run(net, obs, pin, pv, hide, acts); G = to_state(gt); ce = CameraEstimate(); Rt = cam_R_t(az, el); ang = []
        for t in range(obs.shape[1]): R = ce.push(CO[:, t]); ang.append(torch.rad2deg(torch.arccos((((R * Rt).sum((1, 2)) - 1) / 2).clamp(-1, 1))))
        d = lambda x: ((x[:, 1:, 1:] - x[:, :-1, 1:]) - (G[:, 1:, 1:] - G[:, :-1, 1:])).norm(dim=-1)
        S, O = to_state(PQ), to_state(obs); E.append([x.flatten().cpu().numpy() for x in ((S - G)[:, :, 1:].norm(dim=-1) * cm, (O - G)[:, :, 1:].norm(dim=-1) * cm, d(S) * cm, d(O) * cm, ang[0], torch.stack(ang[5:15]), torch.stack(ang[-50:]))])
    n = ("relative position, GDMC (cm)", "relative position, detector only (cm)", "change per step, GDMC (cm)", "change per step, detector only (cm)", "camera at step 0 (deg)", "camera at steps 5-14 (deg)", "camera, last 50 steps (deg)")
    for k, x in zip(n, zip(*E)): x = np.concatenate(x); log(f"  {k:40s} median {np.median(x):6.2f}  90 % {np.percentile(x, 90):6.2f}")


if __name__ == "__main__":
    if os.path.exists(f"{C.run_dir(sys.argv[1], int(sys.argv[2]))}/wm.pt"): print("wm.pt exists, nothing to do"); sys.exit(0)
    train(sys.argv[1], int(sys.argv[2]), *(int(a) for a in sys.argv[3:4]))
