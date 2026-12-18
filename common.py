"""Small helpers: training data access, logging, and the stopping rule of Ours' trainings (the baselines use fixed official counts)."""
import copy, json, time
import h5py, numpy as np, torch
import config as C

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


class Demos:
    """demos.hdf5 in memory. Lengths are scaled (config.scale) and relative to the point the camera looks at: X (N, T + 1, K, 3)."""

    def __init__(self, task):
        self.task, self.s = task, C.scale(task)
        with h5py.File(f"{C.DATA}/{task}/demos.hdf5", "r") as f:
            self.ids, self.A, self.Y, self.reward = f["ids"][()], f["action"][()], f["action_label"][()], f["reward"][()]
            self.X = ((f["X"][()].astype(np.float64) - f["look"][()][:, :, None]) * self.s).astype(np.float32)
            self.names = [p["name"] for p in json.loads(f.attrs["keypoints"])]
        self.val = np.array([C.is_val(i) for i in self.ids]); self.train = ~self.val; self.K = self.X.shape[2]


def load_view(task, v, sel=None):
    """-> rgb uint8 (n, T + 1, 64, 64, 3), depth (scaled, clipped at C.FAR), kp (u, v, scaled z), vis (== 1), in-image flag"""
    with h5py.File(f"{C.DATA}/{task}/view_{v:02d}.hdf5", "r") as f:
        rgb, dep, kp, vis = [f[k][()] if sel is None else f[k][()][sel] for k in ("rgb", "depth", "kp", "vis")]   # read everything, then select: h5py's own index lists are 100x slower
    kp = kp.copy(); kp[..., 2] *= C.scale(task)
    inn = ((kp[..., :2] >= -0.5) & (kp[..., :2] <= C.N - 0.5)).all(-1) & (kp[..., 2] > 0.05)
    return rgb, prep_depth(dep, task), kp.astype(np.float32), (vis == 1) & inn, inn


def prep_depth(depth, task):
    """sensor depth (m) -> scaled and clipped depth, used everywhere a depth image enters a network"""
    return np.minimum(depth.astype(np.float32) * C.scale(task), C.FAR).astype(np.float16)


class Log:
    def __init__(self, path):
        self.f, self.t0 = open(path, "a"), time.time()

    def __call__(self, m):
        m = f"{m} ({time.time() - self.t0:.0f} s)"; print(m, flush=True); self.f.write(m + "\n"); self.f.flush()


class Plateau:
    """Training ends when validation stops improving: after `pat` checks without a relative gain of `rel` the learning rate is multiplied by 0.3
    (at most `ndrop` times), then training stops. The weights with the best validation value are kept."""

    def __init__(self, rel=0.01, pat=5, ndrop=2, minit=10000, higher=False):
        self.rel, self.pat, self.ndrop, self.minit, self.sign = rel, pat, ndrop, minit, -1 if higher else 1
        self.ref = self.best = float("inf"); self.since = self.drops = self.best_it = 0; self.fac, self.state, self.stop, self.hist = 1.0, None, False, []

    def update(self, it, value, model):
        v = self.sign * value; self.hist.append((it, value, self.fac))
        if self.ref == float("inf") or v < self.ref - abs(self.ref) * self.rel: self.ref, self.since = v, 0
        else: self.since += 1
        if v < self.best: self.best, self.best_it, self.state = v, it, copy.deepcopy(model.state_dict())
        if it >= self.minit and self.since >= self.pat:
            if self.drops < self.ndrop: self.fac *= 0.3; self.drops += 1; self.since = 0
            else: self.stop = True
        return f"VAL {value:.5g} (best {self.sign * self.best:.5g} @ {self.best_it}, checks without gain {self.since}, lr x{self.fac:.2f})"
