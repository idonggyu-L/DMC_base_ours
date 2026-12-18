"""Runs the trained detector over every stored training / dev image and writes what the world model is trained on (runs/<task>/s<seed>/detect.npz):
  pr    (10 views, N, T + 1, K, 6)  raw detector output, views in the order TRAIN_V + DEV_V
  fused (N, T + 1, K, 3)            keypoints in the world axes: per point the median over the training views that report it visible
  res   (2, N, T + 1, K, 3)         single-view error on the DEV views (never used to train the detector): detected - fused, camera axes
Adding `res` to a fused point gives an observation like the one a single unseen camera would produce.

usage: python detect.py <task> <seed>"""
import os, sys
import numpy as np, torch
import config as C, kpd
from common import Demos, Log, dev, load_view


def to_world(q, v):
    """camera-frame points of view v -> world axes, relative to the point the camera looks at (scaled)"""
    q = q.copy(); q[..., 2] += C.CAM_DIST
    return q @ C.cam_R(*C.VIEWS[v]).T


def to_camera(X, v):
    q = X @ C.cam_R(*C.VIEWS[v]); q[..., 2] -= C.CAM_DIST
    return q


def main(task, seed):
    out = C.run_dir(task, seed); log = Log(f"{out}/detect.log"); D = Demos(task); net = kpd.load(task, seed); PR = []
    for v in C.TRAIN_V + C.DEV_V:
        rgb, dep = load_view(task, v)[:2]; n, t1 = rgb.shape[:2]; a, b = rgb.reshape(-1, *rgb.shape[2:]), dep.reshape(-1, *dep.shape[2:])
        PR.append(np.concatenate([kpd.predict(net, torch.from_numpy(a[i:i + 1024]).to(dev), torch.from_numpy(b[i:i + 1024]).to(dev)).cpu().numpy() for i in range(0, len(a), 1024)]).reshape(n, t1, D.K, 6))
    PR = np.stack(PR); nt = len(C.TRAIN_V); q = kpd.cam_points(PR.astype(np.float64)); W = np.stack([to_world(q[i], v) for i, v in enumerate(C.TRAIN_V + C.DEV_V)]); vis = PR[..., 5] > 0.5
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore", RuntimeWarning); F = np.nanmedian(np.where(vis[:nt, ..., None], W[:nt], np.nan), 0)
    gaps = np.isnan(F[..., 0]); t_ = np.arange(F.shape[1])
    for i, k in zip(*np.nonzero(gaps.any(1))):                                  # no view reports the point: interpolate in time
        ok = ~gaps[i, :, k]; assert ok.any(), f"demo {D.ids[i]} point {D.names[k]}: never detected"
        F[i, :, k] = np.stack([np.interp(t_, t_[ok], F[i, ok, k, c]) for c in range(3)], 1)
    res = np.stack([q[nt + j] - to_camera(F, v) for j, v in enumerate(C.DEV_V)])
    np.savez(f"{out}/detect.npz", pr=PR.astype(np.float32), fused=F.astype(np.float32), res=res.astype(np.float32))
    cm = 100 / D.s; e = lambda x: f"{np.median(x):.2f} [{np.percentile(x, 90):.2f}]"                  # errors in real cm, median [90 %]
    for name, sel in (("train demos", D.train), ("val demos", D.val)):
        ef = np.linalg.norm(F[sel] - D.X[sel], axis=-1) * cm; es = np.linalg.norm(W[:, sel] - D.X[sel], axis=-1) * cm
        log(f"{task} s{seed} {name}: error in cm, median [90 %]: fused {e(ef)} | one training view {e(es[:nt])} | one dev view {e(es[nt:])} | gaps {100 * gaps[sel].mean():.2f} %")
    es = np.linalg.norm(W[nt:] - D.X, axis=-1) * cm
    for k, name in enumerate(D.names): log(f"  {name:28s} dev views {e(es[..., k])} cm, reported visible {100 * vis[nt:, ..., k].mean():.0f} %")


if __name__ == "__main__":
    if os.path.exists(f"{C.run_dir(sys.argv[1], int(sys.argv[2]))}/detect.npz"): print("detect.npz exists, nothing to do"); sys.exit(0)
    main(sys.argv[1], int(sys.argv[2]))
