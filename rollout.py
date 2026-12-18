"""Closed-loop evaluation. The policy's only inputs are the RGB-D image of the test camera and its own past commands.

  dev    the 2 dev views x 100 episodes (used during training)
  final  8 seen + 15 unseen views x 30 episodes x evaluation seeds 15, 16, 17 -> runs/<task>/s<seed>/final_<best|last|stage1>/ev<seed>_v<view>.npz (resumable: an existing file
         is reused only if its run_tag = md5 of policy / kpd / wm checkpoints + setting matches; another tag stops the run)
usage: MUJOCO_GL=egl python rollout.py <task> <seed> dev|final [--ckpt policy_best.pt] [--workers 2] [--gpus 0 1] [--views ...] [--eval-seeds ...]
       --true    true keypoints and true camera (upper limit, no images)"""
import argparse, fcntl, json, os, shutil, subprocess, sys, time
import numpy as np
import config as C


_keep = {}                                                                # renderer and environments, reused by the next jobs of this process

def run_tag(files, **setting):
    """identity of a result file = md5 of every checkpoint it depends on + the evaluation setting (DMC_SETUP [5]: resume only when these match)"""
    import hashlib
    h = []
    for f in files:
        m = hashlib.md5()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): m.update(b)
        h.append(f"{os.path.basename(f)}:{m.hexdigest()}")
    return json.dumps(dict(ckpt=h, **setting), sort_keys=True)


def reuse_ok(path, tag):
    """True if the result exists with the same tag; stops if it exists with another tag (older checkpoint / setting): never mixed, never overwritten"""
    if not os.path.exists(path): return False
    with np.load(path) as z: old = str(z["run_tag"]) if "run_tag" in z.files else "(no tag)"
    if old != tag: sys.exit(f"{path} exists but was made with another checkpoint or setting:\n  file {old}\n  now  {tag}\nmove the old results away first")
    return True



def seeded_env(task, i, seed):
    """environment number i with a fresh random state: the same start as make_env(task, seed), without loading the model again"""
    from dmc_env import make_env
    if (task, i) not in _keep: _keep[task, i] = make_env(task, seed)
    _keep[task, i].task._random = np.random.RandomState(seed); return _keep[task, i]


def episodes(task, seed, ckpt, view, ev, n, true=False):
    """-> dict with the return of each episode and per-step logs; n episodes in parallel, env seeds config.env_seed(ev, 0 .. n - 1)"""
    import torch, kpd, policy, wm
    from common import dev, prep_depth
    from dmc_env import Renderer
    R = _keep[task] = _keep.get(task) or Renderer(task); envs = [seeded_env(task, e, C.env_seed(ev, e)) for e in range(n)]; ts = [e.reset() for e in envs]; S = [e.physics.get_state().copy() for e in envs]; pi = policy.Policy(ckpt)
    if not true: det, flt = kpd.load(task, seed), wm.Filter(wm.load(task, seed), n, C.T)
    Rv = torch.tensor(C.cam_R(*(C.VIEWS[view] if np.isscalar(view) else view)), dtype=torch.float32, device=dev); s = C.scale(task); cm = 100 / s; rew, err, ang, acts = [], [], [], []; a = prev = first = None
    for t in range(C.T):
        if true: P = []; [(R.set_state(q), P.append(R.points() - R.lookat())) for q in S]
        else: I, Z, X, L = (R.batch if C.FAST_RENDER else R.single)(S, view); P = X - L[:, None]
        P = torch.tensor(np.stack(P) * s, dtype=torch.float32, device=dev); first = P if first is None else first; ft = wm.features(P, P if prev is None else prev, first, torch.eye(3, device=dev).expand(n, 3, 3)); prev = P
        if true: f = ft
        else:
            f = flt.push(kpd.predict(det, torch.from_numpy(I).to(dev), torch.from_numpy(prep_depth(Z, task)).to(dev)), a)
            err.append((((f - ft).view(n, -1, 3).norm(dim=-1)) * cm).mean(1).cpu().numpy()); ang.append(torch.rad2deg(torch.arccos((((flt.R * Rv).sum((1, 2)) - 1) / 2).clamp(-1, 1))).cpu().numpy())
        a = pi.act(f); u = a.double().cpu().numpy(); r = np.zeros(n)
        for e in range(n):
            for _ in range(C.ACTION_REPEAT): ts[e] = envs[e].step(u[e]); r[e] += ts[e].reward or 0.0
            S[e] = envs[e].physics.get_state().copy()
        rew.append(r); acts.append(u)
    out = dict(ret=np.sum(rew, 0), reward=np.stack(rew, 1), action=np.stack(acts, 1).astype(np.float32), view=view, eval_seed=ev)
    if not true: out.update(feature_error_cm=np.stack(err, 1), camera_error_deg=np.stack(ang, 1))
    return out


def main(a):
    out = C.run_dir(a.task, a.seed); ck = a.ckpt if os.path.isabs(a.ckpt) else f"{out}/{a.ckpt}"
    if a.mode == "dev": jobs = [(v, C.DEV_SEED) for v in (a.views or C.DEV_V)]; n = a.episodes or C.DEV_EPISODES; d = a.jobs or f"{(a.out or ck)[:-3]}_jobs{os.getpid()}"
    else: jobs = [(v, e) for e in (a.eval_seeds or C.FINAL_SEEDS) for v in (a.views or C.UNSEEN_V + C.TRAIN_V)]; n = a.episodes or C.FINAL_EPISODES; d = a.jobs or f"{out}/final_{os.path.basename(ck)[:-3].replace('policy_', '')}"
    if a.true: jobs = [(C.DEV_V[0], e) for _, e in jobs[:1]] if a.mode == "dev" else [(0, e) for e in (a.eval_seeds or C.FINAL_SEEDS)]   # no image: one view is enough
    os.makedirs(d, exist_ok=True); fn = lambda v, e: f"{d}/ev{e}_v{v:02d}.npz"
    tag = run_tag([ck] + ([] if a.true else [f"{out}/kpd.pt", f"{out}/wm.pt"]), method="ours", n=n, true=bool(a.true), T=C.T)
    if a.worker is None and ((a.workers > 1 and len(jobs) > 1) or a.gpus):
        me = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--jobs", d]; ps = []
        for i in range(min(a.workers, len(jobs))):
            g = {} if not a.gpus else dict(CUDA_VISIBLE_DEVICES=str(a.gpus[i % len(a.gpus)]), MUJOCO_EGL_DEVICE_ID=str(a.gpus[i % len(a.gpus)])); ps.append(subprocess.Popen(me + ["--worker", str(i)], env={**os.environ, **g}))
        if any([p.wait() for p in ps]): sys.exit("a rollout worker failed")
    else:
        for v, e in jobs:                                                       # take the next job nobody else works on; the lock disappears with its process
            lock = open(f"{d}/.ev{e}_v{v:02d}.lock", "w")
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: continue
            if reuse_ok(fn(v, e), tag): continue
            t0 = time.time(); r = episodes(a.task, a.seed, ck, v, e, n, a.true); np.savez_compressed(fn(v, e)[:-4] + ".part.npz", **r, run_tag=np.array(tag)); os.rename(fn(v, e)[:-4] + ".part.npz", fn(v, e))
            print(f"{a.task} s{a.seed} {a.mode} view {v:02d} seed {e}: return {r['ret'].mean():.1f} +- {r['ret'].std(ddof=1):.1f}" + ("" if a.true else f" | feature error {r['feature_error_cm'].mean():.2f} cm | camera error, last half {np.median(r['camera_error_deg'][:, C.T // 2:]):.1f} deg") + f" ({time.time() - t0:.0f} s)", flush=True)
        if a.worker is not None: return
    miss = [j for j in jobs if not reuse_ok(fn(*j), tag)]
    if miss: sys.exit(f"missing: {miss}")
    Z = [np.load(fn(*j)) for j in jobs]; m = float(np.mean([z["ret"].mean() for z in Z])); print(f"{a.task} s{a.seed} {a.mode}: mean return {m:.1f} over {len(jobs)} x {n} episodes", flush=True)
    if a.out: json.dump(dict(mean=m, per_view={f"{v}_{e}": float(z["ret"].mean()) for (v, e), z in zip(jobs, Z)}), open(a.out, "w"))
    if a.mode == "dev" and not a.jobs: shutil.rmtree(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("task"); p.add_argument("seed", type=int); p.add_argument("mode", choices=["dev", "final"]); p.add_argument("--ckpt", default="policy_best.pt"); p.add_argument("--out"); p.add_argument("--jobs"); p.add_argument("--worker", type=int)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--gpus", type=int, nargs="+"); p.add_argument("--views", type=int, nargs="+"); p.add_argument("--eval-seeds", type=int, nargs="+"); p.add_argument("--episodes", type=int); p.add_argument("--true", action="store_true"); main(p.parse_args())
