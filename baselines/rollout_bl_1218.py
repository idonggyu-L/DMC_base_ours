"""Closed-loop evaluation of a DMC baseline (= rollout.py for Ours: same environments, seeds, views, episodes, renderer path, job files and locks).
The policy's inputs are the RGB-D image of the test camera, its own past commands and, for KYC only, the test camera's true pose (Plücker map, privileged as in KYC).
  dev    views 04, 16 x 100 episodes (evaluation seed 4)
  final  8 seen + 15 unseen views x 30 episodes x evaluation seeds 15, 16, 17 -> runs/<task>/s<seed>/<method>/final_last/ev<seed>_v<view>.npz (resumable: an existing
         file is reused only if its run_tag = md5 of the policy checkpoint + setting matches; another tag stops the run)
usage: MUJOCO_GL=egl python baselines/rollout_bl_1218.py <method> <task> <seed> dev|final [--ckpt policy_last.pt] [--workers 2] [--gpus 0 1] [--views ..] [--eval-seeds ..]"""
import argparse, fcntl, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C
import numpy as np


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


def episodes(method, task, seed, ckpt, view, ev, n):
    import torch, rollout as RO
    from common import dev, prep_depth
    from dmc_env import Renderer
    from baselines.bl_common_1218 import BLPolicy
    assert np.isscalar(view), "baselines take a view id (KYC needs its pose)"
    R = RO._keep[task] = RO._keep.get(task) or Renderer(task); envs = [RO.seeded_env(task, e, C.env_seed(ev, e)) for e in range(n)]; ts = [e.reset() for e in envs]; S = [e.physics.get_state().copy() for e in envs]
    pi = BLPolicy(ckpt); vid = torch.full((n,), int(view), device=dev); rew, acts = [], []
    for t in range(C.T):
        I, Z, _, _ = (R.batch if C.FAST_RENDER else R.single)(S, view)
        rgb = torch.from_numpy(I).to(dev).permute(0, 3, 1, 2).float() / 255.0; dep = torch.from_numpy(prep_depth(Z, task)).to(dev)[:, None].float()
        u = pi.act(rgb, dep, vid).double().cpu().numpy(); r = np.zeros(n)
        for e in range(n):
            for _ in range(C.ACTION_REPEAT): ts[e] = envs[e].step(u[e]); r[e] += ts[e].reward or 0.0
            S[e] = envs[e].physics.get_state().copy()
        rew.append(r); acts.append(u)
    return dict(ret=np.sum(rew, 0), reward=np.stack(rew, 1), action=np.stack(acts, 1).astype(np.float32), view=view, eval_seed=ev, method=method)


def main(a):
    from baselines.bl_common_1218 import bl_dir
    out = bl_dir(a.task, a.seed, a.method); ck = a.ckpt if os.path.isabs(a.ckpt) else f"{out}/{a.ckpt}"
    if a.mode == "dev": jobs = [(v, C.DEV_SEED) for v in (a.views or C.DEV_V)]; n = a.episodes or C.DEV_EPISODES; d = a.jobs or f"{(a.out or ck)[:-3]}_jobs{os.getpid()}"
    else: jobs = [(v, e) for e in (a.eval_seeds or C.FINAL_SEEDS) for v in (a.views or C.UNSEEN_V + C.TRAIN_V)]; n = a.episodes or C.FINAL_EPISODES; d = a.jobs or f"{out}/final_{os.path.basename(ck)[:-3].replace('policy_', '')}"
    os.makedirs(d, exist_ok=True); fn = lambda v, e: f"{d}/ev{e}_v{v:02d}.npz"
    tag = run_tag([ck], method=a.method, n=n, T=C.T)                        # the policy checkpoint holds the whole network (encoder included)
    if a.worker is None and ((a.workers > 1 and len(jobs) > 1) or a.gpus):
        me = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--jobs", d]; ps = []
        for i in range(min(a.workers, len(jobs))):
            g = {} if not a.gpus else dict(CUDA_VISIBLE_DEVICES=str(a.gpus[i % len(a.gpus)]), MUJOCO_EGL_DEVICE_ID=str(a.gpus[i % len(a.gpus)])); ps.append(subprocess.Popen(me + ["--worker", str(i)], env={**os.environ, **g}))
        if any([p.wait() for p in ps]): sys.exit("a rollout worker failed")
    else:
        for v, e in jobs:
            lock = open(f"{d}/.ev{e}_v{v:02d}.lock", "w")
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: continue
            if reuse_ok(fn(v, e), tag): continue
            t0 = time.time(); r = episodes(a.method, a.task, a.seed, ck, v, e, n); np.savez_compressed(fn(v, e)[:-4] + ".part.npz", **r, run_tag=np.array(tag)); os.rename(fn(v, e)[:-4] + ".part.npz", fn(v, e))
            print(f"{a.method} {a.task} s{a.seed} {a.mode} view {v:02d} seed {e}: return {r['ret'].mean():.1f} +- {r['ret'].std(ddof=1) if n > 1 else 0:.1f} ({time.time() - t0:.0f} s)", flush=True)
        if a.worker is not None: return
    miss = [j for j in jobs if not reuse_ok(fn(*j), tag)]
    if miss: sys.exit(f"missing: {miss}")
    Z = [np.load(fn(*j)) for j in jobs]; m = float(np.mean([z["ret"].mean() for z in Z])); print(f"{a.method} {a.task} s{a.seed} {a.mode}: mean return {m:.1f} over {len(jobs)} x {n} episodes", flush=True)
    if a.out: json.dump(dict(mean=m, per_view={f"{v}_{e}": float(z["ret"].mean()) for (v, e), z in zip(jobs, Z)}), open(a.out, "w"))
    if a.mode == "dev" and not a.jobs: shutil.rmtree(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("method"); p.add_argument("task"); p.add_argument("seed", type=int); p.add_argument("mode", choices=["dev", "final"]); p.add_argument("--ckpt", default="policy_last.pt"); p.add_argument("--out"); p.add_argument("--jobs"); p.add_argument("--worker", type=int)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--gpus", type=int, nargs="+"); p.add_argument("--views", type=int, nargs="+"); p.add_argument("--eval-seeds", type=int, nargs="+"); p.add_argument("--episodes", type=int); main(p.parse_args())
