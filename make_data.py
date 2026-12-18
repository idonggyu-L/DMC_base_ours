"""Images and keypoint labels from saved demo states.

demos file (data/<task>/demos.hdf5), N demos of T decisions:
  ids (N), state (N, T + 1, S), action (N, T, A) = the executed command, action_label (N, T, A) = what the policy should imitate, reward (N, T),
  X (N, T + 1, K, 3) keypoints in the world (m), look (N, T + 1, 3) the point the camera looks at
view files (data/<task>/view_XX.hdf5): rgb (N, T + 1, 64, 64, 3), depth (N, T + 1, 64, 64) float16 m, kp (N, T + 1, K, 3) = u, v, z, vis (N, T + 1, K)

usage: MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<g> python make_data.py <task> render [view ...]      images + labels (default: 8 training + 2 dev views)
       MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<g> python make_data.py <task> check                  re-render 5 demos x 5 steps per view, compare with the files
       MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<g> python make_data.py <task> pathcmp                training render path rgbd() vs rollout path batch() on the same states
       MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<g> python make_data.py <task> ref | checkref         ref: write 4 frames of all 25 views to data/<task>/render_ref.npz (NOT in git:
                                                                                                each server writes its own); checkref: re-render them on another machine and compare
"""
import hashlib, os, sys, time
import h5py, numpy as np
import config as C


def render(task, views):
    from dmc_env import Renderer, defs_json
    R = Renderer(task); D = f"{C.DATA}/{task}"; src = h5py.File(f"{D}/demos.hdf5", "r"); S = src["state"][()]; n, t1, K = S.shape[0], S.shape[1], len(R.pts)
    md5 = hashlib.md5(open(f"{D}/demos.hdf5", "rb").read()).hexdigest()
    for v in views:
        out = f"{D}/view_{v:02d}.hdf5"; t0 = time.time()
        if os.path.exists(out):                                                                 # finished views are kept only if they belong to these demos; an interrupted view (.part) starts again
            with h5py.File(out, "r") as f:
                ok = f.attrs.get("task") == task and int(f.attrs.get("view", -1)) == v and f["rgb"].shape[:2] == (n, t1) and f["kp"].shape[2] == K
                old = f.attrs.get("demos_md5"); ok = ok and (old is None or old == md5)
            if not ok: sys.exit(f"{out} exists but does not match data/{task}/demos.hdf5 (task, view, shape or demos_md5): move it away and render again")
            print(f"{out} exists and matches, skipped" + ("" if old else " (made before demos_md5 was recorded)"), flush=True); continue
        with h5py.File(out + ".part", "w") as f:
            kw = dict(compression="gzip", compression_opts=4, shuffle=True)
            rgb = f.create_dataset("rgb", (n, t1, C.N, C.N, 3), "uint8", chunks=(1, 16, C.N, C.N, 3), **kw); dep = f.create_dataset("depth", (n, t1, C.N, C.N), "float16", chunks=(1, 16, C.N, C.N), **kw)
            kp, vis = np.zeros((n, t1, K, 3), np.float32), np.zeros((n, t1, K), np.uint8)
            for i in range(n):
                I, Z = [], []
                for t in range(t1):
                    R.set_state(S[i, t]); a, z = R.rgbd(v); kp[i, t], vis[i, t] = R.label(z); I.append(a); Z.append(z)
                rgb[i], dep[i] = np.stack(I), np.stack(Z)
            f["kp"], f["vis"] = kp, vis; f.attrs.update(task=task, view=v, azimuth=C.VIEWS[v][0], elevation=C.VIEWS[v][1], keypoints=defs_json(R.ph, R.pts), demos_md5=md5)
        os.rename(out + ".part", out); print(f"{task} view {v:02d}: {n} demos, visible {100 * (vis == 1).mean():.1f} % ({time.time() - t0:.0f} s)", flush=True)


def check(task):
    """bit-exact comparison with this machine's renderer; also checks the camera convention of config.cam_R and the stored keypoints"""
    from dmc_env import Renderer
    R = Renderer(task); D = f"{C.DATA}/{task}"; src = h5py.File(f"{D}/demos.hdf5", "r"); S = src["state"]; n, t1 = S.shape[:2]; bad = tot = 0; dmax = px = ex = 0.0
    for v in C.TRAIN_V + C.DEV_V:
        f = h5py.File(f"{D}/view_{v:02d}.hdf5", "r"); Rv = C.cam_R(*C.VIEWS[v])
        for i in np.linspace(0, n - 1, 5).astype(int):
            for t in np.linspace(0, t1 - 1, 5).astype(int):
                R.set_state(S[i, t]); a, z = R.rgbd(v); kp, vis = R.label(z); A, Z = f["rgb"][i, t], f["depth"][i, t]; tot += 1
                bad += not (np.array_equal(a, A) and np.array_equal(z, Z) and np.array_equal(vis, f["vis"][i, t])); dmax = max(dmax, np.abs(a.astype(int) - A).max())
                q = (src["X"][i, t] - src["look"][i, t]) @ Rv; q[:, 2] -= C.TASKS[task]["dist"]
                uv = np.stack([C.C0 + C.F_PX * q[:, 0] / -q[:, 2], C.C0 - C.F_PX * q[:, 1] / -q[:, 2]], -1); px = max(px, np.abs(uv - f["kp"][i, t, :, :2]).max()); ex = max(ex, np.abs(R.points() - src["X"][i, t]).max())
    print(f"{task}: {tot} frames re-rendered, {bad} differ (largest colour difference {dmax:.0f} / 255) | camera convention error {px:.4f} px | keypoint error {ex:.1e} m")
    return bad


def ref(task, write):
    from dmc_env import Renderer
    R = Renderer(task); p = f"{C.DATA}/{task}/render_ref.npz"; S = h5py.File(f"{C.DATA}/{task}/demos.hdf5", "r")["state"]; st = S[0][np.linspace(0, S.shape[1] - 1, 4).astype(int)] if write else np.load(p)["state"]; I, Z = [], []
    for q in st:
        for v in range(len(C.VIEWS)): R.set_state(q); a, z = R.rgbd(v); I.append(a); Z.append(z)
    I, Z = np.stack(I), np.stack(Z)
    if write: assert not os.path.exists(p), f"{p} exists"; np.savez_compressed(p, state=st, rgb=I, depth=Z); print(f"{p}: {len(I)} frames"); return 0
    z = np.load(p); d = np.abs(I.astype(int) - z["rgb"]); ds = C.scale(task); e = np.abs(np.minimum(Z.astype(np.float32) * ds, C.FAR) - np.minimum(z["depth"].astype(np.float32) * ds, C.FAR)) / ds * 100
    n = int(((d.reshape(len(I), -1).max(1) > 0) | (e.reshape(len(I), -1).max(1) > 0)).sum()); print(f"{task}: {len(I)} frames, {n} differ from the training machine | colour: largest difference {d.max()} / 255, pixels that differ {100 * (d.max(-1) > 0).mean():.3f} % | depth: largest difference {e.max():.2f} cm, 99.9 % of the pixels within {np.percentile(e, 99.9):.3f} cm")
    return n


def pathcmp(task):
    """diagnostic of config.FAST_RENDER: training images and default rollouts use rgbd() (one state at a time); batch() (many states in one image) differs by tile position"""
    from dmc_env import Renderer
    R = Renderer(task); S = h5py.File(f"{C.DATA}/{task}/demos.hdf5", "r")["state"]; st = np.concatenate([S[i][::20] for i in range(0, S.shape[0], 100)]); nd = tot = 0; dmax = 0; emax = 0.0
    for v in C.TRAIN_V + C.DEV_V + C.UNSEEN_V:
        I, Z, _, _ = R.batch(st, v)
        for q, a0, z0 in zip(st, I, Z):
            R.set_state(q); a, z = R.rgbd(v); d = np.abs(a.astype(int) - a0); nd += int((d.max(-1) > 0).sum()); tot += d.shape[0] * d.shape[1]; dmax = max(dmax, int(d.max()))
            emax = max(emax, float(np.abs(np.minimum(z.astype(np.float32), C.FAR / C.scale(task)) - np.minimum(z0.astype(np.float32), C.FAR / C.scale(task))).max()) * 100)
    print(f"{task}: rgbd() vs batch() on {len(st)} states x 25 views: pixels that differ {100 * nd / tot:.3f} %, largest colour difference {dmax} / 255, largest depth difference {emax:.2f} cm")
    return 0


if __name__ == "__main__":
    task, mode = sys.argv[1], sys.argv[2]
    if mode == "render": render(task, [int(v) for v in sys.argv[3:]] or list(C.TRAIN_V + C.DEV_V))
    elif mode in ("ref", "checkref"): sys.exit(1 if ref(task, mode == "ref") else 0)
    elif mode == "pathcmp": sys.exit(pathcmp(task))
    else: sys.exit(1 if check(task) else 0)
