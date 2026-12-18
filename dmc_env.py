"""dm_control side: environments, agent keypoints, and the RGB-D renderer (used by make_data.py and rollout.py, so training and test images match)."""
import json
import mujoco, numpy as np
from dm_control import suite
from dm_control.mujoco.engine import MovableCamera
import config as C


def make_env(task, seed):
    c = C.TASKS[task]
    return suite.load(c["domain"], c["task"], task_kwargs={"random": seed})


def keypoint_defs(phys):
    """Keypoints = joints and link ends of the robot: both axis ends of capsules / cylinders, the centre of other geoms; points of different
    geoms closer than 1 cm are one point (= a joint). Returns dicts with the body, the body-fixed offset and the geoms that contain the point."""
    m, d, pts = phys.model, phys.data, []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0: continue
        gx, gR = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()
        bx, bR = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        ends = [gx - gR[:, 2] * m.geom_size[g, 1], gx + gR[:, 2] * m.geom_size[g, 1]] if int(m.geom_type[g]) in (3, 5) else [gx]
        for j, w in enumerate(ends):
            name = f"{m.id2name(g, 'geom')}{['_a', '_b'][j] if len(ends) == 2 else ''}"
            for p in pts:
                if np.linalg.norm(d.xpos[p["body"]] + d.xmat[p["body"]].reshape(3, 3) @ p["local"] - w) < 0.01:
                    p["geoms"].append(g); p["name"] += "|" + name; break
            else:
                pts.append(dict(name=name, body=b, local=bR.T @ (w - bx), geoms=[g]))
    for p in pts:  # geoms whose volume holds the point (+ 1 cm): a joint inside a neighbouring capsule counts as seen when that capsule is in front
        w = d.xpos[p["body"]] + d.xmat[p["body"]].reshape(3, 3) @ p["local"]
        p["contain"] = set(p["geoms"])
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == 0: continue
            q, sz, ty = d.geom_xmat[g].reshape(3, 3).T @ (w - d.geom_xpos[g]), m.geom_size[g], int(m.geom_type[g])
            if ty in (3, 5): inside = np.hypot(q[0], q[1]) <= sz[0] + 0.01 and abs(q[2]) <= sz[1] + (sz[0] if ty == 3 else 0) + 0.01
            elif ty == 6: inside = bool(np.all(np.abs(q) <= sz[:3] + 0.01))
            else: inside = np.linalg.norm(q) <= sz[0] + 0.01
            if inside: p["contain"].add(g)
    return pts


def defs_json(phys, pts):
    m = phys.model
    return json.dumps([dict(name=p["name"], body=m.id2name(p["body"], "body"), local=[round(float(x), 5) for x in p["local"]]) for p in pts])


GRID = 10


class Renderer:
    """Renders a saved physics state from view k or any (azimuth, elevation). One instance (one GL context) serves many episodes."""

    def __init__(self, task):
        self.task, self.c = task, C.TASKS[task]
        self.ph = ph = make_env(task, 0).physics
        with ph.reset_context():
            ph.data.qpos[:] = ph.model.qpos0; ph.data.qvel[:] = 0
        self.pts = keypoint_defs(ph); ph.model.vis.global_.offwidth = ph.model.vis.global_.offheight = C.N * GRID      # one large image holds GRID x GRID episodes
        self.cam = MovableCamera(ph, C.N, C.N)
        self.agent = {g for g in range(ph.model.ngeom) if int(ph.model.geom_bodyid[g]) != 0}

    def set_state(self, s):
        with self.ph.reset_context():
            self.ph.set_state(s)

    def lookat(self):
        """The point the camera looks at: the robot's centre of mass, or the rail centre for cartpole (as dm_control's default cameras)."""
        if self.c["track"]: return self.ph.named.data.subtree_com["torso"].copy()
        p = self.ph.named.data.xpos["cart"].copy(); p[0] = 0.0
        return p

    def points(self):
        d = self.ph.data
        return np.stack([d.xpos[p["body"]] + d.xmat[p["body"]].reshape(3, 3) @ p["local"] for p in self.pts])

    def rgbd(self, view):
        """-> rgb uint8 (64, 64, 3), depth float16 m (64, 64)"""
        az, el = C.VIEWS[view] if np.isscalar(view) else view
        self.cam.set_pose(self.lookat(), self.c["dist"], az, el)
        return self.cam.render().copy(), self.cam.render(depth=True).astype(np.float16)

    def label(self, depth):
        """after rgbd(): keypoints as (u, v, z) in px / px / m, and visible = 1, outside = 0, hidden by the robot = 2, hidden by something else = 3"""
        seg = self.cam.render(segmentation=True)[..., 0].copy()
        X = self.points(); h = np.c_[X, np.ones(len(X))] @ self.cam.matrix.T
        z = -h[:, 2]; uv = h[:, :2] / h[:, 2:3]; vis = np.zeros(len(X), np.uint8)
        for j, (u, v) in enumerate(uv):
            if z[j] <= 0 or not (0 <= u <= C.N - 1 and 0 <= v <= C.N - 1): continue
            a, b = int(round(v)), int(round(u)); occ = int(seg[a, b])
            hidden = z[j] - float(depth[a, b]) > 0.02 and occ not in self.pts[j]["contain"]
            vis[j] = (2 if occ in self.agent else 3) if hidden else 1
        return np.c_[uv, z].astype(np.float32), vis

    def single(self, states, view):
        """One state at a time through rgbd(), the path of the training images (bit-identical to them). Used by the rollouts unless config.FAST_RENDER.
        -> rgb (n, 64, 64, 3), depth (n, 64, 64), keypoints in the world (n, K, 3), look-at points (n, 3)"""
        I, Z, X, L = [], [], [], []
        for q in states:
            self.set_state(q); a, z = self.rgbd(view); I.append(a); Z.append(z); X.append(self.points()); L.append(self.lookat())
        return np.stack(I), np.stack(Z), np.stack(X), np.stack(L)

    def batch(self, states, view):
        """Images like set_state() + rgbd() for many states, read from the GPU once per GRID x GRID states (~6x faster). NOT identical: the pixels depend on the
        tile position (tile 0 = rgbd(), other tiles differ at ~0.05 % of the pixels, by up to 60 / 255 and metres of depth at edges; 12-18), so it is only used with config.FAST_RENDER.
        -> rgb (n, 64, 64, 3), depth (n, 64, 64), keypoints in the world (n, K, 3), look-at points (n, 3)"""
        ph, n = self.ph, C.N; az, el = C.VIEWS[view] if np.isscalar(view) else view; I, Z, X, L = [], [], [], []; g = ph.model.stat.extent; near, far = ph.model.vis.map.znear * g, ph.model.vis.map.zfar * g
        for i0 in range(0, len(states), GRID * GRID):
            S = states[i0:i0 + GRID * GRID]; w, h = n * GRID, n * ((len(S) - 1) // GRID + 1); rgb, dep = np.empty((h, w, 3), np.uint8), np.empty((h, w), np.float32)
            with ph.contexts.gl.make_current() as ctx:
                con = ph.contexts.mujoco.ptr
                for j, q in enumerate(S):
                    self.set_state(q); X.append(self.points()); L.append(self.lookat()); self.cam.set_pose(L[-1], self.c["dist"], az, el); self.cam.update()
                    ctx.call(mujoco.mjr_render, mujoco.MjrRect(n * (j % GRID), n * (j // GRID), n, n), self.cam.scene.ptr, con)
                ctx.call(mujoco.mjr_readPixels, rgb, dep, mujoco.MjrRect(0, 0, w, h), con)
            dep = near / (1 - dep * (1 - near / far)); cut = lambda a: [a[n * (j // GRID):n * (j // GRID + 1), n * (j % GRID):n * (j % GRID + 1)][::-1] for j in range(len(S))]; I += cut(rgb); Z += cut(dep)
        return np.stack(I), np.stack(Z).astype(np.float16), np.stack(X), np.stack(L)
