"""Settings shared by every step of the DMC "Ours" pipeline (one place for paths, tasks, views and constants).

Pipeline: KP-D (RGB-D keypoint detector) -> multi-view fusion + detector-error bank -> GDMC (GRU world model + camera head)
          -> demos replayed through the deployed pipeline -> MLP policy -> closed-loop rollouts.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DMC_OURS_DATA", f"{ROOT}/data")   # demos, images, labels
RUNS = os.environ.get("DMC_OURS_RUNS", f"{ROOT}/runs")   # checkpoints, logs, results
for _k, _d in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
    os.environ.setdefault(_k, f"{ROOT}/runs/.cache/{_d}")   # torch.compile loads shared objects from here; /tmp may forbid that

# ------------------------------------------------------------------ tasks
# dist = camera distance (m) used when the images were rendered; track = the camera follows the robot's centre of mass
TASKS = {
    "cartpole-swingup": dict(domain="cartpole", task="swingup", dist=4.0, track=False, adim=1),
    "cheetah-run":      dict(domain="cheetah",  task="run",     dist=3.0, track=True,  adim=6),
    "walker-walk":      dict(domain="walker",   task="walk",    dist=2.8, track=True,  adim=6),
    "hopper-stand":     dict(domain="hopper",   task="stand",   dist=2.8, track=True,  adim=4),
}
MAIN_TASKS = ("cartpole-swingup", "walker-walk", "hopper-stand")   # the paper's DMC tasks (user 12-18: hopper-stand replaces cheetah-run; cheetah data kept)
ACTION_REPEAT = 2      # physics control steps per decision
T = 200                # decisions per episode, for demos, dev rollouts and the final test
HIST = 8               # the policy sees the last HIST decisions (features) and its last HIST - 1 commands, the same for every method
N = 64                 # image size (px)
FAST_RENDER = False    # rollouts render one state at a time = the training images' path; True = tiled batch() (~6x faster, pixels depend on the tile, never for reported runs)

# ------------------------------------------------------------------ cameras: 25 views = azimuth x elevation (MuJoCo free camera, degrees)
AZ, EL = (30.0, 60.0, 90.0, 120.0, 150.0), (-5.0, -15.0, -25.0, -35.0, -45.0)
VIEWS = [(a, e) for e in EL for a in AZ]
TRAIN_V = (0, 2, 6, 8, 18, 20, 22, 24)                   # training views, also the "seen" views of the final test
DEV_V = (4, 16)                                          # never used to fit a network; detector-error bank and dev rollouts
UNSEEN_V = (1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23)

# ------------------------------------------------------------------ geometry
# Lengths are multiplied by CAM_DIST / dist, so every task is seen from the same distance as in the robosuite experiments and all length
# constants below (2 cm, 1.5 cm, Huber 1 cm, ...) keep their robosuite values. Images do not change.
CAM_DIST = 0.71
FAR = 2 * CAM_DIST     # depth is clipped here: the sky is > 60 m away and would dominate the image's median depth
F_PX = 0.5 * N / np.tan(np.deg2rad(45) / 2)              # focal length in px (fovy 45 deg)
C0 = (N - 1) / 2
R_PT = 0.015           # keypoint radius for the heatmap target


def scale(task):
    return CAM_DIST / TASKS[task]["dist"]


def cam_R(az, el):
    """Camera rotation (columns = image right, image up, backwards) in the world axes, for MuJoCo free-camera angles in degrees."""
    a, e = np.deg2rad(az), np.deg2rad(el)
    back = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([np.sin(a), -np.cos(a), 0.0])
    return np.stack([right, np.cross(back, right), back], 1)


def is_val(demo_id):
    return demo_id % 10 == 5   # 10 % of the demos: every "stop when validation stops improving" rule uses these


def run_dir(task, seed):
    d = f"{RUNS}/{task}/s{seed}"
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ evaluation
DEV_EPISODES = 100                 # per dev view
FINAL_EPISODES = 30                # per view and evaluation seed
FINAL_SEEDS = (15, 16, 17)
DEV_SEED = 4


def env_seed(eval_seed, episode):
    """Environment seeds of the rollouts; disjoint from the demo seeds (100000 + demo id)."""
    return 10_000_000 + eval_seed * 100_000 + episode
