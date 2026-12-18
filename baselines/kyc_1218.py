"""KYC baseline for DMC: "Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning" (Jiang et al., ICRA 2026), code CamPoseOpensource.
The camera pose is the TRUE pose in training and at test (original structure; privileged, stated in the paper table).
  Plücker map  per pixel (moment o x d, direction d) of the ray through the pixel centre (u, v in 0..63, C0 = 31.5, F_PX of fovy 45), in look-at-relative
               coordinates (origin = the point the camera looks at, which follows the robot for walker / hopper; lengths scaled like every length of this repo):
               camera at o = CAM_DIST x back, d = cam_R (+-(u - C0) / F_PX, -(v - C0) / F_PX, -1). One fixed map per view. (KYC's robosuite grid adds 0.5
               twice; that convention is NOT copied: check() verifies the rays against the stored keypoints.)
  variant early (= our robosuite KYC port; NO default: KYC_VARIANT / cfg must name it, DMC_SETUP [5]): KYC dp.py RgbEncoder: ResNet18 from scratch, conv1 widened to 10 channels (RGB in [0, 1] + depth +
               Plücker 6), BatchNorm -> GroupNorm(C // 16), SpatialSoftmax 32 keypoints, Linear 64 + ReLU; KYC random crop (side ~ U{51..64}, nearest
               resize to 64, per sample, training only)
  variant late (DMC_SETUP [5] text, = KYC's ACT backbone "late_imagenet"): ResNet18 ImageNet with FrozenBatchNorm on RGB-D (conv1 widened: RGB weights
               copied, depth weights 0; RGB ImageNet-normalised), a separate Plücker CNN (5 stride-2 convs + FrozenBatchNorm, 512 channels), concatenated
               (1024 x 2 x 2 at 64 px), 1 x 1 input_proj to 64 channels, flattened (4 x 64)
  learning rate  KYC trains encoder and policy with ONE learning rate (dp and act alike) -> the encoder stays in the MLP's group (policy.LR)
  -> Linear to 64 (FEAT) as every adapter.
  shared augmentation (12-18 final): KYC is given the TRUE pose, so a training image changed by the shared augmentation gets the Plücker map of the VIRTUAL
               camera that sees it: c2w' = shared_aug_dmc_1218.virtual_c2w (orbit about the pivot), principal point shifted by the image shift (rays of the padded
               border = the analytic camera rays); the occluder does not move the camera. plucker_virtual(identity camera) == plucker_dmc (smoke check)."""
import os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C
from baselines.bl_common_1218 import Adapter, FEAT
from baselines import shared_aug_dmc_1218 as SAD


def plucker_dmc(view):
    """-> (6, N, N) float32: moment (3) then direction (3) of the ray through each pixel centre, look-at-relative world axes"""
    R = C.cam_R(*C.VIEWS[view]); o = C.CAM_DIST * R[:, 2]
    u, v = np.meshgrid(np.arange(C.N, dtype=np.float64), np.arange(C.N, dtype=np.float64), indexing="xy")
    d = np.stack([(u - C.C0) / C.F_PX, -(v - C.C0) / C.F_PX, -np.ones_like(u)], -1) @ R.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.concatenate([np.cross(np.broadcast_to(o, d.shape), d), d], -1).transpose(2, 0, 1).astype(np.float32)


def check(task, n_demo=20):
    """the ray of each visible keypoint's (u, v) passes through its 3-D point (look-at-relative, scaled); centre ray = optical axis; map = formula at integer pixels"""
    from common import Demos, load_view
    D = Demos(task); out = []
    for v in (0, 4, 12, 16, 24):
        R = C.cam_R(*C.VIEWS[v]); o = C.CAM_DIST * R[:, 2]; _, _, kp, vis, _ = load_view(task, v, np.arange(n_demo)) if v in C.TRAIN_V + C.DEV_V else (None,) * 5
        pm = plucker_dmc(v); ctr = pm[3:, 31, 31] + pm[3:, 32, 32] + pm[3:, 31, 32] + pm[3:, 32, 31]; ctr /= np.linalg.norm(ctr); ax = np.degrees(np.arccos(np.clip(ctr @ -R[:, 2], -1, 1)))
        if kp is None: out.append(f"view {v:02d}: centre ray vs optical axis {ax:.2e} deg (no stored images: unseen)"); continue
        u_, w_ = kp[..., 0][vis], kp[..., 1][vis]; X = D.X[:n_demo][vis]
        d = np.stack([(u_ - C.C0) / C.F_PX, -(w_ - C.C0) / C.F_PX, -np.ones_like(u_)], -1) @ R.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
        dist = np.linalg.norm(np.cross(X - o, d), axis=-1)                                  # point-to-ray distance (scaled m)
        m_ = np.cross(np.broadcast_to(o, d.shape), d); mom = np.abs(np.cross(X, d) - m_).max()   # Plücker moment is the same for any point on the ray
        out.append(f"view {v:02d}: {len(X)} visible keypoints, point-to-ray distance max {dist.max() * 100:.4f} cm (median {np.median(dist) * 100:.4f}), moment check {mom:.1e}, centre ray vs optical axis {ax:.2e} deg")
    return out


def _replace_submodules(root_module, predicate, func):   # = KYC dp.py / diffusion_policy replace_submodules
    if predicate(root_module): return func(root_module)
    for *parents, k in [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]:
        parent = root_module.get_submodule(".".join(parents)) if len(parents) > 0 else root_module
        src = parent[int(k)] if isinstance(parent, nn.Sequential) else getattr(parent, k); tgt = func(src)
        if isinstance(parent, nn.Sequential): parent[int(k)] = tgt
        else: setattr(parent, k, tgt)
    return root_module


class SpatialSoftmaxKYC(nn.Module):                      # = KYC dp.py SpatialSoftmax (num_kp 32)
    def __init__(s, input_shape, num_kp=32):
        super().__init__(); c, h, w = input_shape; s._h, s._w, s._k = h, w, num_kp; s.nets = nn.Conv2d(c, num_kp, kernel_size=1)
        px, py = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        s.register_buffer("pos_grid", torch.cat([torch.from_numpy(px.reshape(h * w, 1)).float(), torch.from_numpy(py.reshape(h * w, 1)).float()], 1))
    def forward(s, x):
        return (F.softmax(s.nets(x).reshape(-1, s._h * s._w), dim=-1) @ s.pos_grid).view(-1, s._k, 2)


def random_crop_nearest(x, smin):                        # = KYC utils.RandomCrop per sample (side ~ randint(smin, S), nearest resize back to S)
    B, Cc, H, W = x.shape; d = x.device; s = torch.randint(smin, H + 1, (B,), device=d)
    top = (torch.rand(B, device=d) * (H - s + 1).float()).floor().long(); left = (torch.rand(B, device=d) * (W - s + 1).float()).floor().long()
    src = (torch.arange(H, device=d).float()[None] * (s[:, None].float() / H)).floor().long(); rows, cols = top[:, None] + src, left[:, None] + src
    return x[torch.arange(B, device=d)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()


class KYC(Adapter):
    method = "kyc"
    uses_pose = True

    def __init__(s, variant=None, rebuild=False):
        assert variant in ("early", "late"), f"KYC variant must be 'early' or 'late', got {variant!r} (DMC_SETUP_1218.txt [5])"
        super().__init__(); s.cfg = dict(variant=variant); s.variant = variant
        s.register_buffer("plk", torch.tensor(np.stack([plucker_dmc(v) for v in range(len(C.VIEWS))])))   # (25, 6, N, N)
        s.register_buffer("camR", torch.tensor(np.stack([C.cam_R(*vw) for vw in C.VIEWS]), dtype=torch.float64), persistent=False)   # for the virtual camera (not in checkpoints)
        if variant == "early":
            m = torchvision.models.resnet18(weights=None)
            m.conv1 = nn.Conv2d(10, m.conv1.out_channels, kernel_size=m.conv1.kernel_size, stride=m.conv1.stride, padding=m.conv1.padding, bias=False)
            s.backbone = _replace_submodules(nn.Sequential(*(list(m.children())[:-2])), lambda x: isinstance(x, nn.BatchNorm2d), lambda x: nn.GroupNorm(max(1, x.num_features // 16), x.num_features))
            with torch.no_grad(): fs = tuple(s.backbone(torch.zeros(1, 10, C.N, C.N)).shape[1:])
            s.pool = SpatialSoftmaxKYC(fs, 32); s.proj = nn.Sequential(nn.Linear(64, 64), nn.ReLU()); s.head = nn.Linear(64, FEAT)
        elif variant == "late":
            from torchvision.ops.misc import FrozenBatchNorm2d
            m = torchvision.models.resnet18(weights=None if rebuild else torchvision.models.ResNet18_Weights.IMAGENET1K_V1, norm_layer=FrozenBatchNorm2d)
            w = m.conv1.weight.data; c1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad(): c1.weight.zero_(); c1.weight[:, :3] = w
            m.conv1 = c1; s.resnet = nn.Sequential(*list(m.children())[:-2])
            L = lambda a, b, k, st, p: [nn.Conv2d(a, b, kernel_size=k, stride=st, padding=p, bias=False), FrozenBatchNorm2d(b), nn.ReLU(inplace=True)]
            s.plucker_encoder = nn.Sequential(*L(6, 64, 7, 2, 3), *L(64, 128, 3, 2, 1), *L(128, 256, 3, 2, 1), *L(256, 512, 3, 2, 1), *L(512, 512, 3, 2, 1))
            with torch.no_grad(): a_, b_ = s.resnet(torch.zeros(1, 4, C.N, C.N)).shape, s.plucker_encoder(torch.zeros(1, 6, C.N, C.N)).shape
            assert a_[2:] == b_[2:], (a_, b_)
            s.input_proj = nn.Conv2d(1024, 64, kernel_size=1); s.head = nn.Linear(64 * a_[2] * a_[3], FEAT); s._fm = tuple(a_[1:])
            s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        else: raise ValueError(variant)

    def plucker_virtual(s, vid, cam):
        """Plücker map (B, 6, N, N) of the shared augmentation's virtual camera: = plucker_dmc with c2w' = virtual_c2w(c2w, R, zc) and pixel u -> u - dx, v -> v - dy"""
        R0 = s.camR[vid]; c2w = torch.eye(4, dtype=torch.float64, device=R0.device)[None].repeat(len(vid), 1, 1); c2w[:, :3, :3] = R0; c2w[:, :3, 3] = C.CAM_DIST * R0[:, :, 2]
        cv = SAD.virtual_c2w(c2w, cam["R"].double(), cam["zc"].double())
        v_, u_ = torch.meshgrid(torch.arange(C.N, dtype=torch.float64, device=R0.device), torch.arange(C.N, dtype=torch.float64, device=R0.device), indexing="ij")
        uu = u_[None] - cam["dx"].double()[:, None, None]; vv = v_[None] - cam["dy"].double()[:, None, None]
        d = torch.stack([(uu - C.C0) / C.F_PX, -(vv - C.C0) / C.F_PX, -torch.ones_like(uu)], -1); d = torch.einsum("bij,bhwj->bhwi", cv[:, :3, :3], d); d = d / torch.linalg.norm(d, dim=-1, keepdim=True)
        o = cv[:, None, None, :3, 3].expand_as(d); return torch.cat([torch.cross(o, d, dim=-1), d], -1).permute(0, 3, 1, 2).float()

    def encode(s, rgb01, dep, vid, cam=None):
        P = s.plk[vid] if cam is None else s.plucker_virtual(vid, cam)
        if s.variant == "early":
            x = torch.cat([rgb01, dep, P], 1)
            if s.training: x = random_crop_nearest(x, int(C.N * 0.8))
            return s.head(s.proj(s.pool(s.backbone(x)).flatten(1)))
        x = torch.cat([(rgb01 - s.mean) / s.std, dep], 1)
        return s.head(s.input_proj(torch.cat([s.resnet(x), s.plucker_encoder(P)], 1)).flatten(1))


def make(task, rebuild=False, **cfg):
    return KYC(rebuild=rebuild, **cfg)


if __name__ == "__main__":
    for line in check(sys.argv[1]): print(line)
