"""ReViWo baseline for DMC: "Learning View-invariant World Models for Visual Robotic Manipulation" (ICLR 2025). = our robosuite RGB-D ReViWo
(ReViWo_rgbd_1214: tokenizer_main_rgbd_1215 + rgbd_trainer_1215, policy = vila-code/scripts/reviwo_backbone_1214) on the DMC data; model / loss code =
baselines/third_party/reviwo (verbatim copies, see its README_1218.txt).
  tokenizer  MultiViewBetaVAE = configs/config.yaml "defaults" + img 64, patch 8 (64 tokens), in_channels 4 (RGB + depth), codebook embed_dim 128 (view and
             latent); the constructor gets the official positional arguments (init_model quirk kept: use_view_vq = False, is_view_ae = True, latent VQ 512 codes
             with k-means init on the first training batch)
  batch      batch_size 8 frames x camera_num 8 of the 10 views (drawn without replacement, the same 8 views for the whole batch), frames uniform over all
             demos and frames 0 .. T (= rgbd_hdf5_1215._batch); RGB x / 127.5 - 1, depth raw (the sampler stores (d + 1) * 127.5 -> d after x / 127.5 - 1)
  loss       MultiViewViTTrainer.get_loss, verbatim (third_party/reviwo/loss_1218.py): reconstruction + 2 x shuffled-latent / shuffled-view / shuffled-both
             (Weighted_MSE) + 0.25 VQ + 0.5 / 0.1 latent / view consistency + 0.5 / 0.1 latent / view contrastive
  training   the OFFICIAL fixed schedule (12-18 user: baselines use their official fixed counts; the plateau rule is for Ours only) = MultiViewViTTrainer.train
             with configs/config.yaml, as the robosuite ReViWo-SA run (rgbd_trainer_sa_1218: num_epoch 1000 x 100 batches = 100,000 steps = lr_num_step):
             Adam lr 3e-4, no warm-up, LambdaLR get_lr_lambda(3e-4, 3e-5, 100000) stepped once per 100-batch epoch with the step count (lr 3e-4 x 0.1 **
             (100 floor((step - 1) / 100) / 100000)); eval error = mean get_loss over 100 FIXED batches of the training frames at step 1 and every 2000
             steps (eval_step); the tokenizer kept = the weights at the lowest eval error (official best-model checkpoint). Our eval batches use a fixed
             random state for get_loss's shuffles (forked RNG: the same value every check, training random stream untouched)
  policy     frozen tokenizer (eval mode, no gradient) -> VQ-quantised view-invariant latent z_l (64 tokens x 128) flattened -> Linear 8192 -> 64 (= robomimic
             VisualCore of the robosuite runs) + the common MLP. The tokenizer always runs in fp32 (BL_AMP does not touch it: VQ argmin)
usage: python baselines/reviwo_1218.py tokenizer <task> <seed> [max_steps]     -> runs/<task>/s<seed>/reviwo/tokenizer.pt   (BL_CAP = number of demos, smoke)"""
import os, sys, copy, time, math, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config as C
from baselines.bl_common_1218 import Adapter, FEAT, Frames, bl_dir, SAON
from baselines.third_party.reviwo.configs import Config
from baselines.third_party.reviwo.models.multiview_vae import MultiViewBetaVAE
from baselines.third_party.reviwo.loss_1218 import ReViWoLoss
from common import Log, dev

TOK_CFG = f"{HERE}/third_party/reviwo/config.yaml"
STEPS, EPOCH_B, EVAL_STEP, NMONB, LR_FINAL, LR_NSTEP = 100_000, 100, 2000, 100, 3e-5, 100_000    # official: config.yaml eval_step 2000, 100 eval batches,
                                                                                                    # final_lr 3e-5, lr_num_step 1e5; 100 batches per epoch (world_size)


def lr_factor(step, lr0):                   # = common/trainers/base_trainer.get_lr_lambda at the last epoch boundary (scheduler.step(timestep) after each 100 batches)
    e = EPOCH_B * ((step - 1) // EPOCH_B); return (LR_FINAL / lr0) ** (e / LR_NSTEP) if e < LR_NSTEP else LR_FINAL / lr0


def tok_config():
    import yaml
    d = dict(yaml.safe_load(open(TOK_CFG))["defaults"]); d.update(img_size=C.N, patch_size=8, in_channels=4)
    d["view_cb_config"] = dict(d["view_cb_config"], embed_dim=128); d["latent_cb_config"] = dict(d["latent_cb_config"], embed_dim=128)
    return Config(d)


def make_tok(c):
    return MultiViewBetaVAE(c.view_encoder_config, c.latent_encoder_config, c.decoder_config, c.view_cb_config, c.latent_cb_config, c.img_size, c.patch_size,
                            c.fusion_style, c.use_latent_vq, c.use_view_vq, c.is_view_ae, in_channels=4)     # = rgbd_trainer_1214.init_model (positional quirk kept)


def tok_batch(fr, g, B, A, aug=False):
    """(1, B, A, 4, 64, 64) in the ReViWo sampler convention: RGB 0..255, depth channel (d + 1) * 127.5. aug: the shared augmentation with one virtual
    camera per camera SLOT (ReViWo's losses assume slot j = the same camera in every sample of the batch): group = slot, its B frames share it"""
    cams = torch.rand(len(fr.views), generator=g, device=dev).argsort()[:A]
    i = torch.randint(0, fr.n, (B,), generator=g, device=dev); t = torch.randint(0, fr.T + 1, (B,), generator=g, device=dev)
    V, I, T = cams[None, :].expand(B, A), i[:, None].expand(B, A), t[:, None].expand(B, A)
    if aug:
        r, d, _, _ = fr.get_aug(V.T, I.T, T.T, ref=0)                                     # (A B, ...) slot-major
        r = (r * 255.0).view(A, B, 3, C.N, C.N).transpose(0, 1).reshape(B * A, 3, C.N, C.N).permute(0, 2, 3, 1); d = d.view(A, B, C.N, C.N).transpose(0, 1).reshape(B * A, C.N, C.N)
    else:
        f = lambda x: x.reshape(-1).to(fr.dd)
        r = fr.rgb[f(V), f(I), f(T)].to(dev).float(); d = fr.dep[f(V), f(I), f(T)].to(dev).float()
    x = torch.cat([r.permute(0, 3, 1, 2), (d[:, None] + 1.0) * 127.5], 1)
    return x.view(1, B, A, 4, C.N, C.N)


def train_tokenizer(task, seed, max_steps=None, cap=None):
    out = bl_dir(task, seed, "reviwo"); path = f"{out}/tokenizer.pt"; assert max_steps is not None or not os.path.exists(path), path
    log = Log(f"{out}/tokenizer.log"); torch.manual_seed(seed); np.random.seed(seed); fr = Frames(task, cap); c = tok_config()
    model = make_tok(c).to(dev); L = ReViWoLoss(model, dev, c); B, A = c.batch_size, c.camera_num
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=c.optimizer.lr); lr0 = float(c.optimizer.lr)
    g = torch.Generator(dev).manual_seed(seed); gm = torch.Generator(dev).manual_seed(50_000 + seed)
    nmon = NMONB if max_steps is None else 4; MON = [tok_batch(fr, gm, B, A) for _ in range(nmon)]
    total = STEPS if max_steps is None else int(max_steps); every = EVAL_STEP if max_steps is None else max(1, max_steps // 3)
    log(f"ReViWo tokenizer {task} seed {seed}: {fr.n} demos x {len(fr.views)} views, batch {B} frames x {A} views, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M "
        f"parameters, Adam {lr0} -> {LR_FINAL} (exponential over {LR_NSTEP} steps, stepped every {EPOCH_B}), official {total} steps{' (SMOKE)' if max_steps is not None else ''}, "
        f"eval {nmon} batches at step 1 and every {every} -> best eval error kept, loss {c.loss_form}")
    assert abs(lr0 - 3e-4) < 1e-12, lr0

    def monitor():
        model.eval(); v = []
        with torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(60_000 + seed)
            for x in MON: v.append(float(L.get_loss(x)["loss"]))
        model.train(); return float(np.mean(v))

    step, t0, best, best_it, state, hist = 0, time.time(), 10000.0, 0, None, []; model.train()          # 10000 = official min_eval_error start
    while step < total:
        step += 1
        for q in opt.param_groups: q["lr"] = lr0 * lr_factor(step, lr0)
        ld = L.get_loss(tok_batch(fr, g, B, A, aug=SAON)); opt.zero_grad(set_to_none=True); ld["loss"].backward(); opt.step()
        if not math.isfinite(float(ld["loss"])): raise RuntimeError(f"loss not finite at step {step}")
        if step % every == 0 or step == 1:
            parts = {k: round(float(v), 4) for k, v in ld.items() if k not in ("loss", "training_time")}; m = monitor(); hist.append((step, m))
            if m < best: best, best_it, state = m, step, copy.deepcopy(model.state_dict())
            log(f"step {step}/{total}: loss {float(ld['loss']):.4f} {parts} lr {opt.param_groups[0]['lr']:.3e} | EVAL {m:.4f} (best {best:.4f} @ {best_it}) ({time.time() - t0:.0f} s)")
    torch.save(dict(tok=state, cfg=dict(c), shared_aug=SAON, step=step, steps_planned=total, best_step=best_it, best=best, hist=hist, task=task, seed=seed, smoke=max_steps is not None), path + ".part")
    os.replace(path + ".part", path); log(f"saved {path}: official best-eval weights, eval error {best:.4f} at step {best_it} of {step}"); return path


class ReViWo(Adapter):
    method = "reviwo"
    def __init__(s, task, seed, rebuild=False):
        super().__init__(); s.cfg = dict(seed=seed); c = tok_config(); s.tok = make_tok(c); s.ntok = (c.img_size // c.patch_size) ** 2
        s.head = nn.Linear(s.ntok * c.latent_cb_config["embed_dim"], FEAT)
        if not rebuild:
            p = f"{bl_dir(task, seed, 'reviwo')}/tokenizer.pt"; z = torch.load(p, map_location="cpu", weights_only=False); s.tok.load_state_dict(z["tok"], strict=True)
            print(f"[reviwo] tokenizer {p} (best step {z['best_step']}, monitor {z['best']:.4f})", flush=True)
        s.tok.latent_output_head.init_kmeans = False                       # = load_checkpoint: never re-initialise the codebook
        for p in s.tok.parameters(): p.requires_grad_(False)
        s.tok.eval()
    def train(s, mode=True):                                               # the tokenizer stays in eval mode (dropout off) while the policy trains
        super().train(mode); s.tok.eval(); return s
    def encode(s, rgb01, dep, vid):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            _, _, z, _, _ = s.tok.encode(torch.cat([rgb01.float() * 2.0 - 1.0, dep.float()], 1))
        return s.head(z.reshape(z.shape[0], -1))


def make(task, rebuild=False, **cfg): return ReViWo(task, rebuild=rebuild, **cfg)


if __name__ == "__main__":
    ms = int(sys.argv[4]) if len(sys.argv) > 4 else None; cap = int(os.environ["BL_CAP"]) if os.environ.get("BL_CAP") else None
    assert (ms is None) == (cap is None), "BL_CAP and [max_steps] are for smoke runs only and go together (unset BL_CAP for real runs)"
    {"tokenizer": train_tokenizer}[sys.argv[1]](sys.argv[2], int(sys.argv[3]), ms, cap)
