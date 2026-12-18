ReViWo ("Learning View-invariant World Models for Visual Robotic Manipulation", ICLR 2025, github.com/lafmdp/ReViWo) tokenizer code, copied 2026-12-18
from our robosuite RGB-D baseline copy (ReViWo_rgbd_1214, = the official repository + an `in_channels` argument for RGB + depth).
LICENSE: the official ReViWo repository has NO license file. These copies are kept for reproducing the baseline only; check with the authors before any
public release of this folder (VILA / LAOM: Apache-2.0, KYC: MIT).
  configs.py                     verbatim (common/configs.py: the Config class the model constructor uses)
  config.yaml                    verbatim (configs/config.yaml; baselines/reviwo_1218.py reads its "defaults")
  models/multiview_vae.py        verbatim copy of the RGB-D copy (official file + `in_channels`, default 3 = original)
  models/modules/stransformer.py verbatim
  models/__init__.py, models/modules/__init__.py   empty (the official modules/__init__ imports the unused st/bi transformers)
  utils_excerpt.py               verbatim excerpts of common/utils.py: create_adaptive_weight_map, WeightedMSELoss, normalize_tensor, compute_similarity
  loss_1218.py                   MultiViewViTTrainer.get_loss VERBATIM (common/trainers/multiview_trainer.py lines 73-171) inside a shim class holding the attributes it reads
Needs einops and scikit-learn (k-means codebook initialisation on the first training batch).
The DMC training loop (data sampling, official fixed schedule) and the policy adapter are in baselines/reviwo_1218.py.
md5 (source copy = this copy unless noted):
  2d9fd35c3d091107daf845393b3cebce  common/configs.py  ->  2d9fd35c3d091107daf845393b3cebce  configs.py
  50361c5ad5eece0a2d6adb326b8663fb  common/models/multiview_vae.py  ->  50361c5ad5eece0a2d6adb326b8663fb  models/multiview_vae.py
  5a55307da6d27da8dbde06ad28c7de5e  common/models/modules/stransformer.py  ->  5a55307da6d27da8dbde06ad28c7de5e  models/modules/stransformer.py
  c8f6b0881b3029f81ad607cb3f9758fe  configs/config.yaml  ->  c8f6b0881b3029f81ad607cb3f9758fe  config.yaml
  get_loss: diff of multiview_trainer.py lines 73-171 vs loss_1218.py lines 20-118 = empty (checked 2026-12-18)
