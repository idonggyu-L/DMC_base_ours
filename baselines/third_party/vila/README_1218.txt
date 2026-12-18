VILA ("Learning to Act Robustly with View-Invariant Latent Actions", arXiv 2601.02994 / CVPR 2026) stage-1 code, copied 2026-12-18 from our robosuite RGB-D baseline
copy (vila-code/vila_stage1, LAOM-based, Apache-2.0: LICENSE_LAOM):
  nn.py, augmentations.py   verbatim copies (md5 below)
  utils.py                  verbatim excerpts: weight_init, get_optim_groups, soft_update (vila_stage1/utils.py), compute_gram_loss (vila_stage1/train_rgbd_1214.py)
The DMC training loops (data, official fixed schedule) are in baselines/vila_1218.py.
3a81f5d8905d56095886285f2b9ffa69 (robosuite repo) vila-code/vila_stage1/nn.py
3a81f5d8905d56095886285f2b9ffa69 baselines/third_party/vila/nn.py
b2bd5678a3eeb28590684bf0312c48de (robosuite repo) vila-code/vila_stage1/augmentations.py
b2bd5678a3eeb28590684bf0312c48de baselines/third_party/vila/augmentations.py
