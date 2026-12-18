#!/bin/bash
# The whole training chain of one baseline, one task and one seed on one GPU (DMC_SETUP_1218.txt [5]). A step is skipped when its output file exists, so the
# same command resumes after a stop (an interrupted step starts again from its beginning).
# Every step runs its OFFICIAL fixed number of updates (12-18; no plateau / dev selection for the baselines) and keeps the final weights
# (ReViWo tokenizer: the official best-eval-error checkpoint).
#   vila    LAPO (lapo.pt, 100 epochs) -> latent BC actor (bc.pt, 100 epochs) -> policy (policy_last.pt, 50k)
#   reviwo  tokenizer (tokenizer.pt, 100k) -> policy (policy_last.pt, 100k; frozen tokenizer)
#   class   DTW soft-InfoNCE pre-training (pretrain.pt, 50 epochs) -> policy (policy_last.pt, 50k)
#   kyc     policy (policy_last.pt, 50k; KYC_VARIANT=early|late must be set)
# usage: bash scripts/train_bl.sh <vila|reviwo|kyc|class> <task> <seed> <gpu>
set -u -o pipefail; cd "$(dirname "$0")/.." || exit 1
M=$1 TASK=$2 SEED=$3; export CUDA_VISIBLE_DEVICES=$4 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$4 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}; PY=${PY:-python}
O=${DMC_OURS_RUNS:-runs}/$TASK/s$SEED/$M; mkdir -p "$O"
exec 9> "$O/train.lock"; flock -n 9 || { echo "$M $TASK s$SEED is already running"; exit 1; }
step() {
  local out=$1; shift
  if [ -e "$O/$out" ]; then echo "[$(date '+%m-%d %H:%M')] $M $TASK s$SEED: skip $* ($out exists)"; return 0; fi
  echo "[$(date '+%m-%d %H:%M')] $M $TASK s$SEED: $*"; "$PY" "$@" >> "$O/train.out" 2>&1; local rc=$?
  [ "$rc" -eq 0 ] || { echo "[$(date '+%m-%d %H:%M')] $M $TASK s$SEED FAILED (exit $rc): $* (see $O/train.out)"; exit 1; }
}
case $M in
  vila)   step lapo.pt baselines/vila_1218.py lapo "$TASK" "$SEED"; step bc.pt baselines/vila_1218.py bc "$TASK" "$SEED";;
  reviwo) step tokenizer.pt baselines/reviwo_1218.py tokenizer "$TASK" "$SEED";;
  class)  step pretrain.pt baselines/class_1218.py pretrain "$TASK" "$SEED";;
  kyc)    [ -n "${KYC_VARIANT:-}" ] || { echo "set KYC_VARIANT=early or late"; exit 1; };;
  *)      echo "unknown method $M"; exit 1;;
esac
step policy_last.pt baselines/train_bl_1218.py "$M" "$TASK" "$SEED"
echo "[$(date '+%m-%d %H:%M')] $M $TASK s$SEED: training done"
