#!/bin/bash
# The whole training chain of one task and one seed on one GPU. Every step is skipped when its result exists, so the same command resumes after a stop
# (a step that was interrupted starts again from its beginning).
# usage: bash scripts/train.sh <task> <seed> <gpu>
set -u -o pipefail; cd "$(dirname "$0")/.." || exit 1
TASK=$1 SEED=$2; export CUDA_VISIBLE_DEVICES=$3 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$3 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}; PY=${PY:-python}; O=${DMC_OURS_RUNS:-runs}/$TASK/s$SEED; mkdir -p "$O"
exec 9> "$O/train.lock"; flock -n 9 || { echo "$TASK s$SEED is already running"; exit 1; }
step() { echo "[$(date '+%m-%d %H:%M')] $TASK s$SEED: $*"; "$PY" "$@" >> "$O/train.out" 2>&1 || { echo "[$(date '+%m-%d %H:%M')] $TASK s$SEED FAILED: $* (see $O/train.out)"; exit 1; }; }
step kpd.py "$TASK" "$SEED"                  # keypoint detector
step detect.py "$TASK" "$SEED"               # multi-view fusion, detector errors
step wm.py "$TASK" "$SEED"                   # world model + camera direction
step policy.py "$TASK" "$SEED" data          # demos through the deployed pipeline
step policy.py "$TASK" "$SEED" train         # policy (MLP) until the validation loss stops improving
step policy.py "$TASK" "$SEED" finetune      # ... then until the return on the dev views stops improving
echo "[$(date '+%m-%d %H:%M')] $TASK s$SEED: training done"
