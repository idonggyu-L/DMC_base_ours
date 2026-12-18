#!/bin/bash
# Final evaluation: 8 seen + 15 unseen views x 30 episodes x evaluation seeds 15 16 17, for policy_best.pt (dev-selected), policy_last.pt (end of stage 2)
# and policy_stage1.pt (12-18: the Ours checkpoint WITHOUT any dev rollout = the robosuite "last" arm). Needs only the code and
# runs/<task>/s<seed>/{kpd,wm,policy_best,policy_last,policy_stage1}.pt (no training data). Finished files are skipped, so the same command resumes.
# Exit code = number of failed (task, seed, checkpoint) evaluations; the report is printed either way.
# usage: bash scripts/final.sh "<tasks>" "<seeds>" "<gpus>" [processes per GPU, default 4]
set -u; cd "$(dirname "$0")/.." || exit 1; export MUJOCO_GL=egl OMP_NUM_THREADS=1; PY=${PY:-python}; n=$(( $(echo $3 | wc -w) * ${4:-4} )); bad=0
for c in best last stage1; do for s in $2; do for t in $1; do "$PY" rollout.py "$t" "$s" final --ckpt policy_$c.pt --workers $n --gpus $3 || { echo "FAILED: $t s$s $c"; bad=$((bad + 1)); }; done; done; done
"$PY" report.py; echo "final evaluation: $bad failed"; exit "$bad"
