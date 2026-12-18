#!/bin/bash
# Final evaluation of the baselines under the Ours protocol (scripts/final.sh): 8 seen + 15 unseen views x 30 episodes x evaluation seeds 15 16 17, for
# policy_last.pt only (official fixed schedules, 12-18: the baselines have no best checkpoint). Finished files are skipped, so the same command resumes. Exit code = number of failed evaluations; the report is printed.
# usage: bash scripts/final_bl.sh "<methods>" "<tasks>" "<seeds>" "<gpus>" [processes per GPU, default 4]
set -u; cd "$(dirname "$0")/.." || exit 1; export MUJOCO_GL=egl OMP_NUM_THREADS=1; PY=${PY:-python}; n=$(( $(echo $4 | wc -w) * ${5:-4} )); bad=0
for c in last; do for m in $1; do for s in $3; do for t in $2; do
  "$PY" baselines/rollout_bl_1218.py "$m" "$t" "$s" final --ckpt policy_$c.pt --workers $n --gpus $4 || { echo "FAILED: $m $t s$s $c"; bad=$((bad + 1)); }
done; done; done; done
"$PY" baselines/report_bl_1218.py; echo "baseline final evaluation: $bad failed"; exit "$bad"
