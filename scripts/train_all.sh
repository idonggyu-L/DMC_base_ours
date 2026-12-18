#!/bin/bash
# Many (task, seed) chains on several GPUs: every GPU slot takes the next chain when it is free. Exit code = number of failed chains (0 = all finished).
# usage: bash scripts/train_all.sh "cartpole-swingup walker-walk hopper-stand" "1 2 3" "0 1"        (write a GPU twice to run two chains on it)
set -u; cd "$(dirname "$0")/.." || exit 1; R=${DMC_OURS_RUNS:-runs}; mkdir -p "$R"; Q=$(mktemp); L=$Q.lock; F=$(mktemp); touch "$L"; for s in $2; do for t in $1; do echo "$t $s"; done; done > "$Q"
worker() { while :; do job=$(flock "$L" sh -c 'head -n 1 "$0"; sed -i 1d "$0"' "$Q"); [ -z "$job" ] && return 0; bash scripts/train.sh $job "$1" || echo "$job" >> "$F"; done; }   # the lock is a fixed file: sed -i replaces the queue file
P=(); for g in $3; do worker "$g" & P+=($!); done; for p in "${P[@]}"; do wait "$p" || echo "worker $p ended with an error" >> "$F"; done
n=$(wc -l < "$F"); [ "$n" -gt 0 ] && echo "FAILED ($n): $(tr '\n' ';' < "$F")"; rm -f "$Q" "$L" "$F"; echo "all chains finished, $n failed"; exit "$n"
