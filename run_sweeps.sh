#!/bin/bash
cd "$(dirname "$0")"; mkdir -p sweeps
C="--steps 4000 --n_probe 1000 --soft"
run(){ name=$1; shift; [ -f sweeps/$name/results.json ] && grep -q '"2"\|"1"' sweeps/$name/results.json && echo "skip $name" && return; echo "=== $name $(date +%T)"; python ising_world_rep.py $C "$@" --out sweeps/$name > sweeps/$name.log 2>&1; grep EVAL sweeps/$name.log; }
run L3 --L 3 --T 14 --seeds 0 1 2
run L5 --L 5 --T 38 --seeds 0 1 2
run beta020 --beta 0.20 --T 24 --seeds 0 1
run beta060 --beta 0.60 --T 24 --seeds 0 1
run layers2 --layers 2 --T 24 --seeds 0 1
run layers1 --layers 1 --T 24 --seeds 0 1
run d32 --d 32 --T 24 --seeds 0 1
run d32_layers2 --d 32 --layers 2 --T 24 --seeds 0 1
echo ALLDONE $(date +%T)
