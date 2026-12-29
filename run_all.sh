#!/bin/bash
# Reproduces every number and figure from scratch on a CPU (about 2 hours in total).
set -e
# 1. Main experiment: training, KL, probes, intervention (about 7 min per seed)
python ising_world_rep.py --seeds 0 1 2 --steps 4000 --n_probe 1000 --soft --T 24 --out results
python plot_results.py results
# 2. Mechanism: attention, ablation, patching, pruning
python mechanism.py --dir results --seeds 0 1 2
python prune_finetune.py --dir results --seeds 0 1 2
python plot_mechanism.py results
# 3. Lattice-size, temperature and model-size sweeps
bash run_sweeps.sh
python sweep_summary.py results sweeps
# 4. Presentation II analyses
bash run_sunum2.sh
