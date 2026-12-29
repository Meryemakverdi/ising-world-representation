#!/bin/bash
# Presentation II analyses. Needs trained models in results/ and sweeps/ (see run_all.sh).
set -e
python sunum2.py --dir results --seeds 0 1 2 --parts ABCDE
python sunum2.py --dir sweeps/beta060 --seeds 0 1 --parts BDE
python sunum2.py --dir sweeps/layers2 --seeds 0 1 --parts BDE
python plot_sunum2.py results sweeps/beta060 sweeps/layers2 results/sunum2_figs
