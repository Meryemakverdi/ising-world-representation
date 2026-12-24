#!/bin/bash
cd /home/claude
echo "main $(date +%T)"; python sunum2.py --dir results2 --seeds 0 1 2 --parts ABCDE
echo "cold $(date +%T)"; python sunum2.py --dir sweeps/beta060 --seeds 0 1 --parts BDE
echo "layers2 $(date +%T)"; python sunum2.py --dir sweeps/layers2 --seeds 0 1 --parts BDE
echo "ALLDONE $(date +%T)"
