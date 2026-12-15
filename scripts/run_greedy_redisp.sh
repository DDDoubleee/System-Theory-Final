#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
S=../splits/bus36-MO-v0.json
python baselines.py --agent greedy --split $S --subset test --workers 4 --action-file ../data/bus36_asprin208.npy --n-actions 100000 --threshold 0.85 --out ../results/mine_greedy208_thr0.85_bus36_test.json
echo "G1 greedy208 done $(date)" >> ../logs/greedy_redisp_progress.txt
python baselines.py --agent greedy --split $S --subset test --workers 4 --action-file ../data/bus36_asprin208_redisp40.npy --n-actions 100000 --threshold 0.85 --out ../results/mine_greedy208redisp40_thr0.85_bus36_test.json
echo "G2 greedy208+redisp40 done $(date)" >> ../logs/greedy_redisp_progress.txt
