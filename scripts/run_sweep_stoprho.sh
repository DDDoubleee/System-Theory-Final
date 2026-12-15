#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
ck=../RL2Grid/checkpoint/final_final_PPO_bus36-MO-v0_T_0_0_H___1796127351_19245.tar
for sr in 0.95 0.85 0.8 0.7; do
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4 --topk 209 --stop-rho $sr
  echo "stop-rho $sr done $(date)" >> ../logs/sweep_progress.txt
done
python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4 --topk 30
echo "topk30 (no stop) done $(date)" >> ../logs/sweep_progress.txt
