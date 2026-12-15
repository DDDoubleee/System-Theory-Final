#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
for id in 1796051979_36198 1796127351_19245; do
  ck=../RL2Grid/checkpoint/PPO_bus36-MO-v0_T_0_0_H___${id}_step300000.tar
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4 --topk 209 --stop-rho 0.9
  echo "$id ppo300k evaluated $(date)" >> ../logs/eval_ppo300k_progress.txt
done
