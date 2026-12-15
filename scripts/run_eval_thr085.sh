#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
for id in 1796296202_21754 1796303054_23076; do
  ck=../RL2Grid/checkpoint/final_DQN_bus36-MO-v0_T_0_0_H___${id}.tar
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4 --topk 209 --stop-rho 0.9
  echo "$id evaluated $(date)" >> ../logs/eval_thr085_progress.txt
done
