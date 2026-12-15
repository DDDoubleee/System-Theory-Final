#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
for id in 1796317363_48717 1796325219_19821; do
  ck=../RL2Grid/checkpoint/final_final_PPO_bus36-MO-v0_T_0_0_H___${id}.tar
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4
  python evaluate.py --ckpt $ck --split ../splits/bus36-MO-v0.json --subset test --workers 4 --topk 209 --stop-rho 0.9
  echo "$id macro evaluated $(date)" >> ../logs/eval_macro_progress.txt
done
