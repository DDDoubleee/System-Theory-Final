#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
S=../splits/bus36-MO-v0.json
for id in 1796910912_42989 1796934771_5134; do
  CK=../RL2Grid/checkpoint/final_final_PPO_bus36-MO-v0_T_1_0_H___${id}.tar
  python evaluate.py --ckpt $CK --split $S --subset test --workers 4
  python evaluate.py --ckpt $CK --split $S --subset test --workers 4 --topk 209 --stop-rho 0.9
  python evaluate.py --ckpt $CK --split $S --subset test --workers 4 --topk 209 --stop-rho 0.9 --redispatch 2
  echo "$id done $(date)" >> ../logs/eval_seed1_progress.txt
done
