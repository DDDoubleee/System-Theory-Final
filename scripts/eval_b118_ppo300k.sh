#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
CK=$(ls -t $HOME/l2rpn/RL2Grid/checkpoint/PPO_bus118-M*_step300000.tar | head -1)
echo "CK=$CK"
for m in x1 x1.5 x2 x2.5 x3; do
  python evaluate.py --ckpt $CK --split ../splits_local/bus118-M-$m.json --subset test --workers 6
  python evaluate.py --ckpt $CK --split ../splits_local/bus118-M-$m.json --subset test --workers 6 --topk 397 --stop-rho 0.9
done
echo "ppo300k done $(date)" >> ../logs/eval_b118_progress.txt
