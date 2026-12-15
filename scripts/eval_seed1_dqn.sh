#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
S=../splits/bus36-MO-v0.json
# 等 PPO 的評估腳本結束
while pgrep -f eval_seed1_ppo.sh > /dev/null; do sleep 60; done
for id in 1796927979_42524 1796943400_40659; do
  CK=../RL2Grid/checkpoint/final_DQN_bus36-MO-v0_T_1_0_H___${id}.tar
  python evaluate_mine_backup.py --ckpt $CK --split $S --subset test --workers 4
  python evaluate_mine_backup.py --ckpt $CK --split $S --subset test --workers 4 --topk 209 --stop-rho 0.9
  echo "DQN $id done $(date)" >> ../logs/eval_seed1_progress.txt
done
