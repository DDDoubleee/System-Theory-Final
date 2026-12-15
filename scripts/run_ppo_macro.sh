#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
for thr in 0.85 0.95; do
  python -u main.py --alg PPO --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
    --action-file $F/data/bus36_asprin208_rl.npy \
    --use-heuristic True --heuristic-type reconnect --heuristic-reward macro --heuristic-threshold $thr \
    --n-envs 10 --n-steps 400 --eval-freq 4000 --track False --checkpoint True --time-limit 2800 \
    --total-timesteps 300000 --snapshot-freq 50000 --seed 0 \
    --split-file $F/splits/bus36-MO-v0.json > $F/logs/PPO_macro_thr${thr}_300k_s0.log 2>&1
  echo "PPO macro thr$thr finished $(date)" >> $F/logs/ppo_macro_progress.txt
done
