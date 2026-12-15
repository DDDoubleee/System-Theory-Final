#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
python -u main.py --alg PPO --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
  --action-file $F/data/bus36_asprin208_redisp40_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --n-envs 10 --n-steps 400 --eval-freq 4000 --track False --checkpoint True --time-limit 2800 \
  --total-timesteps 1000000 --snapshot-freq 50000 --seed 0 \
  --split-file $F/splits/bus36-MO-v0.json > $F/logs/PPO_redisp40_thr0.85_1M_s0.log 2>&1
echo "PPO redisp40 thr0.85 1M finished $(date)" >> $F/logs/ppo_redisp_progress.txt
