#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
mkdir -p $F/logs
P=$F/logs/b118_progress.txt
echo "start $(date)" >> $P

# 1) DQN 30 萬步
python -u main.py --alg DQN --env-id bus118-M --action-type topology --difficulty 0 \
  --action-file $F/data/bus118_diverse4_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --double False --dueling False \
  --n-envs 5 --eval-freq 20000 --total-timesteps 300000 --learning-starts 10000 \
  --train-freq 10 --buffer-size 50000 \
  --track False --checkpoint True --time-limit 2800 --snapshot-freq 50000 --seed 0 \
  --mixes x1,x1.5,x2,x2.5,x3 --split-file "$F/splits/bus118-M-{mix}.json" \
  > $F/logs/b118_DQN_thr085_300k_s0.log 2>&1
echo "1 DQN finished $(date)" >> $P

# 2) PPO 原版 reward 40 萬步
python -u main.py --alg PPO --env-id bus118-M --action-type topology --difficulty 0 \
  --action-file $F/data/bus118_diverse4_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --n-envs 5 --n-steps 400 --eval-freq 20000 --track False --checkpoint True --time-limit 2800 \
  --total-timesteps 400000 --snapshot-freq 50000 --seed 0 \
  --mixes x1,x1.5,x2,x2.5,x3 --split-file "$F/splits/bus118-M-{mix}.json" \
  > $F/logs/b118_PPO_thr085_400k_s0.log 2>&1
echo "2 PPO finished $(date)" >> $P
echo "all done $(date)" >> $P
