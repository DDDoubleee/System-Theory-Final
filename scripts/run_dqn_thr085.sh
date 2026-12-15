#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
for v in "dqn False False" "dueling_double True True"; do
  set -- $v; name=$1; dbl=$2; due=$3
  python -u main.py --alg DQN --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
    --action-file $F/data/bus36_asprin208_rl.npy \
    --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
    --double $dbl --dueling $due \
    --n-envs 10 --eval-freq 4000 --total-timesteps 300000 --learning-starts 10000 \
    --train-freq 10 --buffer-size 200000 \
    --track False --checkpoint True --time-limit 2800 --snapshot-freq 50000 --seed 0 \
    --split-file $F/splits/bus36-MO-v0.json > $F/logs/DQN_${name}_thr085_bus36_s0.log 2>&1
  echo "$name thr0.85 finished $(date)" >> $F/logs/dqn_thr085_progress.txt
done
