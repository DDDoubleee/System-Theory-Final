#!/bin/bash
# seed 1：PPO(100萬) → DQN → PPO-macro → Dueling+Double，門檻都是 0.85，依序執行
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
mkdir -p $F/logs
P=$F/logs/seed1_progress.txt
echo "start $(date)" >> $P

# 1) PPO 原版 reward，100 萬步
python -u main.py --alg PPO --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
  --action-file $F/data/bus36_asprin208_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --n-envs 10 --n-steps 400 --eval-freq 4000 --track False --checkpoint True --time-limit 2800 \
  --total-timesteps 1000000 --snapshot-freq 50000 --seed 1 \
  --split-file $F/splits/bus36-MO-v0.json > $F/logs/ppo_bus36_orig_thr085_s1.log 2>&1
echo "1 PPO orig 1M finished $(date)" >> $P

# 2) DQN（標準：double False、dueling False），30 萬步
python -u main.py --alg DQN --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
  --action-file $F/data/bus36_asprin208_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --double False --dueling False \
  --n-envs 10 --eval-freq 4000 --total-timesteps 300000 --learning-starts 10000 \
  --train-freq 10 --buffer-size 200000 \
  --track False --checkpoint True --time-limit 2800 --snapshot-freq 50000 --seed 1 \
  --split-file $F/splits/bus36-MO-v0.json > $F/logs/DQN_dqn_thr085_300k_s1.log 2>&1
echo "2 DQN finished $(date)" >> $P

# 3) PPO-macro，30 萬步
python -u main.py --alg PPO --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
  --action-file $F/data/bus36_asprin208_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward macro --heuristic-threshold 0.85 \
  --n-envs 10 --n-steps 400 --eval-freq 4000 --track False --checkpoint True --time-limit 2800 \
  --total-timesteps 300000 --snapshot-freq 50000 --seed 1 \
  --split-file $F/splits/bus36-MO-v0.json > $F/logs/PPO_macro_thr0.85_300k_s1.log 2>&1
echo "3 PPO macro finished $(date)" >> $P

# 4) Dueling+Double DQN，30 萬步
python -u main.py --alg DQN --env-id bus36-MO-v0 --action-type topology --difficulty 0 \
  --action-file $F/data/bus36_asprin208_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --double True --dueling True \
  --n-envs 10 --eval-freq 4000 --total-timesteps 300000 --learning-starts 10000 \
  --train-freq 10 --buffer-size 200000 \
  --track False --checkpoint True --time-limit 2800 --snapshot-freq 50000 --seed 1 \
  --split-file $F/splits/bus36-MO-v0.json > $F/logs/DQN_dueling_double_thr085_300k_s1.log 2>&1
echo "4 DQN dueling+double finished $(date)" >> $P
echo "all done $(date)" >> $P
