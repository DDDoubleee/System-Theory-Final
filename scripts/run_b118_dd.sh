#!/bin/bash
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/RL2Grid
F=$HOME/l2rpn/system-theory/final
P=$F/logs/b118_dd_progress.txt
echo "start $(date)" >> $P
python -u main.py --alg DQN --env-id bus118-M --action-type topology --difficulty 0 \
  --action-file $F/data/bus118_diverse4_rl.npy \
  --use-heuristic True --heuristic-type reconnect --heuristic-reward agent --heuristic-threshold 0.85 \
  --double True --dueling True \
  --n-envs 5 --eval-freq 20000 --total-timesteps 300000 --learning-starts 10000 \
  --train-freq 10 --buffer-size 50000 \
  --track False --checkpoint True --time-limit 2800 --snapshot-freq 50000 --seed 0 \
  --mixes x1,x1.5,x2,x2.5,x3 --split-file "$F/splits/bus118-M-{mix}.json" \
  > $F/logs/b118_DQN_dd_thr085_300k_s0.log 2>&1
echo "train finished $(date)" >> $P
cd $F/scripts
CK=$(ls -t $HOME/l2rpn/RL2Grid/checkpoint/final_DQN_bus118-M*.tar | grep -v step | head -1)
echo "CK=$CK" >> $P
for m in x1 x1.5 x2 x2.5 x3; do
  python evaluate.py --ckpt $CK --split ../splits_local/bus118-M-$m.json --subset test --workers 6
  python evaluate.py --ckpt $CK --split ../splits_local/bus118-M-$m.json --subset test --workers 6 --topk 397 --stop-rho 0.9
done
echo "all done $(date)" >> $P
