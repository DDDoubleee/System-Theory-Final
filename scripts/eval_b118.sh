#!/bin/bash
# bus118 evaluation of the DQN and PPO trained by run_b118.sh: 5 mixes x (pure, simulation, simulation+redispatch)
source $HOME/l2rpn/.venv/bin/activate
cd $HOME/l2rpn/system-theory/final/scripts
S=../splits_local
W=6
CK=$HOME/l2rpn/RL2Grid/checkpoint
PPO=$(ls -t $CK/final_final_PPO_bus118-M*.tar | head -1)
DQN=$(ls -t $CK/final_DQN_bus118-M*.tar | grep -v step | head -1)
echo "PPO=$PPO"; echo "DQN=$DQN"
P=../logs/eval_b118_progress.txt
run() {  # name ckpt extra-args
  name=$1; ck=$2; shift 2
  for m in x1 x1.5 x2 x2.5 x3; do
    python evaluate.py --ckpt $ck --split $S/bus118-M-$m.json --subset test --workers $W "$@"
  done
  echo "$name done $(date)" >> $P
}
echo "start $(date)" >> $P
run "PPO pure"        $PPO
run "DQN pure"        $DQN
run "PPO sim"         $PPO --topk 397 --stop-rho 0.9
run "DQN sim"         $DQN --topk 397 --stop-rho 0.9
run "PPO sim+rd2"     $PPO --topk 397 --stop-rho 0.9 --redispatch 2
echo "all done $(date)" >> $P