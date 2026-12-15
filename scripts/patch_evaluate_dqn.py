"""Let the newer scripts/evaluate.py (with --redispatch, bus118 mixes, ...) read DQN checkpoints.
The Q-values play the role of the policy's action scores (the ranking is what --topk uses).
Usage: python patch_evaluate_dqn.py <path to scripts/evaluate.py>      (refuses to run twice)"""
import sys

evaluate = sys.argv[1]
s = open(evaluate).read()
assert "self.alg" not in s, "already patched"


def rep(old, new):
    global s
    assert s.count(old) == 1, f"expected exactly one match, found {s.count(old)} for:\n{old[:100]}"
    s = s.replace(old, new)


rep('        self.agent = Agent(spaces, self.args, continuous_actions=False)\n'
    '        self.agent.actor.load_state_dict(ckpt["actor"])\n'
    '        self.agent.critic.load_state_dict(ckpt["critic"])  # used by --value-select\n'
    '        self.agent.eval()\n',
    '        self.alg = "dqn" if "qnet" in ckpt else "ppo"\n'
    '        if self.alg == "dqn":  # value-based: the Q-values play the role of the policy\'s action scores\n'
    '            from alg.dqn.agent import QNetwork\n'
    '            self.agent = QNetwork(spaces, self.args)\n'
    '            self.agent.load_state_dict(ckpt["qnet"])\n'
    '            self.scorer = self.agent\n'
    '        else:\n'
    '            self.agent = Agent(spaces, self.args, continuous_actions=False)\n'
    '            self.agent.actor.load_state_dict(ckpt["actor"])\n'
    '            self.agent.critic.load_state_dict(ckpt["critic"])  # used by --value-select\n'
    '            self.scorer = self.agent.actor\n'
    '        self.agent.eval()\n')
rep('        self.members = [(self.agent.actor, self.rms)]\n',
    '        self.members = [(self.scorer, self.rms)]\n')
rep('        "agent": "ppo",\n', '        "agent": policy.alg,\n')
rep('f"../results/ppo_{os.path.basename(args.ckpt)', 'f"../results/{policy.alg}_{os.path.basename(args.ckpt)')
open(evaluate, "w").write(s)
print("done")