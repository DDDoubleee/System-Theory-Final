"""Add Double / Dueling switches to RL2Grid's DQN, store obs-normalization stats + snapshots in DQN checkpoints,
and let scripts/evaluate.py read DQN checkpoints.

Usage: python apply_dqn_patch.py <RL2Grid dir> <path to scripts/evaluate.py>
(Run it once, after rl2grid-split.patch has been applied. It refuses to run twice.)
"""
import os
import sys

rl2grid, evaluate = sys.argv[1], sys.argv[2]


def rep(path, old, new):
    s = open(path).read()
    assert s.count(old) == 1, f"{path}: expected exactly one match, found {s.count(old)} for:\n{old[:120]}"
    open(path, "w").write(s.replace(old, new))


cfg = os.path.join(rl2grid, "alg/dqn/config.py")
agent = os.path.join(rl2grid, "alg/dqn/agent.py")
core = os.path.join(rl2grid, "alg/dqn/core.py")

assert "--dueling" not in open(cfg).read(), "already patched"

# ---------------------------------------------------------------- config: --double / --dueling
rep(cfg, "from common.imports import *\n",
    "from common.imports import *\nfrom common.utils import str2bool\n")
rep(cfg, "    return parser.parse_known_args()[0]",
    '    parser.add_argument("--double", type=str2bool, default=True, help="Double DQN target (online net picks the next action, target net evaluates it). False = standard DQN (max of the target net)")\n'
    '    parser.add_argument("--dueling", type=str2bool, default=False, help="Dueling architecture: shared trunk with separate state-value and advantage heads")\n\n'
    "    return parser.parse_known_args()[0]")

# ---------------------------------------------------------------- agent: dueling network
rep(agent,
    "        layers.append(Linear(args.layers[-1], envs.single_action_space.n, 'linear'))\n\n"
    "        self.qnet = nn.Sequential(*layers)\n",
    "        self.dueling = bool(getattr(args, 'dueling', False))\n"
    "        if self.dueling:\n"
    "            # Dueling DQN: shared trunk, then a state-value head V(s) and an advantage head A(s, a)\n"
    "            self.qnet = nn.Sequential(*layers)\n"
    "            self.value_head = Linear(args.layers[-1], 1, 'linear')\n"
    "            self.adv_head = Linear(args.layers[-1], envs.single_action_space.n, 'linear')\n"
    "        else:\n"
    "            layers.append(Linear(args.layers[-1], envs.single_action_space.n, 'linear'))\n"
    "            self.qnet = nn.Sequential(*layers)\n")
rep(agent, "        return self.qnet(x)\n",
    "        if not self.dueling: return self.qnet(x)\n"
    "        h = self.qnet(x)\n"
    "        adv = self.adv_head(h)\n"
    "        return self.value_head(h) + adv - adv.mean(dim=-1, keepdim=True)    # Q = V + (A - mean A)\n")

# ---------------------------------------------------------------- core: double switch, obs_rms, snapshots
rep(core, "from common.checkpoint import CheckpointSaver\n",
    "from common.checkpoint import CheckpointSaver, get_obs_rms\n")
rep(core,
    "                        with th.no_grad():\n"
    "                            tg_act = qnet(data.next_observations).argmax(dim=1, keepdim=True)\n"
    "                            tg_mac = tg_qnet(data.next_observations).gather(1, tg_act).squeeze()\n",
    "                        with th.no_grad():\n"
    "                            if getattr(args, 'double', True):\n"
    "                                # Double DQN: the online net picks the next action, the target net evaluates it\n"
    "                                tg_act = qnet(data.next_observations).argmax(dim=1, keepdim=True)\n"
    "                                tg_mac = tg_qnet(data.next_observations).gather(1, tg_act).squeeze(1)\n"
    "                            else:\n"
    "                                # Standard DQN: the target net both picks and evaluates the next action\n"
    "                                tg_mac = tg_qnet(data.next_observations).max(dim=1).values\n")
# the final checkpoint must be patched before the snapshot block is inserted (same set_record text)
rep(core,
    "            ckpt.set_record(args, qnet, global_step, qnet_optim, \"\" if not logger else logger.wb_path, step)\n"
    "            ckpt.save()\n",
    "            ckpt.set_record(args, qnet, global_step, qnet_optim, \"\" if not logger else logger.wb_path, step)\n"
    "            ckpt.record['obs_rms'] = get_obs_rms(envs)    # the Q-network expects inputs normalized with these statistics\n"
    "            ckpt.save()\n")
rep(core,
    "                    if args.verbose: print(f\"SPS={int(global_step / (time() - start_time))}\")\n",
    "                    if args.verbose: print(f\"SPS={int(global_step / (time() - start_time))}\")\n\n"
    "                if getattr(args, \"snapshot_freq\", 0) and global_step % args.snapshot_freq == 0:\n"
    "                    ckpt.set_record(args, qnet, global_step, qnet_optim, \"\" if not logger else logger.wb_path, step)\n"
    "                    ckpt.record['obs_rms'] = get_obs_rms(envs)\n"
    "                    ckpt.save(suffix=f\"_step{global_step}\")\n")

# ---------------------------------------------------------------- evaluate.py: read DQN checkpoints
rep(evaluate,
    "        self.agent = Agent(spaces, self.args, continuous_actions=False)\n"
    "        self.agent.actor.load_state_dict(ckpt[\"actor\"])\n"
    "        self.agent.eval()\n",
    "        self.alg = \"dqn\" if \"qnet\" in ckpt else \"ppo\"\n"
    "        if self.alg == \"dqn\":  # value-based: the Q-values play the role of the policy's action scores\n"
    "            from alg.dqn.agent import QNetwork\n"
    "            self.agent = QNetwork(spaces, self.args)\n"
    "            self.agent.load_state_dict(ckpt[\"qnet\"])\n"
    "            self.scorer = self.agent\n"
    "            self.variant = f\"double={getattr(self.args, 'double', True)}, dueling={getattr(self.args, 'dueling', False)}\"\n"
    "        else:\n"
    "            self.agent = Agent(spaces, self.args, continuous_actions=False)\n"
    "            self.agent.actor.load_state_dict(ckpt[\"actor\"])\n"
    "            self.scorer = self.agent.actor\n"
    "            self.variant = \"\"\n"
    "        self.agent.eval()\n")
rep(evaluate, "logits = self.agent.actor(th.as_tensor(x, dtype=th.float32)).numpy()",
    "logits = self.scorer(th.as_tensor(x, dtype=th.float32)).numpy()")
rep(evaluate, "        \"agent\": \"ppo\",\n",
    "        \"agent\": policy.alg,\n        \"variant\": policy.variant,\n")
rep(evaluate, "f\"../results/ppo_{os.path.basename(args.ckpt)", "f\"../results/{policy.alg}_{os.path.basename(args.ckpt)")
print("done")