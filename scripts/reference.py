"""Floor (agent never moves) and demonstrator reference for the two metrics."""
import json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import gym_pusht, gymnasium as gym
env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos").unwrapped
floor = []
for i in range(200):
    o, _ = env.reset(seed=100_000 + i)
    *_, info = env.step(o["agent_pos"].astype(np.float64))
    floor.append(info["coverage"])
floor = np.array(floor)
out = dict(noop_score=float(np.minimum(floor / .95, 1).mean()), noop_frac80=float((floor > .8).mean()))
Path("results/reference.json").write_text(json.dumps(out, indent=1))
print(out)
