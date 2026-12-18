"""Sanity checks: does the public dataset match the gym-pusht simulator we evaluate in?

1. Fit the block pose to each demo's first-frame keypoints and report the fit residual.
2. Start the simulator from that state, replay the demo actions open loop, and
   compare the best coverage reached with the best coverage recorded in the data.
"""
import json, sys, time
from pathlib import Path
import gym_pusht, gymnasium as gym, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from data import load_episodes

env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos").unwrapped
env.reset(seed=0)
env.block.angle = 0.0
env.block.position = (0, 0)
local = env.get_keypoints(env._block_shapes)

def fit_pose(kp):
    a, b = local - local.mean(0), kp - kp.mean(0)
    th = np.arctan2((a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]).sum(), (a*b).sum())
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = kp.mean(0) - R @ local.mean(0)
    return th, t, np.abs(local @ R.T + t - kp).max()

eps = load_episodes()
res, replay, recorded, starts = [], [], [], []
t0, steps = time.time(), 0
for ep in eps:
    th, t, r = fit_pose(ep["obs"][0, 2:].reshape(8, 2))
    res.append(r)
    starts.append([*ep["obs"][0, :2], *t, th])
    env.reset(seed=0)
    env.agent.position = ep["obs"][0, :2].tolist()
    env.block.angle = th
    env.block.position = t.tolist()
    env.space.reindex_shapes_for_body(env.block)
    best = 0.0
    for a in ep["act"]:
        *_, info = env.step(a.astype(np.float64))
        best = max(best, info["coverage"]); steps += 1
    replay.append(best); recorded.append(ep["max_reward"] * 0.95)

starts = np.array(starts)
out = dict(
    replay_score=float(np.minimum(np.array(replay) / 0.95, 1).mean()),
    n_episodes=len(eps), n_frames=int(sum(len(e["act"]) for e in eps)),
    length_min_median_max=[int(f(len(e["act"]) for e in eps) if f is not np.median else np.median([len(e["act"]) for e in eps])) for f in (min, np.median, max)],
    keypoint_fit_max_residual_px=float(max(res)),
    recorded_best_coverage_mean=float(np.mean(recorded)),
    replay_best_coverage_mean=float(np.mean(replay)),
    replay_frac_over_095=float(np.mean(np.array(replay) > 0.95)),
    replay_frac_over_080=float(np.mean(np.array(replay) > 0.80)),
    recorded_frac_over_090=float(np.mean(np.array(recorded) > 0.90)),
    start_min=starts.min(0).tolist(), start_max=starts.max(0).tolist(),
    sim_steps_per_s=steps/(time.time()-t0),
)
print(json.dumps(out, indent=1))
Path("results/data_checks.json").write_text(json.dumps(out, indent=1))
