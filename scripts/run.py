"""Train one policy on N demonstrations with one seed, then evaluate it in gym-pusht.

Writes results/runs/<method>_n<N>_s<seed>_k<steps>.json
"""
import argparse, json, math, os, sys, time, warnings
from pathlib import Path
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from data import load_episodes

HO, H, HA = 2, 16, 8          # observation steps, predicted actions, executed actions
T_DIFF, T_INF = 100, 10       # diffusion training steps, DDIM sampling steps
EVAL_SEED0, MAX_STEPS = 100_000, 300

def norm(x):   return x / 256.0 - 1.0      # fixed workspace bounds, identical for every N
def unnorm(x): return (x + 1.0) * 256.0

def windows(episodes):
    """(obs history, action chunk) pairs; episode ends padded by repetition."""
    O, A = [], []
    for ep in episodes:
        T = len(ep["act"])
        for t in range(T):
            O.append(ep["obs"][np.clip(np.arange(t - HO + 1, t + 1), 0, T - 1)])
            A.append(ep["act"][np.clip(np.arange(t, t + H), 0, T - 1)])
    return (norm(torch.from_numpy(np.stack(O))).flatten(1),
            norm(torch.from_numpy(np.stack(A))).flatten(1))

class Block(nn.Module):
    def __init__(s, w, c):
        super().__init__()
        s.n = nn.LayerNorm(w); s.film = nn.Linear(c, 2 * w)
        s.f = nn.Sequential(nn.Linear(w, w), nn.Mish(), nn.Linear(w, w))
    def forward(s, x, c):
        g, b = s.film(c).chunk(2, -1)
        return x + s.f(s.n(x) * (1 + g) + b)

class Net(nn.Module):
    """Residual MLP with FiLM conditioning. Used for both methods."""
    def __init__(s, cond_dim, out_dim, w=256, depth=4):
        super().__init__()
        s.cond = nn.Sequential(nn.Linear(cond_dim + 64, w), nn.Mish(), nn.Linear(w, w), nn.Mish())
        s.inp = nn.Linear(out_dim, w)
        s.blocks = nn.ModuleList(Block(w, w) for _ in range(depth))
        s.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, out_dim))
    def forward(s, x, obs, t):
        f = torch.exp(torch.arange(32) * (-math.log(10000) / 31))
        a = t[:, None].float() * f
        c = s.cond(torch.cat([obs, a.sin(), a.cos()], -1))
        h = s.inp(x)
        for b in s.blocks: h = b(h, c)
        return s.out(h)

def alpha_bar():
    t = torch.linspace(0, 1, T_DIFF + 1)
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0)

def train(method, O, A, steps, batch, lr):
    net = Net(O.shape[1], A.shape[1])
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-6, fused=False, foreach=True)
    warm = 500
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) *
          (0.5 * (1 + math.cos(math.pi * max(0, i - warm) / max(1, steps - warm)))))
    ab = alpha_bar(); losses = []
    for i in range(steps):
        j = torch.randint(len(O), (batch,))
        o, a = O[j], A[j]
        if method == "diffusion":
            t = torch.randint(T_DIFF, (batch,))
            eps = torch.randn_like(a)
            x = ab[t].sqrt()[:, None] * a + (1 - ab[t]).sqrt()[:, None] * eps
            loss = ((net(x, o, t) - eps) ** 2).mean()
        else:                      # deterministic regression of the action chunk
            loss = ((net(torch.zeros_like(a), o, torch.zeros(batch)) - a) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            d = min(0.999, (i + 1) / (i + 10))
            for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - d)
        if i % 500 == 0 or i == steps - 1: losses.append([i, loss.item()])
    net.load_state_dict(ema); net.eval()
    return net, losses

@torch.no_grad()
def act(method, net, obs, gen):
    B = len(obs)
    if method == "bc":
        return net(torch.zeros(B, 2 * H), obs, torch.zeros(B)).clamp(-1, 1)
    ab = alpha_bar()
    x = torch.randn(B, 2 * H, generator=gen)
    ts = torch.linspace(T_DIFF - 1, 0, T_INF).round().long()
    for k, t in enumerate(ts):
        e = net(x, obs, t.expand(B))
        x0 = ((x - (1 - ab[t]).sqrt() * e) / ab[t].sqrt()).clamp(-1, 1)
        if k == T_INF - 1: return x0
        e = (x - ab[t].sqrt() * x0) / (1 - ab[t]).sqrt()
        an = ab[ts[k + 1]]
        x = an.sqrt() * x0 + (1 - an).sqrt() * e

def evaluate(method, net, n_episodes, seed, seed0=EVAL_SEED0):
    """Closed-loop rollouts from a fixed set of start states shared by every run."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import gym_pusht, gymnasium as gym
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos").unwrapped
            for _ in range(n_episodes)]
    def vec(o): return np.concatenate([o["agent_pos"], o["environment_state"]]).astype(np.float32)
    last = [vec(e.reset(seed=seed0 + i)[0]) for i, e in enumerate(envs)]
    hist = [[o] * HO for o in last]
    best = np.zeros(n_episodes); alive = np.ones(n_episodes, bool)
    gen = torch.Generator().manual_seed(seed)
    for step in range(MAX_STEPS):
        if step % HA == 0:
            obs = norm(torch.from_numpy(np.stack([np.concatenate(h) for h in hist])))
            chunk = unnorm(act(method, net, obs, gen)).view(n_episodes, H, 2).numpy()
        for i in np.flatnonzero(alive):
            o, _, done, _, info = envs[i].step(chunk[i, step % HA].astype(np.float64))
            best[i] = max(best[i], info["coverage"])
            hist[i] = [hist[i][-1], vec(o)]
            if done: alive[i] = False
        if not alive.any(): break
    return best

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["diffusion", "bc"], required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--eval-seed0", type=int, default=EVAL_SEED0)
    p.add_argument("--outdir", default="results/runs")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    eps = load_episodes()
    # Nested subsets: for a given seed, the 25-demo set contains the 10-demo set, etc.
    order = np.random.default_rng(a.seed).permutation(len(eps))
    chosen = order[:a.n]
    O, A = windows([eps[i] for i in chosen])
    t0 = time.time(); net, losses = train(a.method, O, A, a.steps, a.batch, a.lr); t1 = time.time()
    best = evaluate(a.method, net, a.episodes, a.seed, a.eval_seed0); t2 = time.time()
    out = dict(vars(a), demo_ids=sorted(int(i) for i in chosen), n_windows=len(O),
               n_params=sum(q.numel() for q in net.parameters()),
               score=float(np.minimum(best / 0.95, 1).mean()),
               frac80=float((best > 0.80).mean()), success95=float((best > 0.95).mean()),
               per_episode_best_coverage=[round(float(b), 4) for b in best],
               losses=losses, train_s=t1 - t0, eval_s=t2 - t1)
    d = Path(a.outdir); d.mkdir(parents=True, exist_ok=True)
    f = d / f"{a.method}_n{a.n}_s{a.seed}_k{a.steps}.json"
    f.write_text(json.dumps(out))
    print(f.name, f"score={out['score']:.3f} frac80={out['frac80']:.3f} train={t1-t0:.0f}s eval={t2-t1:.0f}s")
