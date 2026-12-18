"""Turn results/runs/*.json into the figures and tables used in the report."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

R = Path("results"); F = Path("report"); F.mkdir(exist_ok=True)
NS, SEEDS = [10, 25, 50, 100, 200], range(3)
CONFIGS = [(("diffusion", 40000), "Diffusion, 40k steps", "#2a78d6", "-", "o")]
T975 = 4.303  # Student t, 2 degrees of freedom
runs = [json.loads(p.read_text()) for p in sorted((R / "runs").glob("*.json"))]
df = pd.DataFrame([{k: r[k] for k in ("method", "n", "seed", "steps", "score", "frac80",
                    "success95", "train_s", "eval_s", "n_params")} for r in runs])
assert len(df) == 15 and not df.duplicated(["method", "steps", "n", "seed"]).any(), len(df)
df.to_csv(R / "all_runs.csv", index=False)

def grid(key, metric):
    d = df[(df.method == key[0]) & (df.steps == key[1])]
    return d.pivot(index="seed", columns="n", values=metric).loc[list(SEEDS), NS].to_numpy()

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
ref = json.loads((R / "reference.json").read_text())
checks = json.loads((R / "data_checks.json").read_text())

def curve(metric, ylabel, name, floor, demo):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (key, label, c, ls, m) in enumerate(CONFIGS):
        g = grid(key, metric); x = np.array(NS)
        ax.errorbar(x, g.mean(0), yerr=T975 * g.std(0, ddof=1) / np.sqrt(3), label=label,
                    color=c, ls=ls, marker=m, ms=5, lw=2, capsize=2)
    for y, t, va in ((demo, "demonstrations replayed", "bottom"), (floor, "agent never moves", "bottom")):
        ax.axhline(y, color="0.6", lw=0.8, ls=":"); ax.text(9.5, y + .008, t, color="0.4", fontsize=7, va=va)
    ax.set_xscale("log"); ax.set_xticks(NS, [str(n) for n in NS]); ax.minorticks_off()
    ax.set_xlabel("Number of demonstrations (log scale)"); ax.set_ylabel(ylabel); ax.set_ylim(0, 1.08)
    ax.grid(axis="y", color="0.92"); 
    fig.tight_layout(); fig.savefig(F / name); fig.savefig(F / name.replace(".pdf", ".png"), dpi=180); plt.close(fig)

curve("score", "Score (95% t-interval, 3 seeds)", "fig_score.pdf", ref["noop_score"], checks["replay_score"])
curve("frac80", "Fraction of episodes over 80% coverage", "fig_frac80.pdf", ref["noop_frac80"], checks["replay_frac_over_080"])

summary, text = {}, []
for metric, name in (("score", "tab_score.tex"), ("frac80", "tab_frac80.tex")):
    rows = [r"\begin{tabular}{lccccc}", r"\toprule",
            "Policy, training steps & " + " & ".join(f"$N={n}$" for n in NS) + r" \\", r"\midrule"]
    for key, label, *_ in CONFIGS:
        g = grid(key, metric); m, s = g.mean(0), g.std(0, ddof=1)
        rows.append(label.replace(" steps", "") + " & " + " & ".join(f"{a:.2f} $\\pm$ {b:.2f}" for a, b in zip(m, s)) + r" \\")
        summary[f"{key[0]}_{key[1]}_{metric}"] = dict(mean=m.round(4).tolist(), std=s.round(4).tolist(),
                                                     per_seed=g.round(4).tolist())
        text.append(f"{label:28s}{metric:7s}" + "  ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(m, s)))
    rows += [r"\bottomrule", r"\end{tabular}"]; (F / name).write_text("\n".join(rows))

# paired per-seed differences for adjacent N, and diffusion minus BC at 40k
text.append("\nPaired score differences: mean [95% t-interval], seeds improving/5")
def paired(d): h = T975 * d.std(ddof=1) / np.sqrt(3); return f"{d.mean():+.3f} [{d.mean()-h:+.3f}, {d.mean()+h:+.3f}] {(d>0).sum()}/3"
for key, label, *_ in CONFIGS:
    g = grid(key, "score")
    for i in range(4): text.append(f"{label}: {NS[i]}->{NS[i+1]}: {paired(g[:, i+1] - g[:, i])}")
text.append(f"\nsuccess95 max over runs {df.success95.max():.3f}")
for key, label, *_ in CONFIGS: text.append(f"{label} success95 " + str(grid(key, "success95").mean(0).round(3).tolist()))
text.append(f"train hours total {df.train_s.sum()/3600:.2f}; eval hours {df.eval_s.sum()/3600:.2f}; params {sorted(set(df.n_params))}")
text.append(df.groupby("steps").train_s.median().to_string())
(R / "summary.json").write_text(json.dumps(summary, indent=1))
(R / "summary.txt").write_text("\n".join(text)); print("\n".join(text))

# distribution of per-episode outcomes, pooled over seeds
fig, ax = plt.subplots(figsize=(5.5, 2.9))
for n, c, ls in zip(NS, ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"], ["-", "--", "-.", (0, (1, 1)), "-"]):
    b = np.sort(np.concatenate([r["per_episode_best_coverage"] for r in runs if r["n"] == n]))
    ax.plot(b, np.arange(1, len(b) + 1) / len(b), color=c, ls=ls, lw=2, label=f"{n} demos")
    print(n, "frac<0.2", round(float((b < .2).mean()), 3))
ax.set_xlabel("Best coverage reached in the episode"); ax.set_ylabel("Fraction of episodes at or below")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(color="0.92"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / "fig_ecdf.pdf"); fig.savefig(F / "fig_ecdf.png", dpi=180)
