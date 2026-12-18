# How many demonstrations does a Push-T policy need?

Demonstration-efficiency curve for low-dimensional Push-T: diffusion policy, five
dataset sizes (10 to 200), three seeds, 40k training steps. CPU only.


## Reproduce

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/check_data.py   # downloads data, checks it against the simulator
.venv/bin/python scripts/reference.py    # "agent never moves" floor
scripts/sweep.sh                         # 15 runs; PAR=4 scripts/sweep.sh for fewer processes
.venv/bin/python scripts/analyze.py      # tables and figures
cd report && pdflatex report.tex && pdflatex report.tex
```

`sweep.sh` skips runs whose result file exists. Move `results/runs` aside to recompute.

One run on its own:

```bash
.venv/bin/python scripts/run.py --method diffusion --n 50 --seed 0 --steps 40000
```

## Layout

| Path | Contents |
|---|---|
| `PLAN.md` | Metrics and analysis, fixed before the main sweep |
| `scripts/data.py` | Dataset download (pinned revision) and loading |
| `scripts/run.py` | Policy, training, closed-loop evaluation |
| `results/runs/` | One JSON per run, including every episode's best coverage |
| `results/pilot/` | Pilot used to choose the training budgets |

## Data

`lerobot/pusht_keypoints` on the Hugging Face Hub (206 demonstrations), originally
collected for Diffusion Policy (Chi et al., 2023). Simulator: `gym-pusht`.
