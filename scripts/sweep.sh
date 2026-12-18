#!/bin/sh
# Full experiment. Re-running skips finished runs. PAR = parallel processes.
cd "$(dirname "$0")/.." || exit 1
PAR=${PAR:-8}
for cfg in "diffusion 40000"; do
  set -- $cfg
  for s in 0 1 2; do for n in 10 25 50 100 200; do
    [ -f "results/runs/$1_n${n}_s${s}_k$2.json" ] || echo "$1 $n $2 $s"
  done; done
done | xargs -P "$PAR" -n 4 sh -c '.venv/bin/python scripts/run.py --method $0 --n $1 --steps $2 --seed $3 2>&1 | grep -v "^objc"'
echo SWEEP_DONE
