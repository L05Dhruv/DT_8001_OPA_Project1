# Analysis plan

Written after the pilot and before the main sweep.

## Question
How does closed-loop Push-T performance change with the number of demonstrations
(10, 25, 50, 100, 200)? Does the answer hold across training budgets and policy types?

## Planned runs (seeds 0-4)
- **Main:** diffusion policy and a regression baseline ("BC": predicts action chunks,
  trained with mean squared error), 40k gradient steps each.
- **Budget check:** diffusion policy at 10k and 80k steps.

## Metrics
Each policy is evaluated on 200 episodes.
- **Primary:** average score, where an episode's score is min(best coverage / 0.95, 1).
- **Secondary:** fraction of episodes with best coverage above 0.80.

Coverage above 0.95 is recorded but not used for claims, because only 3% of the
replayed demonstrations reach it.

## Rules
- Every run uses the same start states (environment seeds 100000-100199).
- Only the final EMA (averaged) weights are evaluated, with no checkpoint selection.
- Results are reported as mean, standard deviation and 95% t-interval over seeds.
- Each seed fixes the demo order (so smaller sets are nested in larger ones),
  initialisation, batches and sampling noise.
- No run is dropped or repeated because of its score.

## Pilot
The pilot used seed 99, start seeds from 900000 and 100 episodes (`results/pilot/`).
It motivated testing three training budgets. Network size, learning rate and horizons
were set once and not tuned.

## Amendment, before any main-sweep run had finished

Scope cut to match laptop capabilities: diffusion policy only, 40k steps, seeds 0-2 (15 runs). 

Dropped: the regression baseline, the 10k and 80k budget runs, and seeds 3-4. 

Intervals use Student t with 2 degrees of freedom. Budget sensitivity now rests on the single-seed pilot only.
