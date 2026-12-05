# Flappy Bird RL

[![CI](https://github.com/ravhello/Flappy-Bird-Reinforcement-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/ravhello/Flappy-Bird-Reinforcement-Learning/actions/workflows/ci.yml)

A reproducible comparison of **first-visit Monte Carlo** and **SARSA(λ)** on
a compact, text-based Gymnasium environment. Both tabular agents receive the
same screen encoding and train under the same interaction budget.

![Side-by-side replay of Monte Carlo and SARSA(λ) on the same held-out episode](visualizations/benchmark-replay.gif)

The replay shows recorded observations and decisions from the final policies
for training seed `11` and held-out environment seed `91001`. This pair was
fixed before running the benchmark. The animation shows the first 80 steps
and ends with the full episode scores.

## Results

### Primary comparison at 1,000 steps

| Algorithm | Mean obstacles passed | SD across training-run means | Episodes reaching the step cap |
| --- | ---: | ---: | ---: |
| Monte Carlo | 92.58 | 13.48 | 180 / 200 |
| SARSA(λ) | 99.00 | 0.00 | 200 / 200 |

SARSA(λ) reached the cap more consistently in this benchmark. The mean paired
difference was **+6.42 obstacles**, with three of the five training-seed pairs
tied. A percentile bootstrap over the five paired training runs gives a
descriptive 95% interval of **[0.00, 18.62]** for the difference, conditional
on this shared set of evaluation seeds.

[Protocol and summary](results/benchmark.json) ·
[Training episodes](results/training.csv) ·
[Held-out episodes](results/evaluation.csv) ·
[Replay trace](results/trajectories.json)

![Training scores over environment interactions for both algorithms](visualizations/benchmark-training.png)

![Held-out score comparison across matched training runs](visualizations/benchmark-heldout.png)

### Sensitivity check at 5,000 steps

The primary benchmark reached the 1,000-step cap in 380 of 400 episodes.
The follow-up extends the evaluation horizon to 5,000 steps with the same
trained policies and paired episode seeds.

| Algorithm | Mean obstacles passed | Episodes reaching the step cap |
| --- | ---: | ---: |
| Monte Carlo | 425.39 | 160 / 200 |
| SARSA(λ) | 499.00 | 200 / 200 |

SARSA(λ) again reached the cap more often. Three training-seed pairs still
tied, and seed `71` accounted for most of the **+73.62** mean paired difference.
With 360 of 400 episodes capped at this horizon, both comparisons describe
performance over a fixed evaluation window.

[Longer-horizon summary](results/benchmark-5000.json) ·
[Longer-horizon episodes](results/evaluation-5000.csv)

## Experiment design

| Setting | Published benchmark |
| --- | --- |
| Training seeds | 11, 23, 37, 53, 71 |
| Training budget | 100,000 environment transitions per algorithm and seed |
| Held-out environment seeds | 91001–91040, shared by both algorithms |
| Episode horizon | 1,000 environment steps |

- **Environment.** `TextFlappyBird-screen-v0` from the pinned
  [Text Flappy Bird Gym simulator](https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym).
  Both agents use the same 20 × 15 screen, gap size of 4 and discrete
  observation encoding.
- **Policies.** First-visit Monte Carlo estimates action values from
  completed episode returns. SARSA(λ) updates from the next on-policy action
  and applies accumulating eligibility traces.
- **Evaluation.** Each run is trained from scratch. Final greedy policies
  are evaluated on a common set of episode seeds held out from training.
  The primary metric is the simulator's native score, the count of obstacles
  passed. Episode length and return are recorded separately. A run that
  reaches the horizon contributes its score at that horizon.
- **Reporting.** An independent training run is the unit of comparison.
  Each run's held-out score is averaged across evaluation episodes before
  computing aggregate means and spread across runs.

The simulator uses Python's random generator for obstacle placement. Each
episode seeds that generator and the Gymnasium reset, while policies use
their own random generators. The [protocol JSON](results/benchmark.json)
records the initialization, exploration schedule, trace settings and cutoff
rules used for this run.

## Reproduce

Use Python 3.12 and Git in a fresh virtual environment.

```sh
python -m venv .venv
```

Activate the environment and run:

```sh
python -m pip install -r requirements-dev.txt
python -m flappy_rl --workers 5 --out results
python tools/render_benchmark.py
python -m pytest -q
```

To rerun the sensitivity check in a separate output directory:

```sh
python -m flappy_rl --workers 5 --eval-max-steps 5000 --out ../flappy-rl-5000
```

The benchmark runs headlessly on CPU. The renderer reads the recorded results
and exports the two figures and replay. Use `python -m flappy_rl --smoke` for a
short check. On Windows you can use `.\.venv\Scripts\python.exe` for each
command after creating the environment.

The [original notebook](flappy.ipynb) and saved tables document the earlier
experiment. The benchmark retrains both agents from scratch.

## References

[Text Flappy Bird Gym](https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym) ·
[Gymnasium environment API](https://gymnasium.farama.org/api/env/) ·
[Sutton and Barto, Reinforcement Learning: An Introduction](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)
