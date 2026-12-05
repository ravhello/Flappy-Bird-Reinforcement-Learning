"""Run a fixed-budget, seeded comparison on the original text-screen environment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import mean, median, stdev
import time

from .agents import (
    DISCOUNT,
    INITIAL_Q,
    TRACE_CUTOFF,
    MonteCarlo,
    SarsaLambda,
    TabularPolicy,
    exploration_rate,
    learning_rate,
    trace_decay,
)
from .environment import (
    ENVIRONMENT_ID,
    ENVIRONMENT_OPTIONS,
    SIMULATOR_REVISION,
    encode_state,
    make_environment,
    reset_environment,
    trajectory_frame,
)


ALGORITHMS = ("monte_carlo", "sarsa_lambda")
TRAIN_SEEDS = (11, 23, 37, 53, 71)
EVAL_SEEDS = tuple(range(91001, 91041))
TRAIN_STEPS = 100_000
MAX_EPISODE_STEPS = 1000
TRAIN_CSV = ("algorithm", "train_seed", "episode", "total_env_steps", "episode_score",
             "episode_reward", "episode_steps", "cutoff")
EVAL_CSV = ("algorithm", "train_seed", "eval_seed", "score", "steps", "episode_reward", "cutoff")


@dataclass(frozen=True)
class Run:
    algorithm: str
    train_seed: int
    train_steps: int
    eval_seeds: tuple[int, ...]
    eval_max_steps: int = MAX_EPISODE_STEPS


def training_episode_seed(train_seed: int, episode: int) -> int:
    # Separate the deterministic training streams from the small held-out seeds.
    return (1 << 48) + (train_seed << 32) + episode


def train(run: Run) -> tuple[TabularPolicy, list[dict]]:
    monte_carlo = run.algorithm == "monte_carlo"
    policy = MonteCarlo(run.train_seed) if monte_carlo else SarsaLambda(run.train_seed)
    environment = make_environment()
    history = []
    total_steps = 0
    try:
        while total_steps < run.train_steps:
            episode = len(history) + 1
            progress = total_steps / run.train_steps
            epsilon = exploration_rate(progress)
            alpha = learning_rate(progress)
            lambda_ = trace_decay(progress)
            observation, info = reset_environment(environment, training_episode_seed(run.train_seed, episode))
            state = encode_state(observation)
            action = policy.action(state, epsilon)
            samples = []
            episode_reward = 0
            episode_steps = 0
            if isinstance(policy, SarsaLambda):
                policy.reset_episode()

            while True:
                pair = state, action
                observation, reward, terminated, truncated, info = environment.step(action)
                episode_steps += 1
                total_steps += 1
                episode_reward += reward
                horizon = truncated or episode_steps == MAX_EPISODE_STEPS
                done = terminated or horizon
                budget_hit = total_steps == run.train_steps

                next_pair = None
                if not done and (not monte_carlo or not budget_hit):
                    next_state = encode_state(observation)
                    next_pair = next_state, policy.action(next_state, epsilon)

                if isinstance(policy, MonteCarlo):
                    samples.append((pair, reward))
                else:
                    policy.update(pair, reward, next_pair, alpha=alpha, lambda_=lambda_)

                if done or budget_hit:
                    cutoff = "terminal" if terminated else "max_steps" if horizon else "budget"
                    break
                state, action = next_pair

            # First-visit MC only learns from complete (possibly time-capped) episodes.
            # SARSA updates online, so the final partial episode can still bootstrap.
            if isinstance(policy, MonteCarlo) and cutoff != "budget":
                policy.update_episode(samples)
            history.append({
                "algorithm": run.algorithm, "train_seed": run.train_seed,
                "episode": episode, "total_env_steps": total_steps,
                "episode_score": int(info["score"]), "episode_reward": int(episode_reward),
                "episode_steps": episode_steps, "cutoff": cutoff,
            })
    finally:
        environment.close()
    return policy, history


def evaluate(run: Run, policy: TabularPolicy) -> tuple[list[dict], dict | None]:
    environment = make_environment()
    records = []
    trajectory = None
    try:
        for seed in run.eval_seeds:
            observation, info = reset_environment(environment, seed)
            keep_frames = run.train_seed == TRAIN_SEEDS[0] and seed == EVAL_SEEDS[0]
            frames = [trajectory_frame(environment, info, 0, None)] if keep_frames else None
            reward_sum = 0
            for step in range(1, run.eval_max_steps + 1):
                action = policy.action(encode_state(observation))
                observation, reward, terminated, truncated, info = environment.step(action)
                reward_sum += reward
                if frames is not None:
                    frames.append(trajectory_frame(environment, info, step, action))
                if terminated or truncated:
                    break
            record = {
                "algorithm": run.algorithm, "train_seed": run.train_seed, "eval_seed": seed,
                "score": int(info["score"]), "steps": step, "episode_reward": int(reward_sum),
                "cutoff": "terminal" if terminated else "max_steps",
            }
            records.append(record)
            if frames is not None:
                trajectory = {
                    "algorithm": run.algorithm, "score": record["score"], "steps": step,
                    "cutoff": record["cutoff"], "frames": frames,
                }
    finally:
        environment.close()
    return records, trajectory


def train_and_evaluate(run: Run) -> tuple[list[dict], list[dict], dict | None]:
    policy, training = train(run)
    evaluation, trajectory = evaluate(run, policy)
    return training, evaluation, trajectory


def spread(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def bootstrap_interval(differences: list[float]) -> list[float]:
    # Resample matched training seeds, retaining the shared held-out episode set.
    rng = random.Random(125001)
    estimates = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(10_000))
    return [estimates[249], estimates[9749]]


def summarize(training: list[dict], evaluation: list[dict],
              train_seeds: tuple[int, ...], eval_seeds: tuple[int, ...], train_steps: int) -> dict:
    summaries = {}
    per_seed = {}
    for algorithm in ALGORITHMS:
        tests = [row for row in evaluation if row["algorithm"] == algorithm]
        scores = [row["score"] for row in tests]
        runs = [row for row in training if row["algorithm"] == algorithm]
        per_seed[algorithm] = [mean(row["score"] for row in tests if row["train_seed"] == seed)
                               for seed in train_seeds]
        summaries[algorithm] = {
            "mean_score": mean(scores),
            "median_score": median(scores),
            "max_score": max(scores),
            "mean_steps": mean(row["steps"] for row in tests),
            "zero_score_rate": scores.count(0) / len(scores),
            "capped_eval_episodes": sum(row["cutoff"] == "max_steps" for row in tests),
            "completed_training_episodes": sum(row["cutoff"] != "budget" for row in runs),
            "run_mean_score_std": spread(per_seed[algorithm]),
            "run_mean_scores": [{"train_seed": seed, "mean_score": value}
                                for seed, value in zip(train_seeds, per_seed[algorithm])],
        }
    differences = [sarsa - mc for sarsa, mc in zip(per_seed["sarsa_lambda"], per_seed["monte_carlo"])]
    return {
        "schema_version": 1,
        "config": {
            "environment": ENVIRONMENT_ID, "environment_options": ENVIRONMENT_OPTIONS,
            "simulator_revision": SIMULATOR_REVISION,
            "versions": {package: version(package) for package in ("gymnasium", "numpy", "text-flappy-bird-gym")},
            "training_seeds": train_seeds, "held_out_episode_seeds": eval_seeds,
            "training_transitions_per_run": train_steps, "max_episode_steps": MAX_EPISODE_STEPS,
            "selection": "Evaluate the final policy of every training seed without exploration or model selection.",
            "primary_metric": "simulator info.score (pipes passed)",
            "native_reward": "+1 per transition, including the terminal transition",
            "state": "Notebook bins: closest pipe ahead on the width-first screen, relative gap center, absolute player height.",
            "training_episode_seed": "(1 << 48) + (train_seed << 32) + episode (1-indexed); seed Python random and Gymnasium.",
            "q_initial": INITIAL_Q, "gamma": DISCOUNT,
            "policy": "epsilon-greedy with lowest action on Q ties",
            "schedule_progress": "consumed training transitions / total budget at each episode start",
            "epsilon": "0.5 below 0.1 progress; 0.3 below 0.3; else max(0.001, 0.2 * exp(-3 * progress))",
            "monte_carlo": "first-visit arithmetic mean of discounted returns; drop final episode if the budget interrupts it",
            "sarsa_lambda": {
                "alpha": "max(0.01, 0.1 * (1 - progress))",
                "lambda": "0.9 - 0.4 * progress",
                "trace": "accumulate; clear at episode reset; drop below cutoff after decay by gamma * lambda",
                "trace_cutoff": TRACE_CUTOFF,
            },
            "horizon": "Terminal and max-episode-step transitions have zero bootstrap; SARSA bootstraps across a budget-only cutoff.",
            "representative": {"train_seed": train_seeds[0], "eval_seed": eval_seeds[0]},
        },
        "algorithms": summaries,
        "paired": {
            "contrast": "sarsa_lambda minus monte_carlo",
            "mean_score_difference": mean(differences),
            "bootstrap_95_percent_interval": bootstrap_interval(differences),
            "bootstrap_unit": "paired training seed, conditional on the fixed shared evaluation seeds",
            "paired_train_seeds": len(train_seeds),
            "seed_differences": [{"train_seed": seed, "score_difference": difference}
                                 for seed, difference in zip(train_seeds, differences)],
        },
    }


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_benchmark(output: Path, train_steps: int, workers: int, smoke: bool,
                  eval_max_steps: int = MAX_EPISODE_STEPS) -> dict:
    train_seeds = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    eval_seeds = EVAL_SEEDS[:3] if smoke else EVAL_SEEDS
    runs = [Run(algorithm, seed, train_steps, eval_seeds, eval_max_steps)
            for algorithm in ALGORITHMS for seed in train_seeds]
    training, evaluation, trajectories = [], [], []

    if workers == 1:
        results = map(train_and_evaluate, runs)
        for run, result in zip(runs, results):
            collect_run(run, result, training, evaluation, trajectories)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(runs))) as executor:
            for run, result in zip(runs, executor.map(train_and_evaluate, runs)):
                collect_run(run, result, training, evaluation, trajectories)

    report = summarize(training, evaluation, train_seeds, eval_seeds, train_steps)
    if eval_max_steps != MAX_EPISODE_STEPS:
        report["config"]["evaluation_max_episode_steps"] = eval_max_steps
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "training.csv", training, TRAIN_CSV)
    write_csv(output / "evaluation.csv", evaluation, EVAL_CSV)
    write_json(output / "trajectories.json", {
        "schema_version": 1, "train_seed": train_seeds[0], "eval_seed": eval_seeds[0],
        "width": ENVIRONMENT_OPTIONS["width"], "height": ENVIRONMENT_OPTIONS["height"],
        "gap_size": ENVIRONMENT_OPTIONS["pipe_gap"], "y_increases_down": True,
        "position_unit": "simulator cells", "trajectories": trajectories,
    })
    write_json(output / "benchmark.json", report)
    return report


def collect_run(run: Run, result: tuple[list[dict], list[dict], dict | None],
                training: list[dict], evaluation: list[dict], trajectories: list[dict]) -> None:
    rows, scores, trajectory = result
    training.extend(rows)
    evaluation.extend(scores)
    if trajectory is not None:
        trajectories.append(trajectory)
    print(f"{run.algorithm:12} seed {run.train_seed:2}: {len(rows):5} training episodes, "
          f"{mean(row['score'] for row in scores):.2f} held-out mean score", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Artifact directory (defaults to results, or smoke-results for --smoke).")
    parser.add_argument("--train-steps", type=int, help="Transitions per run (default 100000, or 240 in smoke mode).")
    parser.add_argument("--workers", type=int, default=1, help="Number of independent training processes.")
    parser.add_argument("--eval-max-steps", type=int, default=MAX_EPISODE_STEPS,
                        help="Evaluation horizon only (default 1000). Training always uses a 1000-step horizon.")
    parser.add_argument("--smoke", action="store_true", help="Run one training seed and three held-out seeds.")
    args = parser.parse_args()
    train_steps = args.train_steps if args.train_steps is not None else (240 if args.smoke else TRAIN_STEPS)
    if min(train_steps, args.workers, args.eval_max_steps) < 1:
        parser.error("--train-steps, --workers and --eval-max-steps must be positive")
    output = args.out or Path("smoke-results" if args.smoke else "results")
    start = time.perf_counter()
    run_benchmark(output, train_steps, args.workers, args.smoke, args.eval_max_steps)
    print(f"Wrote {output} in {time.perf_counter() - start:.1f} s.")
