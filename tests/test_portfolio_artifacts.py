"""Check consistency of the results and media rendered in the README."""

import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean

from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VISUALIZATIONS = ROOT / "visualizations"
METHODS = {"monte_carlo", "sarsa_lambda"}


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def episode_panel(name):
    rows = read_csv(name)
    panel = {
        (row["algorithm"], int(row["train_seed"]), int(row["eval_seed"])): row
        for row in rows
    }
    assert len(panel) == len(rows)
    return panel


def test_training_runs_share_the_declared_interaction_budget():
    config = read_json("benchmark.json")["config"]
    rows = read_csv("training.csv")
    consumed = {}
    for row in rows:
        key = (row["algorithm"], int(row["train_seed"]))
        consumed[key] = consumed.get(key, 0) + int(row["episode_steps"])
        assert consumed[key] == int(row["total_env_steps"])
    expected = itertools.product(METHODS, config["training_seeds"])
    assert consumed == {key: config["training_transitions_per_run"] for key in expected}


def test_published_comparison_uses_one_matched_heldout_panel():
    report = read_json("benchmark.json")
    config = report["config"]
    training_seeds = config["training_seeds"]
    evaluation_seeds = config["held_out_episode_seeds"]
    assert len(set(training_seeds)) >= 5
    assert len(set(evaluation_seeds)) >= 20
    assert set(training_seeds).isdisjoint(evaluation_seeds)

    by_episode = episode_panel("evaluation.csv")
    assert set(by_episode) == set(itertools.product(METHODS, training_seeds, evaluation_seeds))

    by_method = {}
    for method in METHODS:
        run_means = [
            mean(int(by_episode[method, train_seed, eval_seed]["score"]) for eval_seed in evaluation_seeds)
            for train_seed in training_seeds
        ]
        by_method[method] = mean(run_means)
        assert report["algorithms"][method]["mean_score"] == pytest.approx(by_method[method])
    assert report["paired"]["mean_score_difference"] == pytest.approx(
        by_method["sarsa_lambda"] - by_method["monte_carlo"]
    )


def test_longer_evaluation_preserves_pairing_and_terminal_episodes():
    primary = read_json("benchmark.json")
    longer = read_json("benchmark-5000.json")
    longer_config = dict(longer["config"])
    assert longer_config.pop("evaluation_max_episode_steps") == 5000
    assert longer_config == primary["config"]

    original_rows = episode_panel("evaluation.csv")
    longer_rows = episode_panel("evaluation-5000.csv")
    assert original_rows.keys() == longer_rows.keys()
    for key, original in original_rows.items():
        extended = longer_rows[key]
        if original["cutoff"] == "terminal":
            assert extended == original
        else:
            assert int(original["steps"]) == 1000
            assert 1000 <= int(extended["steps"]) <= 5000
            assert int(extended["score"]) >= int(original["score"])

    means = {}
    for method in METHODS:
        means[method] = mean(int(row["score"]) for key, row in longer_rows.items() if key[0] == method)
        assert longer["algorithms"][method]["mean_score"] == pytest.approx(means[method])
    assert longer["paired"]["mean_score_difference"] == pytest.approx(
        means["sarsa_lambda"] - means["monte_carlo"]
    )


def test_replay_matches_the_declared_pair_and_heldout_scores():
    report = read_json("benchmark.json")
    replay = read_json("trajectories.json")
    pair = report["config"]["representative"]
    assert (replay["train_seed"], replay["eval_seed"]) == (pair["train_seed"], pair["eval_seed"])

    selected = {
        row["algorithm"]: row for row in read_csv("evaluation.csv")
        if int(row["train_seed"]) == replay["train_seed"] and int(row["eval_seed"]) == replay["eval_seed"]
    }
    assert {trace["algorithm"] for trace in replay["trajectories"]} == METHODS
    assert len(replay["trajectories"]) == len(METHODS)
    for trace in replay["trajectories"]:
        episode = selected[trace["algorithm"]]
        frames = trace["frames"]
        steps = int(episode["steps"])
        assert [frame["step"] for frame in frames] == list(range(steps + 1))
        assert frames[-1]["score"] == int(episode["score"])


def test_published_figures_are_distinct_and_replay_is_animated():
    figures = [VISUALIZATIONS / name for name in ("benchmark-training.png", "benchmark-heldout.png")]
    assert len({hashlib.sha256(path.read_bytes()).digest() for path in figures}) == len(figures)
    for path in figures:
        with Image.open(path) as figure:
            assert figure.format == "PNG"
            figure.verify()
    with Image.open(VISUALIZATIONS / "benchmark-replay.gif") as replay:
        assert replay.format == "GIF"
        assert replay.n_frames > 1
        assert replay.info.get("loop") == 0
