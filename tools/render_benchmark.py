"""Render the benchmark's persisted results without running the environment."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"monte_carlo": "Monte Carlo", "sarsa_lambda": "SARSA(λ)"}
ALGORITHMS = tuple(LABELS)
COLORS = {"monte_carlo": "#166b99", "sarsa_lambda": "#a84d14"}
MOVIE_COLORS = {"monte_carlo": "#6ebff0", "sarsa_lambda": "#ffb479"}
STYLES = {"monte_carlo": "-", "sarsa_lambda": "--"}
MARKERS = {"monte_carlo": "o", "sarsa_lambda": "D"}
PAPER = "#ffffff"
INK = "#162535"
MUTED = "#536477"
GRID = "#dbe3eb"
MOVIE_BG = "#10202c"
MOVIE_PANEL = "#152b3a"
MOVIE_INK = "#f0f7fc"
MOVIE_MUTED = "#bccddd"
MOVIE_GRID = "#345062"
REPLAY_PREVIEW_STEPS = 80

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def rolling_mean(values, width):
    values = np.asarray(values, dtype=float)
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - width)
    cumulative = np.r_[0.0, np.cumsum(values)]
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def training_curves(rows, window):
    grouped = {algorithm: defaultdict(list) for algorithm in ALGORITHMS}
    for row in rows:
        algorithm = row["algorithm"]
        if algorithm in grouped and row.get("cutoff") != "budget":
            grouped[algorithm][int(row["train_seed"])].append(
                (int(row["total_env_steps"]), float(row["episode_score"]))
            )
    curves = {}
    for algorithm, runs in grouped.items():
        if not runs:
            raise ValueError(f"No training logs for {algorithm}")
        curves[algorithm] = []
        for values in runs.values():
            steps, scores = map(np.asarray, zip(*sorted(values), strict=True))
            if len(steps) < 2 or not (np.diff(steps) > 0).all():
                raise ValueError(f"Training steps must increase in every {algorithm} run")
            curves[algorithm].append((steps, rolling_mean(scores, window)))
    return curves


def clean_axes(axis, *, vertical_grid=False):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x" if vertical_grid else "y", color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=7)


def save_training(rows, window, output):
    curves = training_curves(rows, window)
    fig, axis = plt.subplots(figsize=(11.2, 5.35), facecolor=PAPER)
    fig.subplots_adjust(left=.095, right=.965, top=.76, bottom=.222)
    fig.text(.095, .920, "Training progress by environment budget",
             fontsize=22, weight="bold", color=INK)
    fig.text(.095, .864, f"Trailing {window}-episode mean of native score, excluding final budget cutoffs",
             fontsize=12, color=MUTED)
    clean_axes(axis)

    legend = []
    uses_spread = False
    for algorithm, runs in curves.items():
        color, style = COLORS[algorithm], STYLES[algorithm]
        for steps, smooth in runs:
            axis.plot(steps, smooth, color=color, linestyle=style, linewidth=1.1, alpha=.24)

        lo = max(steps[0] for steps, _ in runs)
        hi = min(steps[-1] for steps, _ in runs)
        if lo >= hi:
            raise ValueError(f"No common training-step range for {algorithm}")
        grid = np.linspace(lo, hi, 280)
        series = np.asarray([np.interp(grid, steps, values) for steps, values in runs])
        if len(runs) > 1:
            lower, upper = np.quantile(series, [.25, .75], axis=0)
            axis.fill_between(grid, lower, upper, color=color, alpha=.12, linewidth=0)
            uses_spread = True
        axis.plot(grid, np.median(series, axis=0), color=color, linestyle=style, linewidth=2.7)
        legend.append(Line2D([], [], color=color, linestyle=style, linewidth=2.7,
                             label=f"{LABELS[algorithm]}  ·  {len(runs)} training runs"))

    axis.legend(handles=legend, loc="upper left", bbox_to_anchor=(0, 1.15), ncol=2,
                frameon=False, handlelength=3.2, columnspacing=2.1, borderaxespad=0)
    axis.set(xlabel="Environment steps", ylabel="Mean obstacles passed per episode",
             xlim=(0, None), ylim=(0, None))
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.yaxis.set_major_locator(MaxNLocator(6))
    explainer = "Thin lines show individual runs. Bold lines show the median on their common step range."
    description = "Shading shows the middle 50% across runs (descriptive spread)."
    fig.text(.095, .095, explainer, fontsize=9.5, color=MUTED)
    if uses_spread:
        fig.text(.095, .059, description, fontsize=9.5, color=MUTED)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def paired_results(rows):
    scores = {algorithm: {} for algorithm in ALGORITHMS}
    for row in rows:
        algorithm = row["algorithm"]
        if algorithm not in scores:
            continue
        key = (int(row["train_seed"]), int(row["eval_seed"]))
        if key in scores[algorithm]:
            raise ValueError(f"Duplicate held-out trial for {algorithm}: {key}")
        scores[algorithm][key] = float(row["score"])
    first, second = [scores[algorithm] for algorithm in ALGORITHMS]
    if not first or first.keys() != second.keys():
        raise ValueError("Both algorithms need the same nonempty (train_seed, eval_seed) pairs")
    trained = sorted({key[0] for key in first})
    heldout = sorted({key[1] for key in first})
    if len(first) != len(trained) * len(heldout):
        raise ValueError("Each training run must use the same held-out episodes")
    means = {algorithm: np.array([np.mean([scores[algorithm][run, seed] for seed in heldout])
                                  for run in trained])
             for algorithm in ALGORITHMS}
    return trained, heldout, means


def save_heldout(rows, output):
    trained, heldout, means = paired_results(rows)
    first, second = [means[algorithm] for algorithm in ALGORITHMS]
    deltas = second - first
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.65), facecolor=PAPER,
                                     gridspec_kw={"width_ratios": [1.02, 1]})
    fig.subplots_adjust(left=.105, right=.965, top=.765, bottom=.225, wspace=.37)
    fig.text(.105, .922, "Held-out scores, paired by training run",
             fontsize=22, weight="bold", color=INK)
    fig.text(.105, .869, f"{len(trained)} training runs per algorithm · {len(heldout)} matched held-out episodes per run",
             fontsize=12, color=MUTED)
    clean_axes(left)
    clean_axes(right, vertical_grid=True)

    # Give tied observations a small horizontal offset without changing their scores.
    offsets = np.linspace(-.075, .075, len(trained)) if len(trained) > 1 else [0]
    for offset, start, finish in zip(offsets, first, second, strict=True):
        left.plot([offset, 1 + offset], [start, finish], color="#92a4b7",
                  linewidth=1.2, alpha=.82, zorder=2)
    for i, algorithm in enumerate(ALGORITHMS):
        left.scatter(i + np.asarray(offsets), means[algorithm], s=56, marker=MARKERS[algorithm],
                     color=COLORS[algorithm], edgecolors=PAPER, linewidths=.7, zorder=3)
    left.set(xlim=(-.28, 1.28), ylim=(-.24, max(first.max(), second.max(), 1) * 1.10),
             ylabel="Mean score per held-out episode")
    left.set_xticks([0, 1], [LABELS[algorithm] for algorithm in ALGORITHMS])
    left.set_title("Mean score by algorithm", fontsize=13, weight="bold", loc="left", pad=12)

    right.axvline(0, color="#697e92", linestyle="--", linewidth=1.1, zorder=1)
    for index, delta in enumerate(deltas):
        right.plot([0, delta], [index, index], color="#9bafbf", linewidth=1.2, zorder=2)
    right.scatter(deltas, range(len(trained)), color="#295777", s=56, edgecolors=PAPER, linewidths=.7, zorder=3)
    spread = max(abs(deltas).max(), .25)
    right.set(xlim=(-spread * 1.20, spread * 1.20), ylim=(len(trained) - .55, -.45),
              xlabel="SARSA(λ) minus Monte Carlo")
    right.set_yticks(range(len(trained)), [f"Seed {run}" for run in trained])
    right.xaxis.set_major_locator(MaxNLocator(5))
    right.set_title("Difference within each pair", fontsize=13, weight="bold", loc="left", pad=12)

    fig.text(.105, .118, f"Mean paired difference  {np.mean(deltas):+.2f}     "
                        f"Observed range  {deltas.min():+.2f} to {deltas.max():+.2f}",
             fontsize=10.4, weight="bold", color=INK)
    fig.text(.105, .078, "Each pair averages the same held-out episodes. Range is descriptive spread across training runs.",
             fontsize=9.2, color=MUTED)
    capped = [row for row in rows if row["algorithm"] in ALGORITHMS and row.get("cutoff") == "max_steps"]
    if capped:
        counts = [sum(row["algorithm"] == algorithm for row in capped) for algorithm in ALGORITHMS]
        horizon = max(int(row["steps"]) for row in capped)
        count_labels = " · ".join(f"{LABELS[algorithm]} {count}/{len(trained) * len(heldout)}"
                                  for algorithm, count in zip(ALGORITHMS, counts, strict=True))
        fig.text(.105, .041, f"Reached the {horizon:,}-step episode limit  ·  {count_labels}",
                 fontsize=9.2, color=MUTED)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def _trace_arrays(replay):
    traces = {item["algorithm"]: item for item in replay["trajectories"]}
    arrays = {}
    for algorithm in ALGORITHMS:
        record = traces[algorithm]
        frames = sorted(record["frames"], key=lambda frame: frame["step"])
        if not frames:
            raise ValueError(f"No representative trajectory for {algorithm}")
        arrays[algorithm] = (
            np.asarray([frame["step"] for frame in frames], dtype=int),
            np.asarray([frame["y"] for frame in frames], dtype=float),
            np.asarray([frame.get("gap_top") for frame in frames], dtype=float),
            np.asarray([frame.get("gap_bottom") for frame in frames], dtype=float),
            np.asarray([frame["score"] for frame in frames], dtype=int),
            record,
        )
    return arrays


def _movie_axes(axis, xmax, ymin, ymax, down):
    axis.set_facecolor(MOVIE_PANEL)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MOVIE_GRID)
    axis.tick_params(colors=MOVIE_MUTED, length=0, labelsize=10, pad=7)
    axis.grid(axis="y", color=MOVIE_GRID, linewidth=.55)
    axis.set_axisbelow(True)
    axis.set(xlim=(0, xmax), ylim=(ymax, ymin) if down else (ymin, ymax))
    axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(5))


def save_replay(replay, output):
    traces = _trace_arrays(replay)
    last_step = max(max(arrays[0]) for arrays in traces.values())
    xmax = min(last_step, REPLAY_PREVIEW_STEPS)
    if xmax < 1:
        raise ValueError("Representative trajectories must cover more than one environment step")
    y = np.concatenate([series[data[0] <= xmax] for data in traces.values() for series in data[1:4]])
    y = y[np.isfinite(y)]
    if not y.size:
        raise ValueError("Representative trajectories are missing position observations")
    ymin, ymax = y.min(), y.max()
    arena_height = replay.get("height")
    if isinstance(arena_height, (int, float)) and np.isfinite(arena_height) and arena_height > 0:
        ymin, ymax = min(ymin, 0), max(ymax, arena_height)
    margin = max((ymax - ymin) * .065, .08)
    ymin, ymax = ymin - margin, ymax + margin
    down = replay.get("y_increases_down", True)
    y_units = replay.get("position_unit", "environment units")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), dpi=96, facecolor=MOVIE_BG,
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.088, right=.972, top=.715, bottom=.222, wspace=.085)
    fig.text(.088, .923, "Matched held-out trajectories", fontsize=21, weight="bold", color=MOVIE_INK)
    preview = f" · First {xmax} steps shown" if last_step > xmax else ""
    fig.text(.088, .865, f"Training seed {replay['train_seed']}  ·  Held-out seed {replay['eval_seed']}"
                        f"  ·  Final policies{preview}",
             fontsize=11, color=MOVIE_MUTED)
    fig.text(.50, .123, "Elapsed environment steps", fontsize=10.5, color=MOVIE_MUTED, ha="center")
    motion = "Downward-positive position" if down else "Upward-positive position"
    note = "Final scores cover the full episode." if preview else "Traces stop at the recorded end."
    fig.text(.088, .060, f"Shading marks the observed gap.  ·  {motion}.  ·  {note}",
             fontsize=9.5, color=MOVIE_MUTED)
    axes[0].set_ylabel(f"Vertical position ({y_units})", color=MOVIE_MUTED, labelpad=11)
    drawables = {}
    for axis, algorithm in zip(axes, ALGORITHMS, strict=True):
        steps, vertical, upper, lower, scores, record = traces[algorithm]
        _movie_axes(axis, xmax, ymin, ymax, down)
        accent = MOVIE_COLORS[algorithm]
        axis.set_title(LABELS[algorithm], color=accent, loc="left", fontsize=14,
                       fontweight="bold", pad=12)
        active = (steps <= xmax) & np.isfinite(upper) & np.isfinite(lower)
        if active.any():
            axis.fill_between(steps, upper, lower, where=active, step="post",
                              color=accent, alpha=.15, linewidth=0)
        (line,) = axis.plot([], [], color=accent, linestyle=STYLES[algorithm], linewidth=2.1)
        (point,) = axis.plot([], [], linestyle="none", marker=MARKERS[algorithm],
                             markeredgewidth=1.1, markersize=7, color=accent,
                             markeredgecolor=MOVIE_INK, clip_on=False)
        cursor = axis.axvline(0, color=MOVIE_MUTED, linewidth=.7, alpha=.65)
        status = axis.text(1, 1.032, "", transform=axis.transAxes, ha="right", va="bottom",
                           color=MOVIE_INK, fontsize=9.5, fontweight="semibold")
        drawables[algorithm] = (line, point, cursor, status)

    images = []
    for moment in np.linspace(0, xmax, 74):
        for algorithm, (line, point, cursor, status) in drawables.items():
            steps, vertical, _upper, _lower, scores, record = traces[algorithm]
            cursor.set_xdata([moment, moment])
            end = np.searchsorted(steps, moment, side="right")
            line.set_data(steps[:end], vertical[:end])
            point.set_data(steps[end - 1:end], vertical[end - 1:end])
            if end == len(steps) or moment == xmax:
                cap = " (cap)" if record.get("cutoff") == "max_steps" else ""
                status.set_text(f"Final score {record['score']} · {record['steps']:,} steps{cap}")
            elif end:
                status.set_text(f"Step {steps[end - 1]} · Score {scores[end - 1]}")
            else:
                status.set_text("")
        fig.canvas.draw()
        frame_width, frame_height = fig.canvas.get_width_height()
        images.append(Image.frombuffer("RGBA", (frame_width, frame_height), fig.canvas.buffer_rgba(),
                                       "raw", "RGBA", 0, 1).convert("RGB"))
    plt.close(fig)

    palette_sample = Image.new("RGB", (frame_width, frame_height * 3))
    for row, index in enumerate((0, len(images) // 2, len(images) - 1)):
        palette_sample.paste(images[index], (0, row * frame_height))
    palette = palette_sample.quantize(colors=144, method=Image.Quantize.MEDIANCUT)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    delays = [90] * len(frames)
    delays[0] += 500
    delays[-1] += 1300
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=delays, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "visualizations")
    parser.add_argument("--window", type=int, default=50, help="Trailing training-episode averaging window")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be at least one")

    training = read_csv(args.results_dir / "training.csv")
    evaluation = read_csv(args.results_dir / "evaluation.csv")
    replay = json.loads((args.results_dir / "trajectories.json").read_text(encoding="utf-8"))
    if replay.get("schema_version") != 1:
        parser.error("unsupported trajectory schema version")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_training(training, args.window, args.output_dir / "benchmark-training.png")
    save_heldout(evaluation, args.output_dir / "benchmark-heldout.png")
    save_replay(replay, args.output_dir / "benchmark-replay.gif")
    print(f"Rendered benchmark-training.png, benchmark-heldout.png and benchmark-replay.gif to {args.output_dir}")


if __name__ == "__main__":
    main()
