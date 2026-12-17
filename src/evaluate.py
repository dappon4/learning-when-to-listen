"""Metrics and figures for a frozen set of classifiers and stopping rules."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import REPRESENTATIVE_COST
from src.baselines import baseline_stops, oracle_stops
from src.classifier import load_split
from src.qlearning import load_policy, q_values, rollout
from src.stopping import observations, outcomes

BASELINES = ("fixed", "threshold", "stability")
LEARNED = ("myopic", "confidence_q", "temporal_q")
METHODS = (*BASELINES, *LEARNED, "oracle")
NAMES = {
    "fixed": "Fixed duration", "threshold": "Confidence threshold",
    "stability": "Stability heuristic", "myopic": "Myopic learned",
    "confidence_q": "Confidence-only Q", "temporal_q": "Temporal Q",
    "oracle": "Oracle (privileged)",
}
COLORS = dict(zip(METHODS, plt.get_cmap("tab10").colors, strict=False))
METRICS = ("accuracy", "balanced_accuracy", "mean_latency_s", "p95_latency_s", "mean_return")
COMPARISON = ("threshold", "confidence_q", "temporal_q")
CLASSIFIER_FIGURE = "classifier_accuracy_vs_time.png"


def score(data, stops, cost):
    predicted, latency, rewards = outcomes(data, stops, cost)
    labels = data["labels"]
    n_classes = data["probabilities"].shape[-1]
    support = np.bincount(labels, minlength=n_classes)
    correct = predicted == labels
    recall = np.divide(
        np.bincount(labels, weights=correct, minlength=n_classes), support,
        out=np.full(n_classes, np.nan), where=support > 0,
    )
    per_class_latency = np.divide(
        np.bincount(labels, weights=latency, minlength=n_classes), support,
        out=np.full(n_classes, np.nan), where=support > 0,
    )
    metrics = {
        "accuracy": correct.mean(), "balanced_accuracy": np.nanmean(recall),
        "mean_latency_s": latency.mean(dtype=np.float64),
        "p95_latency_s": np.quantile(latency, 0.95),
        "mean_return": rewards.mean(dtype=np.float64), "n_clips": len(labels),
    }
    return metrics, recall, per_class_latency, support, predicted, latency, rewards


def classifier_curve(data):
    return pd.DataFrame([
        {"time_s": time, **score(data, np.full(len(data["labels"]), step), 0)[0]}
        for step, time in enumerate(data["times"])
    ])


def save_figure(fig, output, filename, smoke):
    if smoke:
        fig.suptitle("Synthetic smoke test")
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / filename, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_classifier(output, validation, smoke, test=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    splits = [("Validation", validation)]
    if test is not None:
        splits.append(("Test", test))
    for (name, curve), color in zip(splits, ("#277da1", "#d55e00")):
        ax.plot(curve.time_s, curve.accuracy, "o-", color=color, label=f"{name} accuracy")
        ax.plot(curve.time_s, curve.balanced_accuracy, "s--", color=color,
                label=f"{name} balanced accuracy")
    ax.set(xlabel="Observed audio (s)", ylabel="Accuracy", ylim=(0, 1))
    ax.legend()
    filename = CLASSIFIER_FIGURE if test is not None else "classifier_validation_vs_time.png"
    save_figure(fig, output, filename, smoke)


def check_classifier(output, validation, classifier_labels, smoke):
    curve = classifier_curve(validation)
    plot_classifier(output, curve, smoke)
    majority = np.bincount(classifier_labels).argmax()
    baseline = (validation["labels"] == majority).mean()
    best = curve.accuracy.max()
    balanced = curve.balanced_accuracy.max()
    print(f"Best validation top-1 accuracy {best:.1%}, balanced accuracy {balanced:.1%}. "
          f"Training-majority baseline {baseline:.1%}.", flush=True)
    if best < baseline + .02 or balanced < 1 / validation["probabilities"].shape[-1] + .02:
        raise ValueError("Validation classifier did not clear the majority and balanced "
                         "baselines by two percentage points. See the classifier curve.")
    return curve


def plot_tradeoff(output, aggregate, fixed, smoke):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(fixed.mean_latency_s, fixed.accuracy, color=COLORS["fixed"],
               marker="x", label="All fixed durations")
    for method in METHODS[1:-1]:
        points = aggregate[aggregate.method == method]
        faces = "none" if method == "stability" else COLORS[method]
        size = 65 if method == "stability" else 35
        ax.scatter(points.mean_latency_s, points.accuracy, facecolors=faces,
                   edgecolors=COLORS[method], label=NAMES[method], s=size, alpha=.8)
    ax.set(xlabel="Mean observed audio (s)", ylabel="Test accuracy")
    ax.legend()
    save_figure(fig, output, "accuracy_latency.png", smoke)


def plot_returns(output, aggregate, smoke):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in METHODS:
        points = aggregate[aggregate.method == method].sort_values("cost")
        linestyle = "--" if method in {"oracle", "stability"} else "-"
        face = "none" if method == "stability" else COLORS[method]
        ax.errorbar(points.cost, points.mean_return, yerr=points.mean_return_sd.fillna(0),
                    label=NAMES[method], color=COLORS[method], marker="o",
                    markerfacecolor=face, linestyle=linestyle, capsize=2)
    ax.set(xlabel="Observation cost per second", ylabel="Mean test episodic return")
    ax.legend(ncols=2)
    save_figure(fig, output, "return_vs_cost.png", smoke)


def plot_histogram(output, histogram, smoke):
    fig, ax = plt.subplots(figsize=(8, 4))
    current = histogram[np.isclose(histogram.cost, REPRESENTATIVE_COST)]
    offsets = (-.055, 0, .055)
    for method, offset in zip(COMPARISON, offsets, strict=True):
        points = current[current.method == method].groupby("time_s").fraction.mean()
        ax.bar(points.index + offset, points, width=.05, color=COLORS[method], label=NAMES[method])
    ax.set(xlabel="Observed audio (s)", ylabel="Fraction of test clips",
           title=f"Stopping times at cost {REPRESENTATIVE_COST:g}",
           xticks=sorted(current.time_s.unique()))
    ax.legend()
    save_figure(fig, output, "stopping_histogram.png", smoke)


def plot_per_class(output, per_class, classes, smoke):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
    current = per_class[np.isclose(per_class.cost, REPRESENTATIVE_COST)]
    x = np.arange(len(classes))
    for method, offset in zip(COMPARISON, (-.25, 0, .25), strict=True):
        points = current[current.method == method].groupby("class_id").mean(numeric_only=True)
        for ax, column in zip(axes, ("mean_latency_s", "recall"), strict=True):
            ax.bar(x + offset, points[column].reindex(x), width=.24, color=COLORS[method],
                   label=NAMES[method])
    axes[0].set(ylabel="Mean observed audio (s)", title=f"Per-class test results at cost {REPRESENTATIVE_COST:g}")
    axes[1].set(ylabel="Recall", ylim=(0, 1), xticks=x, xticklabels=classes)
    axes[1].tick_params(axis="x", labelrotation=23)
    axes[0].legend(ncols=3)
    save_figure(fig, output, "per_class_latency.png", smoke)


def plot_examples(output, data, model, base, classes, device, seed, smoke):
    labels = data["labels"]
    examples = []
    for class_id in (0, 3, 7):
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates):
            examples.append(min(candidates, key=lambda i: data["uuids"][i]))
    obs = base[examples]
    cost = REPRESENTATIVE_COST
    stops = rollout(model, obs, cost, device)
    values = q_values(model, obs, cost, device).copy()
    values[:, -1, 0] = np.nan
    times = data["times"]
    fig, axes = plt.subplots(2, len(examples), sharex=True, figsize=(12, 6),
                             squeeze=False, layout="constrained")
    for j, (i, stop) in enumerate(zip(examples, stops, strict=True)):
        prob_ax, value_ax = axes[:, j]
        for class_id, name in enumerate(classes):
            prob_ax.plot(times, data["probabilities"][i, :, class_id], label=name)
        prob_ax.set(title=f"{classes[labels[i]]} · {data['uuids'][i][:8]}", ylim=(0, 1))
        value_ax.plot(times, values[j, :, 0], label="CONTINUE")
        value_ax.plot(times, values[j, :, 1], label="STOP")
        value_ax.set(xlabel="Observed audio (s)")
        for ax in (prob_ax, value_ax):
            ax.axvline(times[stop], color="black", linestyle=":", label="Actual stop")
            ax.axvspan(times[stop], times[-1], color="black", alpha=.05)
    axes[0, 0].set_ylabel("Class probability")
    axes[1, 0].set_ylabel("Estimated Q")
    axes[0, -1].legend(fontsize="xx-small", loc="upper right")
    axes[1, -1].legend(title=f"Seed {seed}, cost {cost:g}", fontsize="small")
    save_figure(fig, output, "example_trajectories.png", smoke)


def write_summary(output, aggregate, validation_curve, test_curve, smoke):
    cost = REPRESENTATIVE_COST
    current = aggregate[np.isclose(aggregate.cost, cost)].set_index("method")
    returns = aggregate.pivot(index="cost", columns="method", values="mean_return")
    temporal = current.loc["temporal_q"]
    state_difference = returns.temporal_q - returns.confidence_q
    myopic_difference = returns.temporal_q - returns.myopic
    threshold_difference = returns.temporal_q - returns.threshold
    state_rows = "\n".join(
        f"| {c:g} | {state_difference.loc[c]:+.3f} | "
        f"{myopic_difference.loc[c]:+.3f} | {threshold_difference.loc[c]:+.3f} |"
        for c in returns.index
    )
    mean_difference = state_difference.mean()
    direction = "higher" if mean_difference >= 0 else "lower"
    report_rows = "\n".join(
        f"| {NAMES[method]} | {row.accuracy:.1%} | {row.balanced_accuracy:.1%} | "
        f"{row.mean_latency_s:.3f} | {row.mean_return:.3f} |"
        for method, row in current.iterrows()
    )
    temporal_points = aggregate[aggregate.method == "temporal_q"].sort_values("cost")
    earliest, latest = temporal_points.iloc[0], temporal_points.iloc[-1]
    per_class = pd.read_csv(output / "per_class_metrics.csv")
    class_time = per_class[(per_class.method == "temporal_q") & np.isclose(per_class.cost, cost)]
    class_time = class_time.groupby("instrument").mean(numeric_only=True).sort_values("mean_latency_s")
    fastest, slowest = class_time.iloc[0], class_time.iloc[-1]
    difficulty = per_class[(per_class.method == "fixed") & np.isclose(per_class.cost, cost)]
    difficulty = difficulty.set_index("instrument").recall.reindex(class_time.index)
    ranked_time, ranked_recall = class_time.mean_latency_s.rank(), difficulty.rank()
    correlation = (ranked_time.corr(ranked_recall)
                   if min(ranked_time.nunique(), ranked_recall.nunique()) > 1 else np.nan)
    correlation_text = f"{correlation:+.2f}" if np.isfinite(correlation) else "undefined (constant ranks)"
    mode = ("Synthetic smoke results. The inputs and metrics are unsuitable for drawing dataset conclusions."
            if smoke else "Official Medley-solos-DB test results. Fixed durations and threshold parameters "
            "were tuned on validation. Learned entries report means across seeds.")
    (output / "summary.md").write_text(f"""# Learning When to Listen

{mode}

The best fixed-prefix top-1 accuracy was {validation_curve.accuracy.max():.1%} on validation
and {test_curve.accuracy.max():.1%} on test. At the full 2.75 s horizon it was
{test_curve.accuracy.iloc[-1]:.1%} on test.

## Test operating point at cost {cost:g} per second

| Method | Accuracy | Balanced accuracy | Mean observed audio (s) | Mean return |
|---|---:|---:|---:|---:|
{report_rows}

## Temporal Q mean return differences

| Cost | vs. confidence-only Q | vs. myopic | vs. confidence threshold |
|---:|---:|---:|---:|
{state_rows}

Across the eight costs, temporal Q mean return was {abs(mean_difference):.3f} {direction}
than confidence-only Q. Temporal Q averaged {temporal.accuracy:.1%} accuracy at
{temporal.mean_latency_s:.3f} s at cost {cost:g}. Its mean latency was
{earliest.mean_latency_s:.3f} s at cost {earliest.cost:g} and {latest.mean_latency_s:.3f} s
at cost {latest.cost:g}. Intermediate operating points appear in the metrics and figures.

At cost {cost:g}, temporal Q listened for {fastest.mean_latency_s:.3f} s on average
for {class_time.index[0]} (recall {fastest.recall:.1%}) and {slowest.mean_latency_s:.3f} s
for {class_time.index[-1]} (recall {slowest.recall:.1%}). The Spearman correlation
across the eight classes between mean temporal-Q latency and recall at the
validation-selected fixed duration was {correlation_text}. This descriptive comparison
uses class averages.

The experiment uses prerecorded clips, a shared frozen classifier, and an approximate
state built from available prefixes. The change of source collection on the official
test split can affect generalization. Latency is observed audio duration. Seed
standard deviations describe training variability. The privileged oracle gives an
upper bound on return for this classifier and horizon.
""", encoding="utf-8")


def evaluate(output: Path, training, config, device):
    test = load_split(output, "test")
    validation = load_split(output, "validation")
    classes = config["classes"]
    smoke = config["smoke"]
    seeds = training["seeds"]
    costs = training["costs"]
    selected = json.loads((output / "selected_baselines.json").read_text(encoding="utf-8"))
    bases = {temporal: observations(test, temporal) for temporal in (False, True)}
    models = {
        (method, seed): load_policy(output / "models" / f"{method}_seed{seed}.pt", device)
        for method in LEARNED for seed in seeds
    }
    metrics, per_class, histogram = [], [], []
    clip_path = output / "clip_results.csv"
    temporary_clips = clip_path.with_suffix(".csv.tmp")
    with temporary_clips.open("w", encoding="utf-8", newline="") as stream:
        for cost in costs:
            print(f"Evaluating test policies at cost {cost:g}", flush=True)
            for method in METHODS:
                for seed in seeds if method in LEARNED else [None]:
                    if method == "oracle":
                        stops = oracle_stops(test, cost)
                    elif method in LEARNED:
                        stops = rollout(models[method, seed], bases[method != "confidence_q"],
                                        cost, device)
                    else:
                        stops = baseline_stops(method, test, selected[str(cost)][method])
                    result, recall, class_time, support, pred, latency, rewards = score(test, stops, cost)
                    key = {"method": method, "seed": "" if seed is None else seed,
                           "split": "test", "cost": cost}
                    pd.DataFrame({
                        **key, "uuid": test["uuids"], "true_label": test["labels"],
                        "predicted_label": pred, "stop_step": stops + 1, "latency_s": latency,
                        "return": rewards,
                    }).to_csv(stream, header=not metrics, index=False, float_format="%.9g")
                    metrics.append({**key, **result})
                    per_class.extend(
                        {**key, "class_id": i, "instrument": name, "recall": recall[i],
                         "mean_latency_s": class_time[i], "n_clips": support[i]}
                        for i, name in enumerate(classes)
                    )
                    counts = np.bincount(stops, minlength=len(test["times"]))
                    histogram.extend(
                        {**key, "stop_step": i + 1, "time_s": time, "count": counts[i],
                         "fraction": counts[i] / len(stops)} for i, time in enumerate(test["times"])
                    )
    temporary_clips.replace(clip_path)
    metrics, per_class, histogram = map(pd.DataFrame, (metrics, per_class, histogram))
    group = metrics.groupby(["method", "split", "cost"], sort=False)
    aggregate = group[list(METRICS)].mean().join(
        group[list(METRICS)].std().add_suffix("_sd")
    ).join(group.size().rename("n_runs")).join(group.n_clips.first()).reset_index()

    validation_curve, fixed = classifier_curve(validation), classifier_curve(test)
    for name, frame in {
        "metrics": metrics, "aggregate_metrics": aggregate, "per_class_metrics": per_class,
        "stopping_histogram": histogram, "fixed_duration": fixed,
        "classifier_curve": pd.concat([validation_curve.assign(split="validation"),
                                       fixed.assign(split="test")], ignore_index=True),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    plot_classifier(output, validation_curve, smoke, fixed)
    plot_tradeoff(output, aggregate, fixed, smoke)
    plot_returns(output, aggregate, smoke)
    plot_histogram(output, histogram, smoke)
    plot_per_class(output, per_class, classes, smoke)
    plot_examples(output, test, models["temporal_q", seeds[0]], bases[True], classes,
                  device, seeds[0], smoke)
    write_summary(output, aggregate, validation_curve, fixed, smoke)
