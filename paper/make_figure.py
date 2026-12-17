"""Plot the logistic test trade-off from the saved per-cost results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    plt.rcParams["pdf.fonttype"] = 42
    results = pd.read_csv("outputs/refinement/logistic-double/aggregate_metrics.csv")
    ablation = pd.read_csv("outputs/paper-stop-head/metrics.csv")
    methods = (
        ("threshold", "Threshold", "#555555", "o", ":"),
        ("myopic", "Myopic", "#0072B2", "s", "-"),
        ("confidence_q", "Confidence Q", "#009E73", "D", "--"),
        ("temporal_q", "Temporal Q", "#D55E00", "^", "-."),
        ("cost_independent_stop", "Cost-independent STOP", "#8A4287", "v", "-"),
    )
    constrained = ablation.query("split == 'test' and architecture == 'cost_independent_stop'")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.4), layout="constrained", sharex=True)
    for ax, metric, ylabel in zip(axes, ("mean_return", "mean_latency_s"),
                                  ("Mean test return", "Mean observed audio (s)"), strict=True):
        for method, label, color, marker, line in methods:
            data = constrained if method == "cost_independent_stop" else results[results.method == method]
            points = data.groupby("cost")[metric].mean()
            ax.plot(points.index, points, label=label, color=color, marker=marker,
                    linestyle=line, linewidth=1.15, markersize=3.4)
        ax.set(xlabel="Listening cost per second", ylabel=ylabel,
               xticks=[0, .2, .35, .5, .75, 1], xticklabels=["0", ".20", ".35", ".50", ".75", "1"])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.88", linewidth=.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False,
               fontsize=8, columnspacing=1.15, handletextpad=.45)
    fig.savefig(Path(__file__).with_name("stopping_tradeoff.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
