"""Run the matched STOP-head ablation using the frozen logistic prefix cache."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from config import COSTS, SEEDS, UPDATES
from run import read_json
from src.classifier import load_split
from src.evaluate import score
from src.qlearning import learn, load_policy, network_for, rollout
from src.stopping import observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original experiment output directory")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    config = read_json(args.source / "config.json")
    if config["smoke"] or config["extractor"]["name"] != "log-mel" or "source_cache_id" in config:
        parser.error("Use the original real-data log-mel and logistic cache.")

    train = load_split(args.source, "policy_train")
    validation = load_split(args.source, "validation")
    args.output.mkdir(parents=True, exist_ok=False)
    architectures = ("mlp", "cost_independent_stop")
    dims = observations(train, temporal=True).shape[-1] + 1
    counts = [sum(p.numel() for p in network_for(arch, dims).parameters()) for arch in architectures]
    if counts != [5698, 5698]:
        raise ValueError(f"Expected two 5,698-parameter networks, got {counts}")

    torch.set_num_threads(1)
    history, metrics = [], []
    with threadpool_limits(limits=1):
        for architecture in architectures:
            for seed in SEEDS:
                print(f"Training {architecture}, seed {seed}", flush=True)
                rows = learn("temporal_q", seed, train, validation, COSTS, "cpu", UPDATES,
                             args.output / architecture, backup="double", architecture=architecture)
                history.extend({"architecture": architecture, "seed": seed, **row} for row in rows)
        pd.DataFrame(history).to_csv(args.output / "training_history.csv", index=False)

        # Open the test cache only once all validation checkpoint selections are fixed.
        for split, data in (("validation", validation), ("test", load_split(args.source, "test"))):
            state = observations(data, temporal=True)
            for architecture in architectures:
                for seed in SEEDS:
                    model = load_policy(args.output / architecture / f"temporal_q_seed{seed}.pt", "cpu")
                    for cost in COSTS:
                        stops = rollout(model, state, cost, "cpu")
                        result = score(data, stops, cost)[0]
                        metrics.append({"split": split, "architecture": architecture, "seed": seed,
                                        "cost": cost, **result})

    frame = pd.DataFrame(metrics)
    pd.testing.assert_series_equal(
        frame.query("split == 'validation'").groupby(["architecture", "seed"]).mean_return.mean(),
        pd.DataFrame(history).groupby(["architecture", "seed"]).validation_return.max(),
        check_names=False, atol=1e-12, rtol=0,
    )
    frame.to_csv(args.output / "metrics.csv", index=False)
    print(frame.groupby(["split", "architecture"])[["mean_return", "accuracy", "mean_latency_s"]].mean())


if __name__ == "__main__":
    main()
