"""Run the Medley-solos-DB early instrument classification experiment."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from config import CLASSES, COSTS, DEFAULT_DATA_ROOT, SEEDS, SMOKE_UPDATES, SPLITS, TIMES, UPDATES
from src.baselines import select_baselines
from src.classifier import load_split, prepare_real
from src.evaluate import LEARNED, check_classifier, evaluate
from src.qlearning import learn


def write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_smoke(output, seed):
    config = {"classes": list(CLASSES), "times": TIMES.tolist(), "seed": seed, "smoke": True,
              "cache_id": f"synthetic-v1-seed-{seed}"}
    cache = output / "cache"
    path = output / "config.json"
    if path.is_file() and read_json(path) == config and all(
        (cache / f"{split}.npz").is_file() for split in SPLITS
    ):
        return config
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n, k, t = 96, len(CLASSES), len(TIMES)
    for split in SPLITS:
        labels = rng.permutation(np.arange(n) % k)
        logits = rng.normal(size=(n, 1, k)) + rng.normal(0, .35, size=(n, t, k))
        onset = rng.integers(1, 8, size=n)
        evidence = np.linspace(.3, 1.4, t) + 2.5 * (np.arange(t) >= onset[:, None])
        logits[np.arange(n)[:, None], np.arange(t), labels[:, None]] += evidence
        exponentiated = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities = exponentiated / exponentiated.sum(axis=-1, keepdims=True)
        np.savez_compressed(cache / f"{split}.npz",
                            features=logits.astype(np.float32), probabilities=probabilities.astype(np.float32),
                            labels=labels.astype(np.int64), uuids=[f"synthetic-{split}-{i:03d}" for i in range(n)],
                            times=TIMES)
    write_json(path, config)
    return config


def validate_classifier(output, config, validation):
    return check_classifier(output, validation, load_split(output, "classifier_train")["labels"], config["smoke"])


def train(output, config, seeds, device, q_backup="max"):
    validation = load_split(output, "validation")
    validate_classifier(output, config, validation)
    policy_train = load_split(output, "policy_train")
    updates = SMOKE_UPDATES if config["smoke"] else UPDATES
    receipt = output / "training.json"
    write_json(receipt, {"status": "incomplete", "cache_id": config["cache_id"]})
    selected = select_baselines(validation, COSTS)
    write_json(output / "selected_baselines.json", selected)
    history = []
    for method in LEARNED:
        for seed in seeds:
            print(f"Training {method}, seed {seed}, {updates:,} updates on {device}", flush=True)
            history.extend(
                {"method": method, "seed": seed, **row}
                for row in learn(method, seed, policy_train, validation, COSTS,
                                 device, updates, output / "models", backup=q_backup)
            )
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    write_json(receipt, {"status": "complete", "cache_id": config["cache_id"], "seeds": seeds,
                         "costs": COSTS, "updates": updates, "device": device, "q_backup": q_backup})


def select_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    return requested


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "evaluate", "all"):
        command = commands.add_parser(stage)
        command.add_argument("--output-dir", type=Path, default=None)
        command.add_argument("--smoke", action="store_true", help="Use separate synthetic trajectories")
        if stage in {"prepare", "all"}:
            command.add_argument("--data-root", type=Path, default=None,
                                 help=f"Extracted release root (default {DEFAULT_DATA_ROOT})")
            command.add_argument("--metadata", type=Path, help="Override the metadata CSV discovery")
            command.add_argument("--timbre-checkpoint", type=Path, help="Use a local frozen timbre encoder")
        if stage in {"prepare", "train", "all"}:
            command.add_argument("--seed", type=int, default=None, help="Split seed or single training seed")
        if stage in {"train", "all"}:
            command.add_argument("--seeds", type=int, nargs="+", help="Learned-policy seed(s)")
            command.add_argument("--q-backup", choices=("max", "double"), default="max",
                                 help="Target for confidence-only and temporal fitted Q-learning")
        if stage in {"train", "evaluate", "all"}:
            command.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")

    args = parser.parse_args()
    if args.stage in {"prepare", "all"} and args.smoke and (
        args.data_root is not None or args.metadata is not None or args.timbre_checkpoint is not None
    ):
        parser.error("--smoke uses synthetic trajectories and takes no audio inputs")
    if args.stage in {"train", "all"}:
        if args.seeds is None:
            args.seeds = [args.seed] if args.seed is not None else list(SEEDS[:1] if args.smoke else SEEDS)
        if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
            parser.error("--seeds must be distinct integers in [0, 2^32)")
        if args.smoke and len(args.seeds) != 1:
            parser.error("--smoke requires one training seed")
    if args.stage in {"prepare", "train", "all"} and args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer in [0, 2^32)")
    return args


def run_stage(args, output, root):
    config_file = output / "config.json"
    prior = config_file if config_file.is_file() else output / "config.previous.json"
    if prior.is_file() and read_json(prior)["smoke"] != args.smoke:
        raise ValueError("Choose separate output directories for synthetic and real-data runs.")
    if args.stage in {"prepare", "all"}:
        seed = 42 if args.seed is None else args.seed
        if args.smoke:
            print("Synthetic smoke test", flush=True)
            config = prepare_smoke(output, seed)
        else:
            checkpoint = args.timbre_checkpoint
            if checkpoint is not None:
                checkpoint = checkpoint.resolve(strict=True)
            config = prepare_real(root, args.metadata, output, seed, checkpoint)
        if args.stage == "prepare":
            validate_classifier(output, config, load_split(output, "validation"))
    else:
        if not config_file.is_file():
            raise ValueError(f"No prepared cache at {output}. Run prepare first.")
        config = read_json(config_file)

    if args.stage != "prepare":
        device = select_device(args.device)
    if args.stage in {"train", "all"}:
        train(output, config, args.seeds, device, args.q_backup)
    if args.stage in {"evaluate", "all"}:
        receipt_path = output / "training.json"
        if not receipt_path.is_file():
            raise ValueError(f"No trained policies at {output}. Run train first.")
        receipt = read_json(receipt_path)
        if receipt["status"] != "complete" or receipt["cache_id"] != config["cache_id"]:
            raise ValueError("Training is incomplete or belongs to a different cache. Run train again.")
        evaluate(output, receipt, config, device)
    print(f"{args.stage.capitalize()} complete: {output}", flush=True)


def main():
    args = parse_args()
    torch.set_num_threads(1)
    output = (args.output_dir or Path("outputs-smoke" if args.smoke else "outputs")).resolve()
    try:
        root = None
        if args.stage in {"prepare", "all"} and not args.smoke:
            root = (args.data_root or DEFAULT_DATA_ROOT).resolve()
            if output.is_relative_to(root):
                raise ValueError("Put generated outputs outside the audio dataset.")
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock, threadpool_limits(limits=1):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another command is already using {output}") from error
            run_stage(args, output, root)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
