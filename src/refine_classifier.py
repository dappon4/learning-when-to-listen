"""Select a frozen classifier on validation and prepare caches for policy training."""

import argparse
import fcntl
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from config import SPLITS
from .classifier import checksum, load_split


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def score(probabilities, labels):
    predictions = probabilities.argmax(axis=-1)
    top1 = (predictions == labels[:, None]).mean(axis=0)
    balanced = [balanced_accuracy_score(labels, step) for step in predictions.T]
    return {"mean_accuracy": float(top1.mean()), "mean_balanced_accuracy": float(np.mean(balanced)),
            "final_accuracy": float(top1[-1]), "final_balanced_accuracy": float(balanced[-1])}


def model_inputs(data):
    features = data["features"]
    return features.reshape(-1, features.shape[-1])


def predict(model, data):
    return model.predict_proba(model_inputs(data)).reshape(data["probabilities"].shape).astype(np.float32)


def centering_transform(feature_dim):
    matrix = np.eye(feature_dim, dtype=np.float32)
    matrix[:40, :40] -= np.float32(1 / 40)
    return FunctionTransformer(np.dot, kw_args={"b": matrix})


def assert_separate(source, output):
    if (output == source or output in source.parents or output.is_relative_to(source / "cache")
            or output.is_relative_to(source / "models")):
        raise ValueError("Choose a dedicated refinement directory outside the baseline cache and models.")


def select(source, output, epochs=25, seed=42):
    source, output = Path(source).resolve(), Path(output).resolve()
    assert_separate(source, output)
    if epochs < 1:
        raise ValueError("Train for at least one epoch.")
    source_config = read_json(source / "config.json")
    train, validation = (load_split(source, split) for split in ("classifier_train", "validation"))
    if source_config["extractor"]["name"] != "log-mel" or train["features"].shape[-1] != 80:
        raise ValueError("These classifier trials use the built-in 80-dimensional log-mel cache.")
    output.mkdir(parents=True, exist_ok=True)

    x, x_val = model_inputs(train), model_inputs(validation)
    y = np.repeat(train["labels"], train["features"].shape[1])
    classes = np.arange(train["probabilities"].shape[-1])
    baseline = {"model": "logistic_baseline", "epoch": 0, **score(validation["probabilities"], validation["labels"])}
    rows = [baseline]
    artifact = output / "mlp_best.joblib"

    def key(row):
        return row["mean_accuracy"], row["mean_balanced_accuracy"], -row["epoch"]

    best_mlp = None
    for centered in (False, True):
        name = "mlp_centered_64_alpha_1e-3" if centered else "mlp_64_alpha_1e-3"
        transform = centering_transform(x.shape[1]) if centered else FunctionTransformer()
        x_fit, x_check = transform.transform(x), transform.transform(x_val)
        model = MLPClassifier(hidden_layer_sizes=(64,), alpha=.001, batch_size=min(512, len(y)),
                              learning_rate_init=.001, max_iter=1, random_state=seed)
        for epoch in range(1, epochs + 1):
            model.partial_fit(x_fit, y, classes=classes)
            probabilities = model.predict_proba(x_check).reshape(validation["probabilities"].shape)
            row = {"model": name, "epoch": epoch, **score(probabilities, validation["labels"])}
            rows.append(row)
            if best_mlp is None or key(row) > key(best_mlp):
                best_mlp = row
                joblib.dump(make_pipeline(transform, model), artifact)

    pd.DataFrame(rows).to_csv(output / "trials.csv", index=False)
    result = {"source_cache_id": source_config["cache_id"], "seed": seed, "epochs": epochs,
              "baseline": baseline, "selected": max(rows, key=key), "mlp_best": best_mlp,
              "mlp_sha256": checksum(artifact), "test_used": False}
    write_json(output / "selection.json", result)
    return result


def materialize(source, refinement_dir, output, include_test=False):
    source, refinement_dir, output = (Path(path).resolve() for path in (source, refinement_dir, output))
    assert_separate(source, output)
    selection = read_json(refinement_dir / "selection.json")
    config = read_json(source / "config.json")
    selected = selection["selected"]
    if not selected["model"].startswith("mlp_"):
        raise ValueError("Validation selected the existing logistic classifier.")
    if selection["source_cache_id"] != config["cache_id"]:
        raise ValueError("The selection belongs to a different source cache.")
    artifact = refinement_dir / "mlp_best.joblib"
    fingerprint = checksum(artifact)
    if fingerprint != selection["mlp_sha256"]:
        raise ValueError("Selected classifier weights differ from the validation artifact.")
    config["source_cache_id"] = config["cache_id"]
    config["classifier"] = {"name": selected["model"], "epoch": selected["epoch"],
                            "seed": selection["seed"], "selected_mlp_sha256": fingerprint}
    config["cache_id"] = hashlib.sha256(json.dumps(config["classifier"], sort_keys=True).encode()
                                         + config["source_cache_id"].encode()).hexdigest()
    config["recipe_id"] = config["cache_id"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output / "config.json"
        prior = read_json(config_path) if config_path.exists() else None
        if prior is not None and prior["cache_id"] != config["cache_id"]:
            raise ValueError("The output directory already contains another prepared experiment.")
        (output / "cache").mkdir(exist_ok=True)
        (output / "models").mkdir(exist_ok=True)
        model = joblib.load(artifact)
        model_path = output / "models" / "classifier.joblib"
        if prior is None:
            for name in ("manifest.csv", "exclusions.csv"):
                shutil.copy2(source / name, output / name)
            bundle = joblib.load(source / "models" / "classifier.joblib")
            bundle["classifier"] = model
            joblib.dump(bundle, model_path)
        for split in SPLITS if include_test else SPLITS[:-1]:
            path = output / "cache" / f"{split}.npz"
            if prior is not None and path.exists():
                continue
            data = load_split(source, split)
            data["probabilities"] = predict(model, data)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **data)
            temporary.replace(path)
        config["classifier_sha256"] = checksum(model_path)
        config["refinement_test_included"] = (output / "cache" / "test.npz").exists()
        write_json(config_path, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    selector = sub.add_parser("select")
    selector.add_argument("--source", type=Path, default=Path("outputs"))
    selector.add_argument("--output-dir", type=Path, default=Path("outputs/refinement/classifier"))
    selector.add_argument("--epochs", type=int, default=25)
    selector.add_argument("--seed", type=int, default=42)
    cache = sub.add_parser("materialize")
    cache.add_argument("--source", type=Path, default=Path("outputs"))
    cache.add_argument("--refinement-dir", type=Path, default=Path("outputs/refinement/classifier"))
    cache.add_argument("--output-dir", type=Path, required=True)
    cache.add_argument("--include-test", action="store_true", help="Prepare test after choosing the policy")
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.command == "select":
                result = select(args.source, args.output_dir, args.epochs, args.seed)
            else:
                result = materialize(args.source, args.refinement_dir, args.output_dir, args.include_test)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
