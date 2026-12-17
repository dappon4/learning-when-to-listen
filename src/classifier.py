"""Prepare causal feature caches and the frozen multinomial classifier."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import CLASSES, SPLITS, TIMES
from .data import grouped_split, read_metadata, wav_index
from .features import AudioExcluded, prefix_features, timbre_adapter


def load_split(output_dir, split):
    path = Path(output_dir) / "cache" / f"{split}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def fit_classifier(features, labels, seed):
    flattened = features.reshape(-1, features.shape[-1])
    scaler = StandardScaler().fit(flattened)
    classifier = LogisticRegression(max_iter=1000, C=1, random_state=seed).fit(
        scaler.transform(flattened), np.repeat(labels, features.shape[1]),
    )
    if not np.array_equal(classifier.classes_, np.arange(len(CLASSES))):
        raise ValueError(f"Unexpected classifier probability columns: {classifier.classes_}")
    return scaler, classifier


def classify(features, scaler, classifier):
    shape = features.shape
    standardized = scaler.transform(features.reshape(-1, shape[-1])).astype(np.float32)
    probabilities = classifier.predict_proba(standardized).astype(np.float32)
    return standardized.reshape(shape), probabilities.reshape(*shape[:2], len(CLASSES))


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_config(manifest, index, seed, checkpoint):
    dependencies = ("numpy", "pandas", "librosa", "scikit-learn", "soundfile")
    feature = {"name": "log-mel", "bands": 40, "fft_at_44100": 2048, "hop_at_44100": 512,
               "center": False, "power": 2, "fmin": 30, "fmax_limit": 11025, "power_floor": 1e-8}
    source_files = [Path(__file__), Path(__file__).with_name("features.py"), Path(__file__).with_name("data.py")]
    if checkpoint is not None:
        from timbre import encoder, export

        feature = {"name": "timbre", "checkpoint": str(checkpoint), "checkpoint_sha256": checksum(checkpoint),
                   "resampling": "per prefix"}
        dependencies += ("torch",)
        source_files.extend([Path(encoder.__file__), Path(export.__file__)])
    config = {"classes": list(CLASSES), "times": TIMES.tolist(), "sample_rate": "native",
              "extractor": feature, "classifier": {"C": 1, "max_iter": 1000, "seed": seed},
              "seed": seed, "smoke": False, "dependencies": {name: version(name) for name in dependencies}}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    fingerprint.update(manifest.to_csv(index=False).encode())
    for source in source_files:
        fingerprint.update(source.read_bytes())
    for uuid, (path, _, _) in sorted(index.items()):
        stat = path.stat()
        fingerprint.update(f"{uuid}\t{path}\t{stat.st_size}\t{stat.st_mtime_ns}\n".encode())
    config["recipe_id"] = fingerprint.hexdigest()
    return config


def print_exclusions(metadata, exclusions):
    by_class = metadata.groupby(["subset", "instrument_id"]).size().rename("metadata")
    counts = exclusions.groupby(["subset", "instrument_id", "reason"]).size().unstack()
    counts = counts.reindex(columns=["missing_wav", "unreadable", "too_short"])
    print(by_class.to_frame().join(counts).fillna(0).astype(int).to_string(), flush=True)


def prepare_real(data_root, metadata, output_dir, seed=42, checkpoint=None):
    root = Path(data_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Data root is not a directory: {root}")
    output = Path(output_dir)
    config_path = output / "config.json"
    metadata = read_metadata(root, metadata).sort_values("uuid4").reset_index(drop=True)
    index = wav_index(root)
    spurious = set(index) - set(metadata.uuid4)
    if spurious:
        print(f"{len(spurious)} release WAVs have no metadata row.", flush=True)

    config = cache_config(metadata, index, seed, checkpoint)
    manifest_file = output / "manifest.csv"
    model_file = output / "models" / "classifier.joblib"
    needed = [manifest_file, model_file, output / "exclusions.csv",
              *(output / "cache" / f"{split}.npz" for split in SPLITS)]
    if config_path.is_file() and all(path.is_file() for path in needed):
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if (old.get("recipe_id") == config["recipe_id"]
                and old.get("manifest_sha256") == checksum(manifest_file)
                and old.get("classifier_sha256") == checksum(model_file)):
            print("Reusing matching manifest, classifier and prefix caches.", flush=True)
            return old

    encoder = None if checkpoint is None else timbre_adapter(checkpoint)
    (output / "cache").mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    if config_path.is_file():
        config_path.replace(output / "config.previous.json")

    features, manifest_rows, exclusion_rows = [], [], []
    for row in metadata.itertuples(index=False):
        entry = index.get(row.uuid4)
        if entry is None:
            exclusion_rows.append((row.uuid4, row.subset, row.instrument_id, "missing_wav"))
            continue
        path, subset, label = entry
        if subset != row.subset or label != row.instrument_id:
            raise ValueError(f"Metadata and filename disagree for {row.uuid4}: {path.name}")
        try:
            feature, rate = prefix_features(path, encoder=encoder)
        except AudioExcluded as error:
            exclusion_rows.append((row.uuid4, row.subset, row.instrument_id, str(error)))
            continue
        features.append(feature)
        manifest_rows.append((row.uuid4, row.subset, row.instrument, row.instrument_id, row.song_id, str(path), rate))
        if len(features) % 2000 == 0:
            print(f"Extracted {len(features):,} / {len(metadata):,} WAVs", flush=True)

    exclusions = pd.DataFrame(exclusion_rows, columns=["uuid", "subset", "instrument_id", "reason"])
    exclusions.to_csv(output / "exclusions.csv", index=False)
    print_exclusions(metadata, exclusions)
    excluded_fractions = exclusions.groupby("subset").size() / metadata.groupby("subset").size()
    if (excluded_fractions > .05).any() or len(spurious) / len(metadata) > .05:
        raise ValueError("Widespread metadata/audio mismatch (over 5% of an official subset or release). "
                         "Check the data root and exclusions.csv.")

    manifest = pd.DataFrame(manifest_rows, columns=[
        "uuid4", "subset", "instrument", "instrument_id", "song_id", "path", "sample_rate",
    ])
    for subset in ("training", "validation", "test"):
        missing = set(range(len(CLASSES))) - set(manifest.loc[manifest.subset == subset, "instrument_id"])
        if missing:
            raise ValueError(f"Usable {subset} audio is missing class IDs {sorted(missing)}")
    manifest = grouped_split(manifest, seed)
    manifest.to_csv(manifest_file, index=False)
    print(manifest.groupby(["fit_split", "instrument_id"]).size().unstack(fill_value=0).to_string(), flush=True)
    groups = metadata.groupby("subset").song_id.agg(set).to_dict()
    overlaps = {
        f"{a}/{b}": len(groups[a] & groups[b])
        for a, b in [("training", "validation"), ("training", "test"), ("validation", "test")]
    }
    print(f"Identical song IDs across official splits: {overlaps} (IDs can be collection-specific).", flush=True)

    raw = np.stack(features)
    train_mask = manifest.fit_split == "classifier_train"
    scaler, classifier = fit_classifier(raw[train_mask], manifest.loc[train_mask, "instrument_id"].to_numpy(), seed)
    joblib.dump({"scaler": scaler, "classifier": classifier, "classes": list(CLASSES)}, model_file)
    for split in SPLITS:
        mask = manifest.fit_split == split
        z, probabilities = classify(raw[mask], scaler, classifier)
        np.savez_compressed(output / "cache" / f"{split}.npz", features=z, probabilities=probabilities,
                            labels=manifest.loc[mask, "instrument_id"].to_numpy(dtype=np.int64),
                            uuids=manifest.loc[mask, "uuid4"].to_numpy(dtype=str), times=TIMES)
    config.update(feature_dim=raw.shape[-1],
                  native_sample_rates=sorted(int(rate) for rate in manifest.sample_rate.unique()),
                  split_counts={str(k): int(v) for k, v in manifest.fit_split.value_counts().items()},
                  identical_official_song_ids=overlaps, manifest_sha256=checksum(manifest_file),
                  classifier_sha256=checksum(model_file))
    config["cache_id"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config_path)
    return config
