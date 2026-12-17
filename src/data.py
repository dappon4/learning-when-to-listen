"""Metadata discovery, WAV indexing, and deterministic song-group splitting."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import CLASSES

REQUIRED = ("subset", "instrument", "instrument_id", "song_id", "uuid4")
OFFICIAL_SPLITS = ("training", "validation", "test")
UUID_PATTERN = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
WAV_PATTERN = re.compile(
    rf"Medley-solos-DB_(training|validation|test)-([0-7])_({UUID_PATTERN})\.wav", re.IGNORECASE,
)


def read_metadata(data_root, metadata=None):
    if metadata is None:
        candidates = sorted(path for path in Path(data_root).rglob("*")
                            if path.suffix.lower() == ".csv" and path.is_file())
        official = [path for path in candidates if path.name.lower() == "medley-solos-db_metadata.csv"]
        named = [path for path in candidates if "metadata" in path.stem.lower()]
        options = official or named or candidates
        if len(options) != 1:
            raise ValueError("Expected one Medley metadata CSV. Pass --metadata to select it explicitly.")
        metadata = options[0]

    frame = pd.read_csv(metadata, dtype=str, keep_default_na=False)
    frame.columns = [re.sub(r"\s+", "_", column.strip().lower()) for column in frame.columns]
    missing = set(REQUIRED) - set(frame.columns)
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Invalid metadata headers. Missing fields: {sorted(missing)}")
    frame = frame.loc[:, list(REQUIRED)].apply(lambda column: column.str.strip())
    frame["uuid4"] = frame.uuid4.str.lower()
    frame["subset"] = frame.subset.str.lower()
    frame["instrument"] = frame.instrument.str.lower().str.replace(r"\s+", " ", regex=True)
    if not frame.subset.isin(OFFICIAL_SPLITS).all():
        raise ValueError("Metadata contains an invalid subset")
    if not frame.uuid4.str.fullmatch(UUID_PATTERN).all():
        raise ValueError("Metadata contains invalid UUIDs")
    if frame.uuid4.duplicated().any():
        raise ValueError("Duplicate UUIDs in metadata")
    if not frame.instrument_id.str.fullmatch("[0-7]").all() or frame.song_id.eq("").any():
        raise ValueError("Metadata contains invalid instrument IDs or empty song IDs")
    frame["instrument_id"] = frame.instrument_id.astype(int)
    expected = dict(enumerate(CLASSES))
    actual = set(zip(frame.instrument_id, frame.instrument, strict=True))
    if actual != set(expected.items()):
        raise ValueError("Metadata instrument names and IDs do not match the eight canonical classes")
    return frame


def wav_index(data_root):
    index = {}
    for path in Path(data_root).rglob("*"):
        if path.suffix.lower() != ".wav" or not path.is_file():
            continue
        match = WAV_PATTERN.fullmatch(path.name)
        if not match:
            if path.name.lower().startswith("medley-solos-db_"):
                raise ValueError(f"Invalid Medley WAV filename: {path.name}")
            continue
        subset, label, uuid = match.groups()
        uuid = uuid.lower()
        if uuid in index:
            raise ValueError(f"Duplicate WAV UUID {uuid}")
        index[uuid] = (path, subset.lower(), int(label))
    return index


def grouped_split(frame, seed=42):
    training = frame.loc[frame.subset == "training"]
    by_song = pd.crosstab(training.song_id, training.instrument_id).reindex(
        columns=range(len(CLASSES)), fill_value=0,
    )
    counts = by_song.to_numpy()
    totals = counts.sum(axis=0)
    source_counts = (counts > 0).sum(axis=0)
    if np.any(source_counts < 2):
        raise ValueError(f"Training classes need at least two distinct songs each: {source_counts.tolist()}")

    rng = np.random.default_rng(seed)
    target = .225
    chosen, best = None, np.inf
    # Try cuts of different deterministic song orders. Score clip balance, including each class.
    for _ in range(256):
        order = rng.permutation(len(counts))
        cumulative = counts[order].cumsum(axis=0)
        valid = ((cumulative > 0) & (cumulative < totals)).all(axis=1)
        ratios = cumulative / totals
        objective = np.abs(cumulative.sum(axis=1) / totals.sum() - target)
        objective += np.abs(ratios - target).mean(axis=1)
        objective[~valid] = np.inf
        cut = objective.argmin()
        if objective[cut] < best:
            best = objective[cut]
            chosen = by_song.index[order[:cut + 1]]
    if chosen is None:
        raise ValueError(f"No deterministic grouped split covered every class. "
                         f"Training song counts per class: {source_counts.tolist()}")

    assigned = frame.copy()
    assigned["fit_split"] = assigned.subset.replace({"training": "classifier_train"})
    assigned.loc[assigned.subset.eq("training") & assigned.song_id.isin(chosen), "fit_split"] = "policy_train"
    return assigned
