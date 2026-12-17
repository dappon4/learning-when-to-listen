"""Paired, song-cluster bootstrap for fixed logistic-policy comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd

from config import COSTS, SEEDS

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "max": ROOT / "outputs" / "clip_results.csv",
    "double": ROOT / "outputs" / "refinement" / "logistic-double" / "clip_results.csv",
}
N_BOOT = 10_000


def paired_delta(path: Path, manifest: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["method", "seed", "split", "cost", "uuid", "return"])
    frame = frame[(frame.split == "test") & frame.method.isin({left, right})]
    keys = ["uuid", "cost", "seed"]
    wide = frame.pivot(index=keys, columns="method", values="return")
    expected = pd.MultiIndex.from_product((manifest.uuid, COSTS, SEEDS), names=keys)
    if len(wide) != len(expected) or not expected.isin(wide.index).all() or wide.isna().any().any():
        raise ValueError(f"Expected paired returns for every test UUID, cost, and seed in {path}")
    wide["delta"] = wide[left] - wide[right]
    result = wide.groupby(level="uuid").delta.mean().rename("delta").reset_index()
    result = result.merge(manifest[["uuid", "song_id"]], on="uuid", validate="one_to_one")
    return result[["uuid", "song_id", "delta"]]


def bootstrap(rows: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float, int, int]:
    point = float(rows.delta.mean())
    songs = rows.groupby("song_id", sort=False).delta.agg(["sum", "size"])
    draws = rng.integers(len(songs), size=(N_BOOT, len(songs)))
    boot = songs["sum"].to_numpy()[draws].sum(axis=1) / songs["size"].to_numpy()[draws].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return point, float(low), float(high), len(rows), len(songs)


def main() -> None:
    manifest = pd.read_csv(ROOT / "outputs" / "manifest.csv", usecols=["uuid4", "song_id", "fit_split"])
    manifest = manifest[manifest.fit_split == "test"].rename(columns={"uuid4": "uuid"})
    rng = np.random.default_rng(20261212)
    records = []
    for run, path in RUNS.items():
        for right in ("confidence_q", "myopic"):
            rows = paired_delta(path, manifest, "temporal_q", right)
            point, low, high, clips, songs = bootstrap(rows, rng)
            records.append({"backup": run, "comparison": f"temporal_q - {right}",
                            "mean_delta": point, "bootstrap_low": low, "bootstrap_high": high,
                            "clips": clips, "songs": songs, "bootstrap_replicates": N_BOOT})
    output = ROOT / "paper" / "paired_bootstrap.csv"
    pd.DataFrame(records).to_csv(output, index=False)
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
