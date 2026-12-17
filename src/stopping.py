"""Causal observations and common stopping outcomes."""

import numpy as np

from config import DELTA_T

CONTINUE, STOP = 0, 1


def observations(data, temporal=False):
    """Build prefix-local features. The policy appends the current cost."""
    probabilities = np.asarray(data["probabilities"], dtype=np.float32)
    n, horizon, _ = probabilities.shape
    elapsed = np.broadcast_to(
        (np.arange(1, horizon + 1, dtype=np.float32) / horizon)[None, :, None], (n, horizon, 1),
    )
    if not temporal:
        return np.concatenate([probabilities, elapsed], axis=2)

    changes = np.zeros_like(probabilities)
    changes[:, 1:] = probabilities[:, 1:] - probabilities[:, :-1]
    predictions = probabilities.argmax(axis=2)
    mean_change = np.zeros((n, horizon, 1), dtype=np.float32)
    changed_label = np.zeros_like(mean_change)
    cosine_distance = np.zeros_like(mean_change)
    features = np.asarray(data["features"], dtype=np.float32)
    norms = np.linalg.norm(features, axis=2)
    for step in range(1, horizon):
        first = max(1, step - 2)
        mean_change[:, step, 0] = np.abs(changes[:, first:step + 1]).mean(axis=(1, 2))
        changed_label[:, step, 0] = (
            predictions[:, first:step + 1] != predictions[:, first - 1:step]
        ).mean(axis=1)
        active = (norms[:, step] > 1e-12) & (norms[:, step - 1] > 1e-12)
        dot = (features[active, step] * features[active, step - 1]).sum(axis=1)
        similarity = dot / (norms[active, step] * norms[active, step - 1])
        cosine_distance[active, step, 0] = 1 - np.clip(similarity, -1, 1)
    return np.concatenate([probabilities, elapsed, changes, mean_change, changed_label, cosine_distance], axis=2)


def outcomes(data, stops, cost):
    stops = np.asarray(stops, dtype=int)
    labels = data["labels"]
    times = data["times"]
    if stops.shape != labels.shape or (stops < 0).any() or (stops >= len(times)).any():
        raise ValueError("Each clip needs a valid zero-based stopping index.")
    predictions = data["probabilities"][np.arange(len(stops)), stops].argmax(axis=1)
    latency = times[stops]
    reward = np.where(predictions == labels, 1., -1.) - float(cost) * DELTA_T * stops
    return predictions, latency, reward
