"""Validation-selected deterministic baselines and the clairvoyant upper bound."""

from fractions import Fraction

import numpy as np

from config import DELTA_T


def oracle_stops(data, cost):
    correct = data["probabilities"].argmax(axis=2) == data["labels"][:, None]
    values = np.where(correct, 1., -1.) - cost * DELTA_T * np.arange(correct.shape[1])
    return values.argmax(axis=1)


def baseline_stops(method, data, setting):
    probabilities = data["probabilities"]
    n, horizon, _ = probabilities.shape
    if method == "fixed":
        return np.full(n, setting, dtype=int)
    if setting is None:
        return np.full(n, horizon - 1, dtype=int)
    if method == "threshold":
        threshold, length = setting, 1
    elif method == "stability":
        threshold, length = setting["threshold"], setting["length"]
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    confidence = probabilities.max(axis=2)
    labels = probabilities.argmax(axis=2)
    stops = np.full(n, horizon - 1, dtype=int)
    for step in range(length - 1, horizon - 1):
        stable = (labels[:, step - length + 1:step + 1] == labels[:, step:step + 1]).all(axis=1)
        choose = (stops == horizon - 1) & stable & (confidence[:, step] >= threshold)
        stops[choose] = step
    return stops


def select_baselines(validation, costs):
    correct = validation["probabilities"].argmax(axis=2) == validation["labels"][:, None]
    clips = np.arange(len(correct))
    thresholds = [i / 50 for i in range(51)]
    candidates = {
        "fixed": list(range(correct.shape[1])),
        "threshold": [*thresholds, None],
        "stability": [{"threshold": value, "length": length}
                      for length in (1, 2, 3) for value in thresholds] + [None],
    }
    operating_points = {}
    for method, settings in candidates.items():
        operating_points[method] = []
        for setting in settings:
            stops = baseline_stops(method, validation, setting)
            operating_points[method].append((int(correct[clips, stops].sum()), int(stops.sum()), setting))

    result = {}
    for cost in costs:
        delay = Fraction(str(cost)) * Fraction(str(DELTA_T))
        result[str(float(cost))] = {
            method: max(points, key=lambda point: (2 * point[0] - delay * point[1], -point[1]))[2]
            for method, points in operating_points.items()
        }
    return result
