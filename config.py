from pathlib import Path

import numpy as np

DELTA_T = 0.25
TIMES = np.arange(1, 12, dtype=np.float32) * DELTA_T
COSTS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
REPRESENTATIVE_COST = 0.2
SEEDS = (42, 43, 44)
UPDATES = 10_000
SMOKE_UPDATES = 100
SPLITS = ("classifier_train", "policy_train", "validation", "test")
CLASSES = (
    "clarinet", "distorted electric guitar", "female singer", "flute",
    "piano", "tenor saxophone", "trumpet", "violin",
)
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "datasets" / "medley-solos-db-v1.2"
