from __future__ import annotations

import numpy as np

from .models import ANCHOR_TAILS, Calibration
from .store import Scope, Store

PROBES = 120
MIN_VECTORS = 300


def probe_text(text: str) -> str:
    words = text.split()
    if len(words) >= 12:
        start = len(words) // 3
        return " ".join(words[start:start + 10])
    flat = "".join(text.split()) if len(words) < 4 else text
    start = len(flat) // 3
    return flat[start:start + 24]


def probes(store: Store, model: str, count: int = PROBES, seed: int = 0) -> list[tuple[int, int, str]]:
    return [(seg, item, probe_text(text)) for seg, item, text in store.sample_texts(count, model, seed)]


def standardize(scores: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    z = np.empty_like(scores)
    if len(scores) == 0:
        return z
    everyone = float(scores.mean())
    spread = float(scores.std()) or 1.0
    for kind in np.unique(kinds):
        mask = kinds == kind
        z[mask] = (scores[mask] - (float(scores[mask].mean()) if mask.sum() >= 20 else everyone)) / spread
    return z


class Space:

    def __init__(self, store: Store, model: str):
        v = store.vectors(Scope(), model)
        self.ids, self.items, self.kinds = v.ids, v.items, v.kinds
        self.matrix = v.matrix.astype(np.float32)
        self.text = self.kinds == "text"

    def __len__(self) -> int:
        return int(self.text.sum())

    def z(self, query: np.ndarray) -> np.ndarray:
        return standardize(self.matrix @ query.astype(np.float32), self.kinds)

    def unrelated_z(self, queries: np.ndarray, items: list[int], per_query: int = 4000, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = []
        for query, item in zip(queries, items):
            z = self.z(query)[self.items != item]
            out.append(z if len(z) <= per_query else rng.choice(z, per_query, replace=False))
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def known_item(self, queries: np.ndarray, items: list[int]) -> dict:
        from .compare import known_item

        return known_item(self.matrix[self.text], self.items[self.text], np.asarray(queries, np.float32), items)


def _scores(space: Space, queries: np.ndarray, items: list[int]) -> dict[str, np.ndarray]:
    z = space.unrelated_z(queries, items)
    return {k: z for k in Calibration.__dataclass_fields__}


def matched(old: dict[str, np.ndarray], new: dict[str, np.ndarray], cal: Calibration) -> Calibration:
    values = {}
    for key, threshold in cal.as_dict().items():
        a, b = old[key], new[key]
        if not len(a) or not len(b):
            values[key] = threshold
            continue
        share = float((a >= threshold).mean())
        if 1 / len(a) <= share <= 1 - 1 / len(a):
            values[key] = float(np.quantile(b, 1 - share))
        else:
            values[key] = float(b.mean() + (threshold - a.mean()) / (a.std() or 1.0) * b.std())
    return Calibration(**values)


def shares(scores: dict[str, np.ndarray], cal: Calibration) -> dict:
    return {k: float((scores[k] >= v).mean()) if len(scores[k]) else 0.0 for k, v in cal.as_dict().items()}


def calibrate(store: Store, model: str, queries: np.ndarray, sample: list[tuple[int, int, str]],
              reference: tuple[str, Calibration, np.ndarray] | None) -> tuple[Calibration, str]:
    items = [item for _, item, _ in sample]
    space = Space(store, model)
    if len(space) < MIN_VECTORS or len(sample) < 20:
        kept = reference[1] if reference else Calibration()
        return kept, f"kept ({len(space)} passages are too few to measure)"
    new = _scores(space, queries, items)
    if reference is None:
        values = {k: float(np.quantile(new[k], 1 - ANCHOR_TAILS[k])) for k in ANCHOR_TAILS}
        return Calibration(**values), "matched to the default model's shares"
    old_model, old_cal, old_queries = reference
    old = _scores(Space(store, old_model), old_queries, items)
    return matched(old, new, old_cal), f"matched to {old_model} on this index"
