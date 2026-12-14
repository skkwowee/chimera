"""Link individual availability forecasts to the distribution of future roster balance."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from pairnet14 import STAGES, main, pair_inputs
from shared14 import Shared


def labels(d, h, rows):
    meta = d.iloc[rows][["series", "demo", "round", "seconds"]].copy()
    key = pd.MultiIndex.from_frame(meta)
    assert key.is_unique
    meta["seconds"] += 5
    successor = key.get_indexer(pd.MultiIndex.from_frame(meta))
    ok = successor >= 0
    src, dst = rows[ok], rows[successor[ok]]
    out = np.full((len(d), 10, 6), -1, dtype=np.int8)
    np.testing.assert_array_equal(h[src, -1, :, :6], h[dst, 6, :, :6])
    valid = h[src, -1, :, 5] > 0
    for j, step in enumerate([1, 2, 4, 6, 8, 10]):
        out[src, :, j] = np.where(valid, h[dst, 6 + step, :, 5] <= 0, -1)
    assert (np.diff(out, axis=2) >= 0).all()
    return out


def balance(prob):
    # Independent Bernoulli exits, five slots on each side.
    p = prob.reshape(-1, 2, 5)
    counts = torch.ones_like(p[:, :, :1])
    for i in range(5):
        v = p[:, :, i : i + 1]
        counts = torch.nn.functional.pad(counts * (1 - v), (0, 1)) + torch.nn.functional.pad(counts * v, (1, 0))
    joint = counts[:, 0, :, None] * counts[:, 1, None, :]
    return torch.stack(
        [joint.tril(-1).sum((1, 2)), joint.diagonal(dim1=1, dim2=2).sum(1), joint.triu(1).sum((1, 2))], 1
    )


class Roster(Shared):
    def __init__(self, *args, mix=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.mix = mix

    def forward(self, c, x, alive):
        raw, player = super().forward(c, x, alive)
        if self.mix:
            base = raw[:, 1:4]
            forecast = balance(player[:, :, -1].sigmoid() * alive)
            conditional = torch.lerp(base.softmax(1), forecast, self.mix)
            combined = conditional.clamp_min(1e-12).log() + base.logsumexp(1, keepdim=True)
            raw = torch.cat([raw[:, :1], combined, raw[:, 4:]], 1)
        return raw, player


BASE = dict(kind="pool", rank_weight=0.2, exponent=1.0, horizon_weight=0.5)
RECIPES = {
    "rosterAux": dict(**BASE, model_factory=Roster),
    "rosterMix": dict(**BASE, model_factory=partial(Roster, mix=0.35)),
    "rosterBoth": dict(**BASE, model_factory=partial(Roster, mix=0.35), occurrence_weight=0.5, direction_weight=0.35),
}

if __name__ == "__main__":
    main(RECIPES, "roster", STAGES, pair_inputs, extra_labels=labels)
