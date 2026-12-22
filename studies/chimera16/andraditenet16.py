"""Andradite. Learn early kill timing from empirical damage tails.

For every pair, derive P(raw damage >= HP) for one or two independent
draws from the relevant development gun family and armor pool. These
are feature curves, not hit forecasts. Account for ammunition, delay,
opposing pressure and motion using Prehnite's current impact encoder.
Integrate the learned odds correction through all 1024 loss sets.
Match the original network exactly in a zero-correction control.

Use uncapped opposing gun hit amounts from Costhurt, pooled across
helmet status because it is unavailable in this injury sample. Drop
the focal series inside each legal fold even for in-sample lookups.
Never query which gun will actually hit, or the actual later health.
Primary Brier is opposing firearm death within eight ticks across
living players at all spectator development impacts vs Prehnite.
"""

import numpy as np
import pandas as pd
from costhurt16 import ALIASES, GUNS, family
from hiddeniteview16 import setup as sample
from monaziteear16 import REV, K, V, development, indices, tensor
from prehnitenet16 import OUT, WIDTH, Race, compact, future, run, state, torch
from prehnitenet16 import design as previous
from prehnitenet16 import path as old

TEST = ("zero", "flat", "one", "othergun", "older", "fixed", "quiet", "long")


def path(s, k):
    return OUT / f"andraditenet-{s}-{k}-local.npz"


def guns(name):
    unique, back = np.unique(name, return_inverse=True)
    x = pd.Series(unique).str.lower().str.replace("[^a-z0-9]", "", regex=True).replace(ALIASES)
    return family(x.where(x.isin(GUNS), "").to_numpy()).astype("i8")[back.reshape(name.shape)]


def setup(t):
    base = state(t)
    d = development()[0]
    _, demo, total, series = sample(d, t)
    # Collapse helmets, retain armor. Protection index is armor + 2*helmet.
    total = total.reshape(len(series), 9, 2, 2, 101).sum(2)
    regions = {}
    kit = guns(base[2])
    for key in ("current", "older", "othergun", "flat"):
        age = key == "older"
        g = kit[:, 0 if age else 1]
        if key == "othergun":
            g = g[np.arange(len(g))[:, None], indices(t["live"])]
        if key == "flat":
            g = np.zeros_like(g)
        x = t["pos"][:, :, 3 if age else 5]
        hp = x[:, V, 5].astype("i8")
        armor = (x[:, V, 6] > 0).astype(int)
        lookup = ((demo[:, None] * 9 + g[:, K]) * 2 + armor) * 101 + hp
        regions[key] = tensor(lookup)
    return dict(base=base, regions=regions, series=series, total=total, demo=demo)


def curves(state, tr):
    b = state["demo"]
    series = state["series"]
    total = state["total"]
    idx = np.unique(b, return_index=True)[1]
    by = tr[:, idx]
    np.testing.assert_array_equal(tr, by[:, b])
    allowed = by[:, None, :] & (series[:, None] != series[None, :])[None]
    counts = allowed.reshape(-1, len(series)).astype(float) @ total.reshape(len(series), -1)
    assert (counts.sum(1) > 0).all()
    arrays = []
    for fold in counts.reshape(len(tr), *total.shape):
        all_guns = fold.sum((1, 2), keepdims=True)
        prior = all_guns / all_guns[..., :1].clip(1)
        weapon = fold.sum(2, keepdims=True)
        base = (weapon + 50 * prior) / (weapon[..., :1] + 50)
        law = (fold + 24 * base) / (fold[..., :1] + 24)
        pooled = fold.sum(1)
        law[:, 0] = (pooled + 50 * prior[:, 0]) / (pooled[..., :1] + 50)
        # The last cell includes all amounts >=100. Above 100 neither
        # convolution nor clipping changes an evaluated threshold.
        pmf = -np.diff(law, axis=-1, append=0)
        assert pmf.min() > -1e-8
        mass = np.fft.irfft(np.fft.rfft(pmf, n=210, axis=-1) ** 2, n=210, axis=-1)
        twice = mass[..., ::-1].cumsum(-1)[..., ::-1][..., :101].clip(0, 1)
        assert (twice + 1e-7 >= law).all()
        arrays.append(np.stack([law, twice], -1).reshape(-1, 2).astype("f"))
    return tensor(np.stack(arrays))


class Prior:
    def __init__(self, parent, state, split, s, k):
        if state.get("split") != s:
            state["table"] = curves(state, split[0])
            state["split"] = s
        self.law = state["table"]
        self.lookup = state["regions"].get(k, state["regions"]["current"])
        self.parent = parent

    def __getitem__(self, index):
        f, i = index
        p = self.law[f[..., None], self.lookup[i]]
        return torch.cat([self.parent[index], p.flatten(2)], 2)


def design(t, u, state, k):
    return previous(t, u, state["base"], k if k in ("quiet", "long") else "race")


class Lethal(Race):
    def __init__(self, *args):
        super().__init__(*args)
        self.lethality = torch.nn.Parameter(torch.zeros(args[0], 10, 4, device=self.bit.device))
        self.opposite = tensor(REV)

    def forward(self, x, e, z, live, op, offset):
        n, m = live.shape[:2]
        core = offset[..., :-100]
        if self.key == "zero":
            return super().forward(x, e, z, live, op, core)
        a, b = offset[..., -100:].reshape(n, m, 50, 2).unbind(-1)
        f = core[..., -WIDTH * 50 :].reshape(n, m, 50, WIDTH)
        snap = f[..., 8]
        fire = f[..., 5]
        start = f[..., 6]
        approach = f[..., 7] if self.key != "fixed" else start
        if self.key == "one":
            b = a
        v = torch.stack(
            [
                a,
                b,
                torch.logit(a.clamp(0.03, 0.97)) * 0.25,
                a * fire,
                a * snap,
                b * snap,
                a * approach,
                b * approach,
                a.index_select(2, self.opposite) * snap,
                b.index_select(2, self.opposite) * snap,
            ],
            -1,
        )
        shift = (2 * v.flatten(1, 2) @ self.lethality).reshape(n, m, 10, 5, 4)
        return super().forward(x, e, z, live, op, core, shift)


if __name__ == "__main__":
    run(
        path,
        lambda s: ("curve",) + (TEST if s == "strict" else ()),
        setup,
        design,
        Lethal,
        compact,
        future,
        1695,
        Prior,
    )
    with np.load(path("strict", "zero")) as a, np.load(old("strict", "race")) as b:
        for k in b.files:
            np.testing.assert_array_equal(a[k], b[k])
