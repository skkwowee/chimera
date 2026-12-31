"""Score the original top-50 sightline picks against subsequent first damage."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelayline16 import OUT, main


def damage(d, *, unique=False):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    named = np.zeros(len(d), bool)
    incoming = named.copy()
    untouched = named.copy()
    for n, row in enumerate(d.itertuples(index=False)):
        t = min(row.help_tick, row.counter_tick)
        if t > 64:
            continue
        assert t < row.exit_tick
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, v, gun, kind, hp = log[lo:hi].T
        dt = tick - row.stamp - 32
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (a >= 0) & (a < 10) & (v >= 0) & (v < 10) & (a // 5 != v // 5)
        at = hurt & (dt == t)
        if row.help_tick < row.counter_tick:
            shooters = np.unique(a[at & (v == row.target)])
            assert len(shooters)
            named[n] = len(shooters) == 1 and shooters[0] == row.helper
            untouched[n] = named[n] and not (hurt & (dt > 0) & (dt <= t) & (v == row.helper)).any()
        if row.counter_tick < row.help_tick:
            victims = np.unique(v[at & (a == row.target)])
            incoming[n] = row.helper in victims and (not unique or len(victims) == 1)
    return named, incoming, untouched


def evaluate(d, clear, aligned, selections):
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelayline16_replay.csv")
    assert len(selections) == len(prior)
    named, incoming, untouched = damage(d)
    t = np.minimum(d.help_tick.to_numpy(), d.counter_tick.to_numpy())
    late = named & (t > 16)
    joint = clear & late
    assert not (clear & (t <= 16)).any()
    labels = dict(
        clear=clear,
        aligned=aligned,
        early=named & (t <= 16),
        late=late,
        joint=joint,
        clean_joint=joint & untouched,
        reverse_joint=clear & incoming,
    )
    print({k: (int(y.sum()), d.loc[y, "key"].nunique()) for k, y in labels.items()}, flush=True)
    rows = []
    for (meta, best, prob), old in zip(selections, prior.itertuples(index=False), strict=True):
        assert (meta["split"], meta["task"], meta["model"]) == (old.split, old.task, old.model)
        assert len(best) == old.budget and labels[old.task][best].sum() == old.hits
        np.testing.assert_allclose(prob[best].sum(), old.expected, atol=1e-8)
        hits = best[joint[best]]
        rows.append(
            dict(
                split=old.split,
                task=old.task,
                model=old.model,
                budget=len(best),
                **{k: y[best].sum() for k, y in labels.items()},
                joint_rounds=d.loc[joint, "key"].nunique(),
                joint_series=d.iloc[hits].series.nunique(),
                median_seconds=np.median(t[hits]) / 64 if len(hits) else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "worldrelayfinish16_replay.csv", index=False)


if __name__ == "__main__":
    main(evaluate)
