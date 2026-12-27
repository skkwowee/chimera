"""Fixed risk bins and first threshold crossings for offline teammate commentary. Development only."""

from functools import partial
from itertools import pairwise

import numpy as np
import pandas as pd
from worlddamagetime16 import OUT, run, sequence, timing


def monitor(split, key, meta, g, use, tick, pred, truth, lead, bins, calls):
    if key not in ["duel", "team", "pooled", "combined", "swapped"]:
        return
    ix = np.flatnonzero(use)
    ix = ix[np.argsort(tick[ix], kind="stable")]
    risks = pred[:, [1, 3]]
    risk = risks.sum(1)
    events = truth[:, [1, 3]]
    event = events.sum(1) > 0
    assert (lead[ix[event[ix]]] > 0).all()
    series = pd.factorize(meta.series.to_numpy()[g])[0]
    present = np.unique(series[ix])
    rng = np.random.default_rng(1601)
    draws = rng.choice(present, size=(2000, len(present)))
    rounds = len(np.unique(g[ix]))
    cuts = [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]
    for lo, hi in pairwise(cuts):
        sel = ix[(risk[ix] >= lo) & (risk[ix] < hi)]
        bins.append(
            dict(
                split=split,
                model=key,
                lower=lo,
                upper=hi,
                reads=len(sel),
                observed=event[sel].sum(),
                expected=risk[sel].sum(),
            )
        )
    for threshold in cuts[2:-1]:
        sel = ix[risk[ix] >= threshold]
        _, first = np.unique(g[sel], return_index=True)
        take = sel[first]
        ok = take[event[take]]
        assert len(np.unique(g[take])) == len(take)
        role = (risks[ok].argmax(1) == events[ok].argmax(1)).sum()

        def boot(i):
            return np.bincount(series[i], minlength=len(meta))[draws].sum(1)

        n = boot(take)
        valid = n > 0
        interval = np.quantile(boot(ok)[valid] / n[valid], [0.025, 0.975]) if valid.any() else [np.nan, np.nan]
        calls.append(
            dict(
                split=split,
                model=key,
                threshold=threshold,
                rounds=rounds,
                calls=len(take),
                coverage=len(take) / rounds,
                series=len(np.unique(series[take])),
                hits=len(ok),
                errors=len(take) - len(ok),
                expected=risk[take].sum(),
                role_correct=role,
                quarter=(lead[ok] >= 0.25).sum(),
                half=(lead[ok] >= 0.5).sum(),
                median_s=np.median(lead[ok]) if len(ok) else np.nan,
                precision_low=interval[0],
                precision_high=interval[1],
                nonempty=valid.sum(),
            )
        )


if __name__ == "__main__":
    bins = []
    calls = []
    run(
        partial(
            sequence, audit=[], extension=partial(timing, counts=[]), monitor=partial(monitor, bins=bins, calls=calls)
        ),
        "worlddamagecall16",
        sequence=True,
    )
    for k, data in [("bins", bins), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worlddamagecall16_{k}.csv", index=False, float_format="%.10f")
