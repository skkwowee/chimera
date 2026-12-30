"""One next-victim alert per trigger with nested threshold fitting. Development only."""

import numpy as np
import pandas as pd
from worldcheckpoints16 import OUT, collect, joint, main, run


def forecast(data, index, mask, fold):
    d, u, v, mat, _, victim, *_ = data
    keep = mask[index]
    take = keep[u]
    local = np.cumsum(keep) - 1
    p = joint(mat[take], local[u[take]], v[take], victim[keep], d.series.to_numpy()[keep], fold[index[keep]])
    out = np.zeros((len(mask), 10))
    out[index[keep]] = p[:, :10]
    return out


def outcome(p, truth, lead):
    q = p.max(2)
    correct = p.argmax(2) == truth[:, None]
    time = lead[:, None] - np.array([8, 16])
    return q, correct, time


def decide(q, a, b):
    return np.where(q[:, 0] >= a, 0, np.where(q[:, 1] >= b, 1, 2))


def choose(data, budget, mode):
    q, right, time = data
    grid = np.r_[np.arange(0.35, 0.96, 0.025), 1.01]
    early = [1.01] if mode == "late" else grid
    late = [1.01] if mode == "early" else grid
    best = None
    for a in early:
        for b in late:
            opt = decide(q, a, b)
            call = opt[:, None] == np.arange(2)
            false = (call & ~right).sum()
            if false > budget * len(q):
                continue
            hits = call & right
            key = ((hits & (time >= 16)).sum(), hits.sum(), -false, a, b)
            if best is None or key > best:
                best = key
    return best[-2:]


def compare(*args):
    data = [run(*args, offset=t, audit=collect) for t in (8, 16)]
    d = data[0][0]
    n = len(d)

    def keys(frame):
        return pd.MultiIndex.from_frame(frame[["trigger_row", "trigger_tick"]])

    idx = [np.arange(n), keys(d).get_indexer(keys(data[1][0]))]
    assert n == 820 and len(idx[1]) == 611 and (idx[1] >= 0).all()
    truth = data[0][5]
    lead = data[0][-1]
    np.testing.assert_array_equal(truth[idx[1]], data[1][5])
    np.testing.assert_array_equal(idx[1], np.flatnonzero(lead > 16))
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    thresholds = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:

        def predict(mask, groups):
            return np.stack([forecast(ds, ix, mask, groups) for ds, ix in zip(data, idx, strict=True)], axis=1)

        p = predict(np.ones(n, bool), fold)
        q, right, time = outcome(p, truth, lead)
        assert (q[:, 0] >= 0.7).sum() == (190 if split == "series" else 193)
        assert (q[:, 1] >= 0.7).sum() == (120 if split == "series" else 123)
        policies = {
            (budget, mode): np.full(n, -1) for budget in (0.03, 0.06, 0.10) for mode in ("early", "late", "adaptive")
        }
        for f in np.unique(fold):
            test = fold == f
            train = ~np.isin(series, series[test])
            inner = predict(train, ids % 3)
            fitdata = outcome(inner[train], truth[train], lead[train])
            for (budget, mode), decision in policies.items():
                a, b = choose(fitdata, budget, mode)
                thresholds.append(
                    dict(
                        split=split,
                        fold=f,
                        budget=budget,
                        mode=mode,
                        early=a,
                        late=b,
                        train=train.sum(),
                        test=test.sum(),
                    )
                )
                decision[test] = decide(q[test], a, b)
        refs = {}
        for (budget, mode), choice in policies.items():
            assert (choice >= 0).all() and not ((choice == 1) & (lead <= 16)).any()
            call = choice[:, None] == np.arange(2)
            good = call & right
            timely = (good & (time >= 16)).any(1).astype(float)
            if mode == "early":
                refs[budget] = timely
            diff = timely - refs[budget]
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    budget=budget,
                    mode=mode,
                    n=n,
                    early=(choice == 0).sum(),
                    late=(choice == 1).sum(),
                    abstain=(choice == 2).sum(),
                    expected=q[call].sum(),
                    correct=good.sum(),
                    false=(call & ~right).sum(),
                    quarter=timely.sum(),
                    half=(good & (time >= 32)).sum(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                )
            )
    for suffix, items in [("scores", rows), ("thresholds", thresholds)]:
        pd.DataFrame(items).to_csv(OUT / f"worldalertpolicy16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare, with_state=True)
