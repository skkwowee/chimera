"""Transfer +16, +24, +32 hit windows into training only. Keep +8 evaluation fixed. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavengefollow16 import OUT, compare, fit, run, study


def transfer(split, meta, g, mask, w, fold, *args, cache, rows, calls, enrich=None, extension=None):
    if not cache:
        for offset in [8, 16, 24, 32]:
            cache[offset] = study(
                split,
                meta,
                g,
                mask,
                w,
                fold,
                *args,
                cache={},
                rows=[],
                calls=[],
                offset=offset,
                enrich=enrich,
                collect=lambda *a: a,
            )
            print(offset, len(cache[offset][0]), flush=True)
    u = cache[8][0]
    n = np.bincount(u, minlength=len(g))
    use = mask & (n > 0)
    all_u, base, timing, full, swap, follow, lethal, lead = [
        np.concatenate(a) for a in zip(*(a[:8] for a in cache.values()), strict=True)
    ]
    m = len(u)
    np.testing.assert_array_equal(u, all_u[:m])
    weights = np.column_stack([w[:, a[0]] / np.bincount(a[0])[a[0]] for a in cache.values()])
    local = weights[:, :m]
    assert (local.sum(1) > 0).all()
    for j in np.unique(fold[use]):
        assert not np.isin(g[use & (fold == j)], g[all_u[weights[j] > 0]]).any()
    normalized = weights * (local.sum(1) / weights.sum(1))[:, None]

    def pool(x):
        return np.bincount(u, x, minlength=len(g)) / n.clip(1)

    def predict(x, label, wt, pen):
        if x is None:
            return (wt @ label[: wt.shape[1]] / wt.sum(1))[fold[u]]
        size = wt.shape[1]
        coef = fit(x[:size], label[:size] * 0.998 + 0.001, np.arange(size), wt, True, pen=pen)[fold[u]]
        return expit((x[:m] * coef).sum(1))

    scores = {}
    for name, x, wt, pen in [
        ("prior", None, local, 0),
        ("pooledPrior", None, weights, 0),
        ("base", base, local, 30),
        ("local", full, local, 30),
        ("shrunk", full, local, 120),
        ("pooled", full, weights, 30),
        ("matched", full, normalized, 30),
        ("strong", full, weights, 120),
        ("wrong", swap, weights, 120),
        ("simple", base, weights, 120),
        ("timing", timing, weights, 120),
    ]:
        p = predict(x, follow, wt, pen)
        q = predict(x, lethal, wt, pen)
        scores[name] = np.c_[pool((p - follow[:m]) ** 2), pool((q - lethal[:m]) ** 2)]
        for cutoff in [0, 0.5, 0.7]:
            sel = use[u] & (p >= cutoff)
            ok = sel & (follow[:m] > 0)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    pairs=use[u].sum(),
                    hits=follow[:m][use[u]].sum(),
                    deaths=lethal[:m][use[u]].sum(),
                    calls=sel.sum(),
                    correct=ok.sum(),
                    false=(sel & ~ok).sum(),
                    expected=p[sel].sum(),
                    four=(ok & (lead[:m] >= 4)).sum(),
                    train_min=(wt > 0).sum(1).min(),
                    train_max=(wt > 0).sum(1).max(),
                )
            )
    tests = [("strong", name) for name in scores if name != "strong"] + [
        ("local", "base"),
        ("matched", "local"),
        ("shrunk", "local"),
        ("pooled", "local"),
        ("pooledPrior", "prior"),
    ]
    compare(rows, meta, g, use, 8, "transfer", split, scores, tests, ["damage", "lethal"])
    if extension is not None:
        extension(
            split,
            meta,
            g,
            use,
            u,
            base,
            timing,
            full,
            swap,
            follow,
            lethal,
            lead,
            weights,
            pool,
            predict,
            rows,
            np.vstack([a[8] for a in cache.values()]),
        )
    print(split, calls[-1], flush=True)


if __name__ == "__main__":
    rows = []
    calls = []
    run(partial(transfer, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengetransfer16_{key}.csv", index=False, float_format="%.10f")
