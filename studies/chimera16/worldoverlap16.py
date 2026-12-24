"""Shared sight lines and competing targets at the opening kill. Development only."""

import numpy as np
import pandas as pd
from worldpath16 import OUT, I, J, align, compare, development, expit, fit, forecast, inputs, price


def design(g, i, rev, paths, models):
    d = development()[0]
    with np.load(OUT / "deltarole-local.npz") as t:
        gids = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[t["r"]]
        nine = (t["x"][:, -1, :, 5] > 0).sum(1) == 9
        keys = np.flatnonzero(nine)
        assert len(np.unique(gids[nine])) == len(keys)
        j = pd.Index(gids[nine]).get_indexer(g)
        assert (j >= 0).all()
        keys_j = t["r"][keys[j]]
        tick = t["tick"][keys[j]]
        b = t["v"][keys[j]]
    row, k = np.where((b[:, None] != I) & (b[:, None] != J))
    np.testing.assert_array_equal(row, i)
    s, v = I[k], J[k]
    np.testing.assert_array_equal(s[rev], v)
    slots = np.arange(10)
    pos = np.full((len(g), 10, 10), len(i))
    pos[i, s, v] = np.arange(len(i))
    other = pos[i[:, None], slots, v[:, None]]
    other[other == np.arange(len(i))[:, None]] = len(i)
    assert np.isin((other < len(i)).sum(1), [3, 4]).all()

    def neighbors(a):
        return np.vstack([a, np.zeros((1, a.shape[1]))])[other].max(1)

    def motion(k):
        f = paths[:, k, :2].max((1, 2))
        return np.maximum(f, paths[:, 2:, :2, 0].max((1, 2)))

    p = motion(0)
    base = np.c_[models["cue"], p, p[rev]]

    def both(a):
        return np.c_[a, a[rev]]

    def shared(k, wrong=False):
        # Each column uses the same target displacement across all shooters.
        views = np.concatenate([paths[:, k, :2, 0], paths[:, k, :2, 1], paths[:, 2, :2, 0], paths[:, 3, :2, 0]], 1)
        z = []
        for a in views.transpose(2, 0, 1):
            helpers = neighbors(a)
            if wrong:
                helpers = helpers[:, [1, 0, 3, 2, 6, 7, 4, 5]]
            z.append((a * helpers).max(1))
        return both(np.column_stack(z))

    support = both(neighbors(p))
    # Other targets for each shooter, via the reverse edges of other attackers on the shooter.
    alt = both(neighbors(p[rev]))
    cross = shared(0)
    return (s, v, tick, keys_j), dict(
        pair=base,
        support=np.c_[base, support],
        alternate=np.c_[base, alt],
        cross=np.c_[base, cross],
        misalign=np.c_[base, shared(0, True)],
        reverse=np.c_[base, shared(1)],
        joint=np.c_[base, support, alt, cross],
    )


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    _, bank = design(g, i, rev, paths, models)
    n = len(g)

    def group(p):
        return (role * p[:, None]).reshape(n, 40, 4).sum(1)

    def errors(p, t):
        diff = (p - t).reshape(n, 40)
        return np.c_[(diff**2).sum(1) + diff.sum(1) ** 2, (group(p) - group(t)) ** 2]

    rows = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        truth = y & (lag[i] >= 32)
        direct, base, change = price(ctx, win, tr, test, group(y))
        winners = dict(direct=((direct - win) ** 2)[:, None])
        anypair = {}
        delayed = {}
        for name, x in bank.items():
            p = forecast(x, y, i, tr, test)
            ix = i[y]
            co = fit(x[y], truth[y].astype(float), np.arange(len(ix)), tr[:, ix].astype(float), True, pen=20)
            wait = expit(np.einsum("ij,ij->i", co[fold[i]], x))
            anypair[name] = errors(p, y)
            delayed[name] = errors(p * wait, truth)
            winners[name] = ((base + (change * group(p)).sum(1) - win) ** 2)[:, None]
        tests = [(k, "pair") for k in ["support", "alternate", "cross", "joint"]] + [
            ("cross", "misalign"),
            ("cross", "reverse"),
            ("joint", "cross"),
        ]
        for lead, table in [(1, anypair), (32, delayed)]:
            compare(
                rows,
                meta,
                g,
                use,
                lead,
                "opening",
                split,
                table,
                tests,
                ["race", "repeat", "teammate", "trade", "other"],
            )
        compare(rows, meta, g, use, 128, "winner", split, winners, tests + [("joint", "direct")], ["win"])
        print(split, flush=True)
    frame = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "worldpath16.csv")
    for lead in [1, 32]:
        for split in folds:
            a = frame[
                (frame.lag == lead)
                & (frame.split == split)
                & (frame.endpoint == "race")
                & (frame.design == "cross_vs_pair")
            ]
            b = ref[
                (ref.lag == lead) & (ref.split == split) & (ref.endpoint == "race") & (ref.design == "swing_vs_cue")
            ]
            np.testing.assert_allclose(a.two.item(), b.one.item(), atol=1e-6)
    frame.to_csv(OUT / "worldoverlap16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
