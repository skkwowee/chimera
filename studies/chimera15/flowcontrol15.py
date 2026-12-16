"""Compare learned rival movement forecasts with current geometry and linear extrapolation."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from flowtrees15 import geometry as extended
from flowtrees15 import trees
from quietgate15 import gate
from rivalflow15 import targets
from swing15 import DEST, load_forecasts, partition, round_weights, weights
from transfer15 import partitions
from transitions15 import targets as link


def geometry(h):
    p = h[:, -1, :, :3]
    side = np.arange(10) // 5
    valid = (h[:, -1, None, :, 5] > 0) & (side[:, None] != side[None])

    def dist(z):
        return np.where(valid, np.linalg.norm(p[:, :, None] - z[:, None], axis=-1), 10000)

    before = dist(p)
    after = dist(p + 5 * (p - h[:, -3, :, :3]))
    near = before.min(-1)
    base = (near // 75).clip(max=27).astype(int)
    count = (before <= 750).sum(-1)
    shape = base * 6 + count
    incoming = np.where(valid & (before - after >= 400), after, 10000).min(-1)
    outgoing = np.where(before <= 750, after - before, 0).max(-1)
    return near, [
        base,
        shape,
        shape * 7 + np.digitize(incoming, [300, 500, 750, 1000, 1250, 1600]),
        shape * 7 + np.digitize(outgoing, [-100, 0, 100, 250, 400, 700]),
    ]


def estimate(keys, t, train, test, w):
    valid = t[train] >= 0
    row, col = np.nonzero(valid)
    z = train[row]
    wt = w[z] / valid.sum(1)[row]
    wt = wt / wt.mean()
    truth = t[z, col]
    prior = np.average(truth, weights=wt)
    out = []
    for key in keys:
        i = key[z, col]
        size = 1200
        hits = np.bincount(i, weights=wt * truth, minlength=size)
        mass = np.bincount(i, weights=wt, minlength=size)
        prior = (hits[key[test]] + 50 * prior) / (mass[key[test]] + 50)
        out.append(prior)
    return np.stack(out)


def main(transfer):
    from features14 import development

    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prefix = "rivalflowmaps" if transfer else "rivalflow"
    _, idx = link(d, h, r)
    lab = targets(h, idx)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    near, keys = geometry(h)
    x = extended(h)
    order = [3, 1, 4, 0, 2, 7, 9, 8, 5, 6]
    np.testing.assert_allclose(extended(h[:500, :, order]), x[:500, order])
    w = round_weights(d)
    splits = list(partitions(d, y)) if transfer else [(f, None, *partition(d, f)) for f in range(8)]
    a, b = np.triu_indices(10, 1)
    same = a // 5 == b // 5
    a, b = a[same], b[same]
    rows = []
    for k, name in enumerate(["inward", "fiveout"]):
        t = lab[:, :, k]
        pred = np.full((4, n, 10), np.nan)
        for fold, held, tr, te in splits:
            train = tr[y[tr] < 3]
            linked = idx[train]
            assert np.isin(linked[linked >= 0], partition(d, fold)[0]).all()
            if held is not None:
                assert not d.iloc[linked[linked >= 0]]["map"].eq(held).any()
            pred[:3, te] = estimate([keys[0], keys[1], keys[k + 2]], t, train, te, w)
            pred[3, te] = trees(x, t, train, te, w)
            print(name, fold, held, flush=True)
        assert np.isfinite(pred).all()
        model = np.load(DEST / f"{prefix}-aux-{name}.npy").mean(0)
        t = t[:n]
        valid = t >= 0
        diff = (t[:, a] != t[:, b]) & valid[:, a] & valid[:, b]
        close = abs(near[:n, a] - near[:n, b]) <= 100
        tests = [
            (key, q, model, "scene") for key, q in zip(["range", "density", "velocity", "trees"], pred, strict=True)
        ]
        blend = (pred[3] + model) / 2
        for key, q in [("trees", pred[3]), ("scene", model)]:
            tests.append((key, q, blend, "blend"))
        if k == 1:
            possible = near[:n] <= 750
            assert not (t[~possible] == 1).any()
            tests.extend([("scene", model, model * possible, "masked"), ("trees", pred[3], model * possible, "masked")])
        for key, q, alternative, recipe in tests:

            def add(metric, group, mask, v, u, key=key, name=name, recipe=recipe):
                sample = dev[mask]
                wt = weights(sample)
                delta = v - u if metric == "brier" else u - v
                rows.append(
                    dict(
                        target=name,
                        control=key,
                        recipe=recipe,
                        metric=metric,
                        group=group,
                        windows=mask.sum(),
                        reference=wt @ v,
                        score=wt @ u,
                        **interval(sample, wt, delta),
                    )
                )

            for group, mask in [("all", valid.any(1)), ("quiet", quiet & valid.any(1))]:
                add(
                    "brier",
                    group,
                    mask,
                    *[(((v[mask] - t[mask]) ** 2) * valid[mask]).sum(1) / valid[mask].sum(1) for v in (q, alternative)],
                )
            for group, keep in [("all", diff), ("similar", diff & close)]:
                mask = keep.any(1)
                if dev[mask].series.nunique() != 16:
                    continue
                hits = []
                for v in (q, alternative):
                    sign = np.sign((v[:, a] - v[:, b]) * (t[:, a] - t[:, b]))
                    hits.append((((sign + 1) / 2) * keep).sum(1)[mask] / keep.sum(1)[mask])
                add("assignment", group, mask, *hits)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_control.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
