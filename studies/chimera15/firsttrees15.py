"""Separate timing, side, and individual identity of the next observed roster change."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstout15 import labels
from partnerpath15 import geometry
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def design(d, h, r, i, a):
    now = h[:, -1]
    live = now[:, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    fields = [a // 5, d.seconds.to_numpy()[i], now[i, a, 5], now[i, a, 6], now[i, a, 13], count[i, 0], count[i, 1]]
    for j in (-3, -9):
        fields.extend(
            [
                np.linalg.norm(now[i, a, :3] - h[i, j, a, :3], axis=1),
                h[i, j, a, 5] - now[i, a, 5],
                abs((now[i, a, 3] - h[i, j, a, 3] + 180) % 360 - 180),
            ]
        )
    cuts = {"state": len(fields)}
    xyz = h[:, [-1, -3, -9], :, :3]
    direct = np.linalg.norm(xyz[:, :, :, None] - xyz[:, :, None, :], axis=-1)
    same = (np.arange(10) // 5)[None] == (a // 5)[:, None]
    for name, gap in (("direct", direct), ("route", geometry(d, h, r))):
        for team in (same, ~same):
            valid = live[i] & team & (np.arange(10)[None] != a[:, None])
            values = np.where(valid[:, None], gap[i, :, a], 10000)
            best = values[:, 0].argmin(1)
            dist = values[np.arange(len(i)), :, best]
            fields.extend(
                [dist[:, 0], dist[:, 1] - dist[:, 0], dist[:, 2] - dist[:, 0], np.exp(-values[:, 0] / 650).sum(1)]
            )
        cuts[name] = len(fields)
    return np.column_stack(fields).astype(np.float32), cuts


def fit(d, h, r, t, n, prev, ablate=False):
    live = h[:, -1, :, 5] > 0
    known = t.sum(1) > 0
    i, a = np.nonzero(live)
    x, cuts = design(d, h, r, i, a)
    assert np.isfinite(x).all()
    if ablate:
        assert cuts == {"state": 13, "direct": 21, "route": 29}
        cuts = {
            "present": [*range(21), 21, 24, 25, 28],
            "mate": [*range(25)],
            "rival": [*range(21), 25, 26, 27, 28],
            "minimum": [*range(21), 25],
        }
    else:
        cuts = {k: slice(end) for k, end in cuts.items()}
    w = round_weights(d)
    forward = np.full(len(d), -1)
    forward[prev[prev >= 0]] = np.flatnonzero(prev >= 0)

    def model(z, y, wt, test):
        est = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=65,
            max_leaf_nodes=12,
            min_samples_leaf=100,
            early_stopping=False,
            l2_regularization=3,
            random_state=15,
        )
        est.fit(z, y, sample_weight=wt / wt.mean())
        return est.predict(test)

    for suffix in ("", "maps"):
        pred = {key: np.zeros((n, 11)) for key in cuts}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[known[tr] & ~same[tr]]
                test = te[same[te]] if name else te
                assert np.isin(forward[forward[train]], tr[~same[tr]]).all()
                rows = np.flatnonzero(np.isin(i, train))
                ix = np.flatnonzero(np.isin(i, test))
                wt = w[i[rows]] / live[i[rows]].sum(1)
                for key, end in cuts.items():
                    v = pred[key]
                    v[i[ix], a[ix]] = model(x[rows][:, end], t[i[rows], a[rows]], wt, x[ix][:, end])
                    total = v[test, :10].sum(1)
                    v[test, 10] = (1 - total).clip(min=0)
                print(suffix or "teams", f, name, flush=True)
        for key, v in pred.items():
            v /= v.sum(1, keepdims=True).clip(min=1e-9)
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
            np.save(DEST / f"firstout{suffix}-local-{key}tree.npy", v)


def score(dev, h, groups, t, neural=False, ablate=False, custom=None, report=None):
    live = h[: len(dev), -1, :, 5] > 0
    known = t.sum(1) > 0
    event = known & (t[:, 10] == 0)
    side = t[:, :10].reshape(-1, 2, 5).sum(2)
    rows = []
    for suffix in ("", "maps"):
        if custom is not None:
            assert report and not (neural or ablate)
            pred, comparisons = custom(suffix)
        else:
            keys = ["statetree", "directtree", "routetree"]
            comparisons = [("statetree", "directtree"), ("directtree", "routetree"), ("statetree", "routetree")]
            if ablate:
                keys += ["presenttree", "matetree", "rivaltree", "minimumtree"]
                comparisons = [(k, "routetree") for k in keys[3:]] + [("directtree", k) for k in keys[3:]]
            if neural:
                keys += ["moving", "direct", "side"]
                comparisons = [("side", "moving"), ("direct", "moving"), ("routetree", "moving")]
            pred = {k: np.load(DEST / f"firstout{suffix}-local-{k}.npy").astype(float) for k in keys}
        for p in pred.values():
            np.testing.assert_allclose(p[known].sum(1), 1, atol=1e-6)
            assert (p[:, :10][~live] == 0).all()
        for task in ("joint", "event", "which_side", "identity", "within"):
            loss = {}
            for key, v in pred.items():
                q = v[:, :10]
                if task == "joint":
                    error = ((t - v) ** 2).sum(1)
                elif task == "event":
                    error = (t[:, 10] - v[:, 10]) ** 2
                elif task == "which_side":
                    error = (q[:, :5].sum(1) / q.sum(1).clip(min=1e-10) - side[:, 0]) ** 2
                elif task == "identity":
                    error = ((q / q.sum(1, keepdims=True).clip(min=1e-10) - t[:, :10]) ** 2).sum(1)
                else:
                    q = q.reshape(-1, 2, 5)
                    prob = q / q.sum(2, keepdims=True).clip(min=1e-10)
                    conditional = t[:, :10].reshape(-1, 2, 5) / side[:, :, None].clip(min=1e-10)
                    error = (((prob - conditional) ** 2).sum(2) * side).sum(1)
                loss[key] = error
            valid = known if task in ("joint", "event") else event
            for group, mask in (("all", valid), ("quiet", valid & groups["quiet"][: len(dev)])):
                frame = dev[mask]
                w = weights(frame)
                for ctrl, key in comparisons:
                    old, new = loss[ctrl][mask], loss[key][mask]
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            task=task,
                            group=group,
                            control=ctrl,
                            recipe=key,
                            windows=len(frame),
                            events=event[mask].sum(),
                            ties=((t[mask, :10] > 0).sum(1) > 1).sum(),
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(
        DEST / (report or ("firstablate.csv" if ablate else "firstout.csv" if neural else "firsttrees.csv")),
        index=False,
    )
    print(table.query("group=='quiet' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    from features14 import development

    dev, _, _ = load_forecasts()
    d, h, r, _ = development()
    prev, groups = windows(d, h)
    t, _ = labels(h, prev)
    if "--fit" in sys.argv:
        fit(d, h, r, t, len(dev), prev, "--ablate" in sys.argv)
    score(dev, h, groups, t[: len(dev)], "--neural" in sys.argv, "--ablate" in sys.argv)
