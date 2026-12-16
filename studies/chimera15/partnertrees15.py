"""Compare nearest-player forecasts with proximity ranks and joint motion controls."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def build(h, r, d, eligible, later):
    i, s, a, b = np.nonzero(eligible & (later[..., None] >= 0))
    xyz = h[:, -1, :, :3]
    gap = xyz[i, a] - xyz[i, b]
    key = (i * 2 + s) * 10 + a

    def compare(dist):
        best = np.full(len(d) * 20, np.inf)
        np.minimum.at(best, key, dist)
        second = np.full(len(d) * 20, np.inf)
        np.minimum.at(second, key, np.where(dist == best[key], np.inf, dist))
        return [dist, dist - best[key], np.where(best[key] == dist, second[key] - dist, 0).clip(max=5000)]

    dist = np.linalg.norm(gap, axis=-1)
    x = [s, a // 5, eligible[i, s, a].sum(-1), *compare(dist)]
    cuts = {"distance": len(x)}
    for span in (1, 4):
        va = (xyz[i, a] - h[i, -1 - span * 2, a, :3]) / span
        vb = (xyz[i, b] - h[i, -1 - span * 2, b, :3]) / span
        rel = va - vb
        x.extend([np.linalg.norm(v, axis=-1) for v in (va, vb, rel)])
        for seconds in (1, 5):
            x.extend(compare(np.linalg.norm(gap + seconds * rel, axis=-1)))
    cuts["motion"] = len(x)
    for player, sign in [(a, -1), (b, 1)]:
        angle = np.deg2rad(h[i, -1, player, 3])
        facing = sign * (np.cos(angle) * gap[:, 0] + np.sin(angle) * gap[:, 1]) / dist.clip(min=1)
        x.extend([facing, h[i, -1, player, 5], r[i, -1, player, 2]])
    x.extend([d.seconds.to_numpy()[i], h[i, -1, a, 13]])
    cuts["context"] = len(x)
    return (i, s, a, b), np.column_stack(x).astype(np.float32), cuts


def fit(d, h, r, prev, eligible, later, n, prefix="partner", builder=build):
    (i, s, a, b), x, cuts = builder(h, r, d, eligible, later)
    assert np.isfinite(x).all()
    truth = b == later[i, s, a]
    w = round_weights(d)[i] / np.bincount(i)[i]
    forward = np.full(len(d), -1)
    forward[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    for suffix in ("", "maps"):
        pred = {key: np.zeros((n, 2, 10, 10), np.float32) for key in cuts}
        for fold in range(8):
            tr, te = partition(d, fold)
            for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[~same[tr]]
                trainrows = np.flatnonzero(np.isin(i, train))
                sample = np.random.default_rng(700 + fold).choice(trainrows, min(len(trainrows), 110000), replace=False)
                assert np.isin(forward[i[sample]], train).all()
                test = np.flatnonzero(np.isin(i, te[same[te]] if name else te))
                ix = (i[test], s[test], a[test], b[test])
                for key, end in cuts.items():
                    model = HistGradientBoostingClassifier(
                        max_iter=55,
                        max_leaf_nodes=15,
                        min_samples_leaf=120,
                        early_stopping=False,
                        l2_regularization=3,
                        random_state=15,
                    )
                    model.fit(x[sample, :end], truth[sample], sample_weight=w[sample] / w[sample].mean())
                    pred[key][ix] = model.predict_proba(x[test, :end])[:, 1]
                print(suffix or "teams", fold, name, flush=True)
        for key, p in pred.items():
            total = p.sum(-1)
            np.testing.assert_array_equal(total > 0, later[:n] >= 0)
            p /= total.clip(min=1e-8)[..., None]
            np.save(DEST / f"{prefix}{suffix}-local-{key}.npy", p)


def score(dev, h, prev, groups, eligible, now, later, neural):
    rows = []
    n = len(dev)
    same = np.zeros(n, bool)
    j = np.flatnonzero(prev[:n] >= 0)
    same[prev[j]] = groups["stable"][j]
    for suffix in ("", "maps"):
        models = ["distance", "motion", "context"]
        comparisons = [("distance", "motion"), ("motion", "context")]
        if neural:
            models += ["static", "current", "moving"]
            comparisons += [(k, "moving") for k in ("distance", "context", "static", "current")]
        pred = {k: np.load(DEST / f"partner{suffix}-local-{k}.npy") for k in models}
        for side, label in enumerate(("team", "opponents")):
            t = later[:n, side]
            valid = t >= 0
            truth = np.eye(10)[t.clip(min=0)]
            loss = {}
            hits = {}
            for k, p in pred.items():
                q = p[:, side]
                np.testing.assert_allclose(q[valid].sum(-1), 1, atol=1e-6)
                assert np.all(q[valid][~eligible[:n, side][valid]] == 0)
                loss[k] = ((q - truth) ** 2).sum(-1)
                hits[k] = q.argmax(-1) == t
            switch = t != now[:n, side]
            for group, mask in dict(
                all=valid,
                quiet=valid & groups["quiet"][:n, None],
                stable=valid & same[:, None],
                changed_partner=valid & same[:, None] & switch,
            ).items():
                count = mask.sum(1)
                ix = count > 0
                frame = dev[ix]
                w = weights(frame)

                def reduce(v, mask=mask, ix=ix, count=count):
                    return (v * mask).sum(1)[ix] / count[ix]

                for ctrl, key in comparisons:
                    old, new = reduce(loss[ctrl]), reduce(loss[key])
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            side=label,
                            group=group,
                            control=ctrl,
                            recipe=key,
                            windows=ix.sum(),
                            players=count.sum(),
                            persistence=w @ reduce(~switch),
                            baseline_hit=w @ reduce(hits[ctrl]),
                            hit=w @ reduce(hits[key]),
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / ("partner.csv" if neural else "partnertrees.csv"), index=False)
    print(table.query('group=="stable"').round(5).to_string(index=False))


if __name__ == "__main__":
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    eligible, now, later = targets(h, prev)
    neural = "--score" in sys.argv
    if not neural:
        fit(d, h, r, prev, eligible, later, len(dev))
    score(dev, h, prev, groups, eligible, now, later, neural)
