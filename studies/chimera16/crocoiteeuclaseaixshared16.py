"""Share conditional rankings across issue times, with fixed event probabilities."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixepisode16 import episodes, review
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit


def collect(cache, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te):
    groups = episodes(r, t, u, v)
    order = np.concatenate(groups)
    ix = np.array([a[0] for a in groups])
    count = np.array(list(map(len, groups)))
    h = np.repeat(np.arange(len(groups)), count)
    assert (te[ix[h]] == te[order]).all()
    answer = np.zeros_like(y)
    for a in groups:
        if y[a].any():
            chosen = a[np.argmin(np.where(y[a], lead[a], 9999))]
            answer[chosen] = True
    target = answer[order]
    event = np.bincount(h, target)
    assert event.max() == 1
    signature = [(r[a[0]], t[a[0]], tuple(zip(u[a], v[a], strict=True))) for a in groups]
    cache.setdefault(k, []).append(
        (lag, r, t, u, v, first, lead, answer, x[order], tr[:, ix], te[order], ix, h, target, event, signature, order)
    )


def run(d, k, parts, rows, alerts):
    common = set.intersection(*(set(part[-2]) for part in parts))
    x = np.concatenate([p[8] for p in parts])
    y = np.concatenate([p[13] for p in parts])
    event = np.concatenate([p[14] for p in parts])
    rr = np.concatenate([p[1][p[11]] for p in parts])
    tr = np.concatenate([p[9] for p in parts], axis=1)
    length = np.concatenate([np.bincount(p[12]) for p in parts])
    index = np.repeat(np.arange(len(rr)), length)
    test = np.concatenate([p[10] for p in parts])
    assert not tr[test, index].any()
    for rnd in np.unique(rr):
        assert np.unique(test[rr[index] == rnd]).size == 1

    def train(balance):
        w = tr * event
        if balance:
            w = w / np.bincount(rr, event)[rr].clip(1)
        w *= 500 / w.sum(1, keepdims=True)
        return fit(x, y, index, w, False)

    shared = train(True)
    unweighted = train(False)
    for lag, r, t, u, v, first, lead, answer, z, mask, te, ix, h, target, positive, signature, order in parts:
        design = np.c_[np.ones(len(h)), z]
        w = mask.astype(float)
        w *= 500 / w.sum(1, keepdims=True)
        coef = fit(design, target, h, w, True)
        raw = np.exp((design * coef[te]).sum(1))
        race = raw / (1 + np.bincount(h, raw)[h])
        mass = np.bincount(h, race)
        w *= positive
        w *= 500 / w.sum(1, keepdims=True)
        local = fit(z, target, h, w, False)
        vals = {}
        ranked = {}
        for tag, beta in dict(race=None, local=local, shared=shared, equal=unweighted).items():
            if beta is None:
                p = race
            else:
                score = np.exp((z * beta[te]).sum(1))
                p = mass[h] * score / np.bincount(h, score)[h]
            np.testing.assert_allclose(np.bincount(h, p), mass)
            vals[tag] = np.c_[np.bincount(h, (p - target) ** 2) + (mass - positive) ** 2]
            ranked[tag] = np.zeros(len(answer))
            ranked[tag][order] = p
        matched = np.array([sig in common for sig in signature])
        print(k, lag, matched.sum(), positive[matched].sum(), flush=True)
        for scope, take in dict(all=ix >= 0, first=first[ix], matched=matched).items():
            compare(
                rows,
                d,
                r[ix],
                take,
                lag,
                scope,
                k[:-1],
                vals,
                [("shared", "race"), ("shared", "local"), ("shared", "equal"), ("equal", "race")],
                ["joint"],
            )
        ranked["aim"] = ranked["race"]
        review(alerts, d, k, lag, r, t, u, v, first, lead, answer, ranked)


def gather(cache, d, *args):
    cache["data"] = d
    collect(cache, d, *args)


if __name__ == "__main__":
    cache = {}
    main(partial(audit, detail=partial(detail, competition=partial(gather, cache))))
    d = cache.pop("data")
    rows = []
    alerts = []
    for k, parts in cache.items():
        run(d, k, parts, rows, alerts)
    for name, records in [("shared", rows), ("sharedrates", alerts)]:
        df = pd.DataFrame(records)
        if name == "sharedrates":
            df = df[df.model != "aim"].rename(columns={"vs_aim": "vs_race"})
        df.to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
