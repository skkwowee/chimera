"""Refit with wound-time features on exactly the same later candidate pairs."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixepisode16 import review
from crocoiteeuclaseaixshared16 import collect
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit


def experiment(bank, rows, rates, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te, variants=None):
    keys = list(zip(r, t, u, v, strict=True))
    if lag == 0:
        bank[k] = {}
        for key, row in zip(keys, x, strict=True):
            np.testing.assert_array_equal(bank[k].setdefault(key, row), row)
        return
    cache = {}
    collect(cache, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te)
    _, _, _, _, _, _, _, answer, now, mask, test, ix, h, target, event, _, order = cache[k][0]
    initial = np.stack([bank[k][keys[i]] for i in order])
    assert now.shape[1] == 8
    designs = dict(frozen=initial, current=now)
    for label, cols in dict(
        gaze=[7], motion=[3, 4, 5, 6], health=[1, 2], enemy_speed=[4], helper_speed=[5], closing=[6]
    ).items():
        z = initial.copy()
        z[:, cols] = now[:, cols]
        designs[label] = z
    pairs = [(tag, "frozen") for tag in designs if tag != "frozen"] + [("current", "motion"), ("current", "gaze")]
    if variants is not None:
        designs, pairs = variants(initial, now, pred["pose_features"], order)
    w = mask.astype(float)
    w *= 500 / w.sum(1, keepdims=True)
    positive = w * event
    positive *= 500 / positive.sum(1, keepdims=True)
    direct = {}
    ranks = {}
    for tag, z in designs.items():
        design = np.c_[np.ones(len(h)), z]
        coef = fit(design, target, h, w, True)
        raw = np.exp((design * coef[test]).sum(1))
        direct[tag] = raw / (1 + np.bincount(h, raw)[h])
        beta = fit(z, target, h, positive, False)
        score = np.exp((z * beta[test]).sum(1))
        ranks[tag] = score / np.bincount(h, score)[h]
    for mode in ["direct", "hybrid", "rankonly"]:
        vals = {}
        scores = {}
        for tag, p in direct.items():
            mass = np.bincount(h, direct["current"] if mode == "rankonly" else p)
            if mode != "direct":
                p = mass[h] * ranks[tag]
            np.testing.assert_allclose(np.bincount(h, p), mass)
            vals[tag] = np.c_[np.bincount(h, (p - target) ** 2) + (mass - event) ** 2, (mass - event) ** 2]
            scores[tag] = np.zeros(len(answer))
            scores[tag][order] = p
        compare(rows, d, r[ix], ix >= 0, lag, mode, k[:-1], vals, pairs, ["joint", "event"])
        scores["aim"] = scores["frozen"]
        clips = []
        review(clips, d, k, lag, r, t, u, v, first, lead, answer, scores)
        rates.extend(dict(mode=mode, **row) for row in clips if row["model"] != "aim" and row["fraction"] == 0.1)


if __name__ == "__main__":
    rows, rates = [], []
    main(partial(audit, detail=partial(detail, competition=partial(experiment, {}, rows, rates))))
    for name, data in [("freeze", rows), ("freezerates", rates)]:
        pd.DataFrame(data).rename(columns={"vs_aim": "vs_frozen"}).to_csv(
            OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f"
        )
