"""Distill cross-fitted later state values without exposing later frames to the scorer."""

import sys

import numpy as np
import pandas as pd
from history16 import development, folds, main, make_blocks, windows
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# isort: split
from swing15 import round_weights

MODES = ("person", "rotate", "team", "state", "now", "five", "twenty")


def future(prev):
    nxt = np.full(len(prev), -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    assert (nxt[prev[prev >= 0]] == np.flatnonzero(prev >= 0)).all()
    idx = np.arange(len(prev))
    outcomes = {0: idx}
    for j in (5, 10, 15, 20):
        idx = np.where(idx >= 0, nxt[idx], -1)
        outcomes[j] = idx
    return outcomes


def targets(d, x, links, tr, te):
    y = d.win.to_numpy()
    teacher = np.full(len(d), np.nan)
    groups = pd.factorize(d.series.iloc[tr], sort=True)[0] % 4
    for k in range(4):
        train, hold = tr[groups != k], tr[groups == k]
        assert not set(d.series.iloc[train]) & set(d.series.iloc[hold])
        scaler = StandardScaler().fit(x[train])
        clf = LogisticRegression(C=0.02, max_iter=500)
        clf.fit(scaler.transform(x[train]), y[train], sample_weight=round_weights(d.iloc[train]))
        teacher[hold] = clf.predict_proba(scaler.transform(x[hold]))[:, 1]
    assert np.isnan(teacher[te]).all()
    values = {}
    for sec in [0, 5, 10, 20]:
        later = links[sec][tr]
        has = later >= 0
        ix = later[has]
        assert np.isin(ix, tr).all()
        np.testing.assert_array_equal(y[tr[has]], y[ix])
        np.testing.assert_array_equal(d.seconds.to_numpy()[ix] - d.seconds.to_numpy()[tr[has]], sec)
        v = np.full(len(y), np.nan)
        v[tr] = y[tr]
        v[tr[has]] = 0.3 * y[tr[has]] + 0.7 * teacher[ix]
        assert np.isfinite(v[tr]).all() and np.isnan(v[te]).all()
        values[sec] = v.astype(np.float32)
    for mode, horizon in [("matched", 0), ("halfway", 5)]:
        v = values[10].copy()
        available = tr[links[10][tr] >= 0]
        v[available] = values[horizon][available]
        values[mode] = v
    return values


def run(test, maps, matched=False):
    d, h, r, _ = development()
    prev, _ = windows(d, h)
    links = future(prev)
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks["state"][:, :16], blocks["phase"][:, :10], blocks["economy"], blocks["route"]])
    cache = {}

    def teacher(f, name, tr, te, mode):
        key = f, name
        if key not in cache:
            cache[key] = targets(d, x, links, tr, te)
        if mode in ("matched", "halfway"):
            return cache[key][mode]
        return cache[key][{"now": 0, "five": 5, "twenty": 20}.get(mode, 10)]

    if test:
        f, name, tr, te = next(folds(d, maps))
        t = teacher(f, name, tr, te, "person")
        assert np.array_equal(t[tr], teacher(f, name, tr, te, "state")[tr])
        assert np.isnan(t[te]).all()
        assert (links[10][tr] < 0).any()
        print("Verified cross-fitting and endpoint preservation")
    if matched:
        main(test, maps, "mask", teacher, ("matched", "halfway"))
    else:
        main(test, maps, "value", teacher, MODES)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "--matched" in sys.argv)
