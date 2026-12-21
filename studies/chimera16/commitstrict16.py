"""Ablate heading against the local waypoint with strict event/team/map refits.

Every development series is evaluated against other teams and tournaments
on other maps. All comparisons use the same cutoff target and current
movement, except the explicit static and motion-only baselines. Heading
is a proxy for which way a player looks, not their actual field of view.
All windows enter. Holdout uncertainty resamples whole events, given
fitted predictions. Positive gain means lower four-outcome Brier.
"""

import numpy as np
import pandas as pd
from commitjoint16 import branch, data, decode, labels, summarize
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from order16 import weights


def compare(frame, v, w):
    out = {}
    for key in ("series", "event", "map"):
        group = pd.factorize(frame[key])[0]
        mass = np.bincount(group, w)
        effect = np.bincount(group, w * v)
        n = len(mass)
        out[key + "_n"] = n
        out[key + "_up"] = (effect > 0).sum()
        out[key + "_omit_min"] = ((effect.sum() - effect) / (1 - mass)).min()
        if key != "map":
            counts = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)
            out[key + "_low"], out[key + "_high"] = np.quantile((counts @ effect) / (counts @ mass), [0.025, 0.975])
    return out


def run(d, n, g, t):
    forms, possible = summarize(g)
    m = forms["motion"]
    # Last four columns of the orientation block before heading count
    # and heading x speed are peak and total along-path velocity.
    a = forms["aim"]
    np.testing.assert_array_equal(a[:, -8:-4], forms["wrong"][:, -8:-4])
    forms["velocity"] = np.c_[m, a[:, -8:-4]]
    # The code below explicitly slices by motion width to avoid any
    # dependence on the number of features in the preceding block.
    assert a.shape[1] - m.shape[1] == 16
    forms["look"] = np.c_[m, a[:, m.shape[1] : -8], a[:, -4:]]
    y = labels(t)
    r = t["r"]
    raw = {k: np.zeros((len(r), 4)) for k in forms}
    seen = np.zeros(len(r), bool)
    for i, (train, test) in enumerate(partners(d, r, n, "both", True)):
        assert not seen[test].any()
        seen[test] = True
        for k, x in forms.items():
            raw[k][test] = branch(x, y, train, test, possible)[0]
        if i % 15 == 0:
            print(i, seen.sum(), flush=True)
    assert seen.all()
    for q in raw.values():
        np.testing.assert_allclose(q.sum(1), 1)
    np.savez(OUT / "commitstrict-local.npz", r=r, **raw)
    return raw


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    raw = run(d, n, g, t)
    truth = np.eye(4)[labels(t) @ np.array([1, 2])]
    rows = []
    slow = (g["stride"][:, -2:].sum((1, 2)) * 125 / g["live"].sum(1)) < 95
    masks = dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        covered=~t["missing"],
        slow=slow,
        fast=~slow,
        full_roster=g["live"].all(1),
        late=g["clock"] >= 70,
    )
    controls = [
        ("full", "state"),
        ("full", "motion"),
        ("full", "aim"),
        ("aim", "wrong"),
        ("aim", "lag"),
        ("aim", "velocity"),
        ("aim", "look"),
        ("velocity", "motion"),
        ("look", "motion"),
    ]
    for scope, mask in masks.items():
        frame = d.iloc[r[mask]]
        w = weights(frame)
        for k, ref in controls:
            for j, task in enumerate(["push", "respond", "joint"]):
                if j < 2 and scope != "all":
                    continue

                def loss(p, j=j, mask=mask):
                    z = p[mask] - truth[mask]
                    return decode(z)[:, j] ** 2 if j < 2 else (z**2).sum(1)

                v, u = loss(raw[k]), loss(raw[ref])
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(frame),
                        brier=w @ v,
                        base=w @ u,
                        gain=w @ (u - v),
                        **compare(frame, u - v, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitstrict.csv", index=False)
    print(df.query("scope=='all' and task=='joint'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
