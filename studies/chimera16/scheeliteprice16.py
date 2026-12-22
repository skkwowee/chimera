"""Scheelite. Price preemptive damage and vulnerable losses above Arrival.

For each fold, partial out Coarse inputs from the net counts of lost
races, self wins, teammate wins, safe and late safe screens and
untraded falls. Distinct races can involve the same first hit.
Fit a small ridge regression on the residuals to adjust the
T forecast. Apply it using only preplant projections in held demos.
No held forecast is a training feature. Observed paths are retrospective.
Primary strict first preplant and postplant decisions, joint vs Arrival.
"""

import numpy as np
import pandas as pd
from danburitevalue16 import (
    OUT,
    SPLIT,
    danger,
    development,
    features,
    intercept,
    lanes,
    prepare,
    probe,
    saved,
    scale,
    stats,
    targets,
    update,
)
from scheelitescore16 import FILE, read
from sinhalitevalue16 import run


def setup():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    reg, here, _, _, p, post = prepared
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    aim = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], aim, aim * p["first"][:, None]]
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["u"], u[~post])

    def gap(a):
        block = (a[..., :6] * b["eligible"][..., None]).reshape(-1, 2, 5, 6).sum(2)
        full = np.zeros((len(u), 6))
        full[~post] = block[:, 0] - block[:, 1]
        return full

    keys6 = [0, 1, 2, 3, 4, 8]
    truth = gap(b["y"][..., keys6].astype(float))

    def panel(s):
        q = read(b["u"], s, "clock")
        variants = dict(
            joint=gap(q[..., keys6]),
            direct=gap(q[..., 10:16]),
            still=gap(read(b["u"], s, "still")[..., keys6]),
            alone=gap(read(b["u"], s, "alone")[..., keys6]),
            seen=truth,
        )
        keys = ("coarse", "spread", "last", "pocket", "pair") if s != "strict" else ("coarse",)
        anchor = run(z, d, u, s, prepared, paths, plant, other, dict.fromkeys(keys, coarse), {})[0]["arrival"]
        out = dict(arrival=anchor)
        for train, test in zip(*z[s], strict=True):
            fitset, held = train[u], test[u]
            legal = np.isin(demos, np.unique(demos[r[fitset]]))
            assert not legal[r[held]].any()
            prior = update(reg, here, legal, y, 100)
            t = fitset & ~post
            v = held & ~post
            x = intercept(scale(np.c_[base, coarse, prior], t))
            regular = np.eye(x.shape[1]) * 125
            regular[0, 0] = 0
            block = np.c_[truth, target]
            coef = np.linalg.solve(x[t].T @ x[t] + regular, x[t].T @ block[t])
            err = block[t] - x[t] @ coef
            expected = x[v] @ coef[:, :6]
            for label, cols in [("", [0, 1, 2, 3, 4, 5]), ("_loss", [0]), ("_safe", [2, 3, 4]), ("_fatal", [5])]:
                design = err[:, cols]
                slopes = np.linalg.solve(design.T @ design + np.eye(len(cols)) * 75, design.T @ err[:, 6])
                for k, a in variants.items():
                    adjust = (a[v][:, cols] - expected[:, cols]) @ slopes
                    out.setdefault(k + label, anchor.copy())[v] = (anchor[v] + adjust).clip(0, 1)
        if s == "strict":
            ix = p["first"]
            np.testing.assert_allclose(((anchor[ix] - target[ix]) ** 2).mean(), 0.179949922, atol=1.0e-8)
        return out

    return fr, p["first"], target, panel


def main():
    fr, first, y, panel = setup()
    rows = []
    for s in SPLIT:
        out = panel(s)
        print(s, flush=True)
        for label, ix in dict(first=first, all=np.ones(len(y), bool)).items():
            for k, a in out.items():
                if k == "arrival":
                    continue
                score = (a[ix] - y[ix]) ** 2
                base = (out["arrival"][ix] - y[ix]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=label,
                        model=k,
                        n=ix.sum(),
                        score=score.mean(),
                        base=base.mean(),
                        gain=(base - score).mean(),
                        **stats(fr[ix], base - score),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scheeliteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
