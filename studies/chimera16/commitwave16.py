"""Forecast joint directional travel by all ten players, from each slot.

For each player estimate a five-second advance to the site indicated
at cutoff, with one logistic per side. Combine as independent trials
to forecast two or more T movers and any CT mover to this same site.
A second study models joint events directly. Every scored snapshot
is preplant, including absent or early-terminal endpoints. Death counts
as no surviving advance. Nonliving and geometrically impossible slots
are fixed to zero. Bootstrap entire series with held fits fixed.
"""

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression


def data():
    with np.load(OUT / "commitpath-local.npz") as f:
        g = dict(f)
    with np.load(OUT / "commitgrid-local.npz") as f:
        t = dict(f)
    np.testing.assert_array_equal(t["r"], g["r"])
    n = len(g["r"])
    q = np.arange(n)
    order = np.c_[t["site"], 1 - t["site"]]
    for k in ("route", "step", "align", "norm"):
        g[k] = g[k][q[:, None], order]
    g["confidence"] = t["confidence"]
    return g, t


def player(g, side):
    live = g["live"]
    i, j = np.where(live & (np.arange(10) // 5 == side))
    route = g["route"]
    p = g["peer"][i, j]
    reach = np.exp(-route / 1200) * live[:, None]
    counts = live.reshape(-1, 2, 5).sum(2)
    field = reach.reshape(len(live), 2, 2, 5).sum(3).reshape(len(live), -1)
    # Distance, both sites, all ranks and current state.
    z = route[i, :, j]
    s = slice(5 * side, 5 * side + 5)
    rank = ((route[i, 0, s] < z[:, :1]) & live[i, s]).sum(1)
    time = g["clock"][i] / 100
    base = np.c_[
        time,
        time**3,
        counts[i],
        field[i],
        g["confidence"][i],
        g["health"][i, j],
        g["gear"][i, j],
        z / 2000,
        np.exp(-z / 1200),
        rank,
        g["carrier"][i, j],
        g["carrier"][i].any(1),
        (z[:, 0] < 700),
        (z[:, 0] > 3200),
    ]
    step = g["step"]
    speed = g["stride"]
    cues = g["signals"]
    move = step[:, 0, -1] * live

    def motion(k):
        return np.c_[
            step[i, :, :, k].reshape(len(i), -1),
            speed[i, :, k],
            move[i, s].sum(1) - move[i, k],
            move[i, k] * np.exp(-z[:, 0] / 1200),
        ]

    action = np.c_[base, motion(j)]
    orient = g["align"][i, :, j]
    exists = g["norm"][i, :, j] > 0

    # Turns and displacement along the same path; keep other site as control.
    def heading(a, b):
        return np.c_[action, exists, orient[:, :, a], orient[:, :, b]]

    face = heading(0, 3)
    team = cues[:, 1, s].sum(1)
    forms = dict(
        state=base,
        motion=action,
        aim=face,
        wrong=heading(1, 3),
        lag=heading(2, 3),
        vector=heading(1, 4),
        team=np.c_[face, team[i]],
        full=np.c_[face, team[i], cues[i, 1, j]],
        peer=np.c_[face, team[i], cues[i, 1, p]],
    )
    return i, j, z[:, 0] >= 300, forms


def many(p):
    # P(K>=2), using a recurrence that is stable at both endpoints.
    none = np.ones(len(p))
    single = np.zeros(len(p))
    for v in p.T:
        single = single * (1 - v) + none * v
        none *= 1 - v
    return (1 - none - single).clip(0, 1)


def binary(a, y, b):
    reg = LogisticRegression(C=0.04, max_iter=50, tol=2e-6, solver="newton-cholesky").fit(a, y)
    assert reg.n_iter_.max() < 50
    return reg.predict_proba(b)[:, 1]


def fit(d, n, g, t, side, split, parts):
    i, j, room, forms = parts
    r = t["r"]
    y = t["aim"][i, j]
    assert not y[~room].any()
    use = (r >= n) == (split == "extra")
    preds = {k: np.zeros((len(r), 5)) for k in forms}
    seen = np.zeros(len(r), bool)
    for a, b in sets(d, n, r, split):
        assert not seen[b].any()
        seen[b] = True
        tr, te = a[i] & room, b[i] & room
        for k, z in forms.items():
            preds[k][i[te], j[te] % 5] = binary(z[tr], y[tr], z[te])
    np.testing.assert_array_equal(seen, use)
    return {k: v[use] for k, v in preds.items()}


def score(d, r, split, side, pred, aim, live, missing, rows):
    diff = setup(d, r)
    forms = {k: many(v) if side == 0 else 1 - (1 - v).prod(1) for k, v in pred.items()}
    group = aim.sum(1) >= (2 - side)
    assert not any(v[~live].any() for v in pred.values())
    size = live.sum(1)
    controls = [
        ("motion", "state"),
        ("aim", "motion"),
        ("aim", "wrong"),
        ("aim", "lag"),
        ("aim", "vector"),
        ("team", "aim"),
        ("full", "team"),
        ("full", "peer"),
        ("full", "motion"),
        ("full", "state"),
    ]
    for k, ctrl in controls:
        for level in ("player", "group"):
            if level == "player":
                loss = ((pred[k] - aim) ** 2).sum(1) / size
                ref = ((pred[ctrl] - aim) ** 2).sum(1) / size
                val = pred[k].sum(1) / size
                actual = aim.sum(1) / size
            else:
                val = forms[k]
                actual = group
                loss = (val - actual) ** 2
                ref = (forms[ctrl] - group) ** 2
            rows.append(
                dict(
                    split=split,
                    side=["T", "CT"][side],
                    level=level,
                    model=k,
                    ref=ctrl,
                    n=len(r),
                    slots=size.sum(),
                    forecast=val.mean(),
                    rate=actual.mean(),
                    brier=loss.mean(),
                    base=ref.mean(),
                    covered_gain=(ref - loss)[~missing].mean(),
                    **diff(ref - loss),
                )
            )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    rows = []
    for side in (0, 1):
        parts = player(g, side)
        for split in ("maps", "teams", "extra"):
            use = (t["r"] >= n) == (split == "extra")
            r = t["r"][use]
            s = slice(5 * side, 5 * side + 5)
            pred = fit(d, n, g, t, side, split, parts)
            score(d, r, split, side, pred, t["aim"][use, s], g["live"][use, s], t["missing"][use], rows)
            np.savez(OUT / f"commitwave-{side}-{split}-local.npz", r=r, **pred)
            print(side, split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitwave.csv", index=False)
    print(df.query("level=='group' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
