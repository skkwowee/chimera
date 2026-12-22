"""Tourmalinite. Predict reinforcement from outside 850 route units.

Restrict to live non-duel slots currently outside the cutoff at
the higher T pressure site. Learn entry at +96 using current proximity,
motion over the preceding half-second and estimated contact. Rotate
only approach speeds among living teammates. Score the same eligible
actors as the ten-player network, compare first alerts at 30 percent
and a matched set at the same number of first calls as the network.
The latter ranks by highest confidence per round at any clock, so it
is a retrospective comparison only. Development spectator use.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinevalue16 import logistic, scale
from ilmeniteten16 import indices
from scipy.special import expit
from tourmaliniteprice16 import OUT, SPLITS, actors, bank, bootstrap, development, path, read


def forecasts(z, splits):
    live = z["ten_live"]
    slot = np.arange(10)[None, :]
    reach = z["access"][:, :, :, 0]
    now = reach[:, 2, :, 0]
    i, j = np.where(live & (slot != z["v"][:, None]) & (slot != z["ten_k"][:, None]) & (now < np.exp(-1)))

    y = z["go"][i, j, 3].astype("f")
    t = reach[i, :, j]
    m = t[:, 2, 0]
    close = t[:, 2, 1]
    x = z["32_ten_x"][i, -1, j]
    side = j < 5
    counts = z["32_ten_events"][i, j].sum(2)
    cue = z["32_ten_sound"][i, j].any((2, 3))
    screen = z["32_ten_view"][i, j, :, 0].any(1)
    base = np.c_[
        m,
        close,
        m * m,
        close * close,
        (m - 0.25).clip(0),
        m * side,
        side,
        x[:, 5:10],
        x[:, 14] > 0,
        z["32_public"][i],
        counts,
        cue,
        screen,
    ]

    def design(t):
        a = t[:, 2] - t[:, 0]
        b = t[:, 2] - t[:, 1]
        return np.c_[base, a, b, np.abs(a), np.abs(b), a * m[:, None], b * m[:, None]]

    peer = reach[i, :, indices(live)[i, j]]
    data = dict(still=base, move=design(t), shift=design(peer))
    for s in splits:
        p = {"network": actors(read(z, path(s, "route")))[i, j, 15]}
        for k, v in data.items():
            q = np.zeros(len(i))
            for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
                f, g = tr[i], te[i]
                u = scale(v, f)(v)
                q[g] = expit(u[g] @ logistic(u[f], y[f]))
            p[k] = q
        yield s, i, j, p


def main():
    z = bank()
    d = development()[0]
    rows = []
    for s, i, j, p in forecasts(z, SPLITS):
        r = z["r"][i]
        tick = z["tick"][i]
        y = z["go"][i, j, 3].astype("f")
        stats = bootstrap(d, r)
        for k, q in p.items():
            a = (y - q) ** 2
            b = (y - p["move"]) ** 2
            rows.append(
                dict(
                    test="brier", split=s, model="move", ref=k, n=len(y), base=a.mean(), score=b.mean(), **stats(a - b)
                )
            )
        n = len(first(r, tick, p["network"], p["network"] >= 0.30))
        for k, q in p.items():
            ids = first(r, tick, q, q >= 0.30)
            top = first(r, np.zeros_like(r), q, np.ones(len(q), bool))
            for test, idx in [("first", ids), ("best", top[np.argsort(-q[top])[:n]])]:
                lead = (z["arrival"][i[idx], :, j[idx], 0] >= np.exp(-1)).argmax(1)
                rows.append(
                    dict(
                        test=test,
                        split=s,
                        model=k,
                        n=len(idx),
                        ref="calibration",
                        actual=y[idx].sum(),
                        base=q[idx].mean(),
                        score=y[idx].mean(),
                        second=((lead >= 1) & (y[idx] > 0)).sum(),
                        **bootstrap(d, r[idx])(y[idx] - q[idx]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tourmaliniteentry.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
