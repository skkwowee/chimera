"""Serandite. Price each horizon using its own training margin.
All readings retain early round ends. Compare win forecasts across
horizons. The intermediate tasks have different labels so the raw
scores for these are descriptive only. Series intervals fix predictions.
"""

import numpy as np
import pandas as pd
from pectolitescore16 import development, e, estimate, g, m, read, sequence
from seranditenet16 import FILE, SPAN, bounds, outcomes


def forecast(z, p, h, cv):
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    first, dead = outcomes(z, h)
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    rates, mass, both, many = sequence(p, ally)
    assert rates[~z["live"]].max() < 1e-6
    cost = estimate(z, cv, delta)
    return (cost * mass).sum(1), np.c_[
        (first > 0),
        p[:, 1:11].sum(1),
        ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1),
        ((rates - dead) ** 2).sum(1) / z["live"].sum(1),
        ((mass - np.eye(11)[5 + delta]) ** 2).sum(1),
        (both - (dead[:, :5].any(1) & dead[:, 5:].any(1))) ** 2,
        (many - (dead.sum(1) >= 2)) ** 2,
    ]


def scopes(z):
    return dict(
        all=np.arange(len(z["r"])), first=e.first_crossing(z, np.ones(len(z["r"])), 0), after=np.flatnonzero(z["first"])
    )


def run():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    left = bounds(d, z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        direct = net[split + "_real"]
        pred = {"direct": direct}
        for h in SPAN:
            q, metrics = forecast(z, arms[split + "_" + str(h)], h, cv)
            pred[str(h)] = q
            for scope, i in scopes(z).items():
                rows.append(
                    dict(
                        panel="profile",
                        split=split,
                        scope=scope,
                        design=str(h),
                        n=len(i),
                        early=(left[i] < h).sum(),
                        **dict(
                            zip(
                                [
                                    "event",
                                    "expected",
                                    "first_loss",
                                    "death_loss",
                                    "margin_loss",
                                    "both_loss",
                                    "many_loss",
                                ],
                                metrics[i].mean(0),
                                strict=True,
                            )
                        ),
                    )
                )
        pred["mean"] = np.mean([pred[str(h)] for h in SPAN], 0)

        def loss(p, direct=direct):
            return np.c_[(p - z["win"]) ** 2, ((p + direct) / 2 - z["win"]) ** 2]

        for a in ("direct", "64"):
            for b, p in pred.items():
                if a == b or b == "direct":
                    continue
                for scope, i in scopes(z).items():
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "win",
                        split,
                        scope,
                        a + "_vs_" + b,
                        ["price", "blend"],
                        loss(pred[a])[i],
                        loss(p)[i],
                    )
        print(split, {k: loss(v).mean(0).round(6).tolist() for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "seranditescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run()
