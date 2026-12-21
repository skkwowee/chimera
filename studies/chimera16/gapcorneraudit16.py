"""Development sensitivity to window frequency, risk set and directional information.

Compare direct vs marginalizing a hypothetical loss from either side.
Hold trained values fixed when using old probabilities of which side dies
or a fair split. Use current live players only. Two uncertainty measures
share the same series resamples. No training and no future-based eligibility.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def audit(d, h, t, idx, split):
    with np.load(OUT / f"gapcornerval-{split}-local.npz") as z, np.load(OUT / f"gapcornercheck-{split}-local.npz") as s:
        np.testing.assert_array_equal(z["r"], idx)
        np.testing.assert_array_equal(s["r"], idx)
        vs = z["values"]
        pred = {
            key: s[key]
            for key in [
                "simple",
                "compact_actual",
                "compact_neutral",
                "full_actual",
                "full_same_side",
                "full_neutral",
                "both_actual",
                "direct",
            ]
        }
    live = h[idx, -1, :, 5] > 0
    live[np.arange(len(idx)), t["victim"][idx]] = False
    count = live.reshape(-1, 2, 5).sum(2)
    active = count.min(1) > 0
    mean = (vs[:, 1:] * live).reshape(-1, 2, 5).sum(2) / count.clip(min=1)
    side = t["killer"][idx] // 5
    with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        for k in ["history", "walls"]:
            q = z[k]
            # If a teammate of the opening shooter kills, the opposing
            # side loses the player. Otherwise the opener's side loses one.
            victim = np.where(side == 0, q[:, 3:].sum(1), q[:, 1:3].sum(1))
            pred[k] = q[:, 0] * vs[:, 0] + victim * mean[:, 0] + (1 - q[:, 0] - victim) * mean[:, 1]
    with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        e, b = z["e"], z["b"]
        p = aggregate(idx, e, b, z["cues"], 10)
        np.testing.assert_allclose((p * vs).sum(1), pred["full_actual"])
        np.testing.assert_allclose(
            (p[:, 1:].reshape(-1, 2, 5).sum(2) * mean).sum(1) + p[:, 0] * vs[:, 0], pred["full_same_side"]
        )
        assert (p[~active, 0] == 1).all()
    y = d.win.to_numpy()[idx]
    g = pd.factorize(d.series.iloc[idx])[0]
    m = g.max() + 1
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
    rd = d.iloc[idx].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    tick = d.seconds.to_numpy()[idx] * 64 + t["first_tick"][idx]
    first = np.full(rd.max() + 1, np.inf)
    np.minimum.at(first, rd, tick)
    assert (first[rd] == tick).sum() == len(first)
    records = []
    for scope, wt in dict(
        windows=np.ones(len(y)),
        rounds=1 / np.bincount(rd)[rd],
        first=first[rd] == tick,
        active=active,
        even=active & (count[:, 0] == count[:, 1]),
        clutch=active & (count.min(1) == 1),
    ).items():
        denom = w @ np.bincount(g, wt, minlength=m)
        assert (denom > 0).all()
        for key, ref in [
            ("full_actual", "direct"),
            ("compact_actual", "simple"),
            ("both_actual", "simple"),
            ("full_same_side", "history"),
            ("full_same_side", "walls"),
            ("full_actual", "full_same_side"),
            ("full_actual", "full_neutral"),
            ("compact_actual", "compact_neutral"),
        ]:
            a, b = pred[key], pred[ref]
            loss = (a - y) ** 2
            net = (b - y) ** 2 - loss
            nll = y * np.log(a / b) + (1 - y) * np.log((1 - a) / (1 - b))
            total = np.bincount(g, net * wt, minlength=m)
            low, high = np.quantile(w @ total / denom, [0.025, 0.975])
            records.append(
                dict(
                    split=split,
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=(wt > 0).sum(),
                    weight=wt.sum(),
                    brier=np.average(loss, weights=wt),
                    gain=total.sum() / wt.sum(),
                    low=low,
                    high=high,
                    nll_gain=np.average(nll, weights=wt),
                    improved=(total > 0).sum(),
                )
            )
    return records


def main():
    d, h, _, _ = development()
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    n = len(load_forecasts()[0])
    records = []
    for split in ("maps", "teams", "extra"):
        records.extend(audit(d, h, t, r[(r >= n) == (split == "extra")], split))
    table = pd.DataFrame(records)
    table.to_csv(OUT / "gapcorneraudit.csv", index=False)
    print(table.query("split=='maps' and ref in ['simple','history','walls']").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
