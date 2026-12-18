"""Audit flat vs incumbent round_all. Map contributions retain global weights.

Positive gains favor flat. The overall interval resamples development series.
Map metrics condition on map under the original series/round weighting.
"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def forecast(q, valid, counts, order, value):
    # Pair blocks index the killer side. Sequence groups index the victim side.
    pair = q.reshape(-1, 2, 25)
    total = pair.sum((1, 2))
    pair = pair * np.minimum(1, (1 - counts[:, 7]) / total.clip(min=1e-30))[:, None, None]
    side = pair.sum(2)
    mix = counts.copy()
    for k, group in enumerate(([2, 5, 6], [1, 3, 4])):
        mix[:, group] *= (side[:, k] / counts[:, group].sum(1).clip(min=1e-30))[:, None]
    mix[:, 0] = 1 - counts[:, 7] - side.sum(1)
    np.testing.assert_allclose(mix.sum(1), 1, atol=1e-9, rtol=0)
    assert mix.min() >= -1e-8
    base = np.clip(order["base"] + ((mix - order["geometry"]) * order["values"]).sum(1), 0, 1)
    uniform = valid * (side / valid.sum(2).clip(min=1))[..., None]
    shift = ((pair - uniform).reshape(len(q), 50) * value).sum(1)
    return np.clip(base + shift, 0, 1)


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    live = development()[1][:n, -1, :, 5] > 0
    valid = (live[:, I] & live[:, J]).reshape(n, 2, 25)
    check = pd.read_csv(OUT / "jointscore.csv")
    rows = []
    for split in ("maps", "teams"):
        credit = np.load(OUT / f"fallcredit-{split}-local.npz")
        order = np.load(OUT / f"order-{split}-local.npz")
        counts = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        clock = np.load(OUT / f"timedtrade-{split}-local.npz")["clock"]
        flat = np.load(OUT / f"jointclock-{split}-local.npz")["flat"]
        p = forecast((flat * clock).sum(2), valid, counts, order, credit["value"])
        b = credit["pred"]
        np.testing.assert_allclose(forecast(credit["joint"], valid, counts, order, credit["value"]), b, atol=1e-9)
        gain = (b - y) ** 2 - (p - y) ** 2
        ref = check[(check.split == split) & (check.task == "round_all")].set_index("control").reference
        for key, pred in (("incumbent", b), ("flat", p)):
            np.testing.assert_allclose(w @ ((pred - y) ** 2), ref[key], atol=1e-12, rtol=0)
        maps = dev["map"].to_numpy()
        for name in ["all", *np.unique(maps)]:
            ix = np.ones(n, bool) if name == "all" else maps == name
            weight = w[ix] / w[ix].sum()
            a = score(p[ix], y[ix], weight)
            c = score(b[ix], y[ix], weight)
            stats = interval(dev, w, gain) if name == "all" else dict(gain=weight @ gain[ix])
            rows.append(
                dict(
                    split=split,
                    map=name,
                    windows=ix.sum(),
                    series=dev.series[ix].nunique(),
                    contribution=w[ix] @ gain[ix],
                    flat=a["brier"],
                    incumbent=c["brier"],
                    flat_ece=a["ece"],
                    incumbent_ece=c["ece"],
                    **stats,
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "flataudit.csv", index=False)


if __name__ == "__main__":
    main()
