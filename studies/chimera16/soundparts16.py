"""Replace one factor of the five-second loss sequence, keeping ambiguous mass fixed."""

import numpy as np
import pandas as pd
from hazard16 import GROUP, combine
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from routescore16 import forecast


def parts(base, other):
    events = other[:, GROUP]
    mass = events.sum(2)
    p = np.column_stack([mass.sum(1) / (1 - other[:, 7]).clip(min=1e-20), mass[:, 1] / mass.sum(1).clip(min=1e-20)])
    valid = base > 0
    assert np.array_equal(valid[:, :7], other[:, :7] > 0)
    result = {k: combine(base, valid, (p, events), k) for k in ("hazard", "side", "next")}
    reconstructed = combine(
        base,
        valid,
        (
            np.c_[
                base[:, 1:7].sum(1) / (1 - base[:, 7]).clip(min=1e-20),
                base[:, GROUP[1]].sum(1) / base[:, 1:7].sum(1).clip(min=1e-20),
            ],
            base[:, GROUP],
        ),
        "hazard side next",
    )
    np.testing.assert_allclose(reconstructed, base, atol=1e-10)
    return result


def main(tempo=False):
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    truth = np.eye(8)[sequence()[:n]]
    rows = []
    for split in ("teams", "maps"):
        counts = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        history = np.load(OUT / f"contactpast-{split}-local.npz")["history"]
        gun = np.load(OUT / f"noiseorder-{split}-local.npz")["response"]
        step = np.load(OUT / f"steporder-{split}-local.npz")["response"]
        comparisons = [
            ("history", counts, history),
            ("gun", history, gun),
            ("step", gun, step),
            ("total", counts, step),
        ]
        if tempo:
            z = np.load(OUT / f"tempo-{split}-local.npz")
            comparisons = [
                ("motion", gun, z["motion"]),
                ("total_motion", counts, z["motion"]),
                ("stops", z["common"], z["actual"]),
            ]
        for name, a, b in comparisons:
            q = parts(a, b)
            q["ref"] = a
            p, loss = forecast(split, q, np.arange(n), truth)
            for branch in ("hazard", "side", "next"):
                for task, c, d in [
                    ("sequence", loss["ref"], loss[branch]),
                    ("winner", (p["ref"] - y) ** 2, (p[branch] - y) ** 2),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            addition=name,
                            branch=branch,
                            task=task,
                            reference=w @ c,
                            brier=w @ d,
                            ece=score(p[branch], y, w)["ece"] if task == "winner" else None,
                            **interval(dev, w, c - d),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / ("tempoparts.csv" if tempo else "soundparts.csv"), index=False)
    print(out[out.task == "winner"].round(6).to_string(index=False))


if __name__ == "__main__":
    import sys

    main("--tempo" in sys.argv)
