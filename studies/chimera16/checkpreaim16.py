"""Separate pair allocation from first-hit probability under pre-aim controls."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from gunaudit16 import rescale
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid)
    target = labels(valid, 320)[:n]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        old = np.load(OUT / f"firepool-{split}-local.npz")["joint"].astype(float)
        prob = dict(np.load(OUT / f"preaim-{split}-local.npz"))
        prob["hidden"] = np.load(OUT / f"gunpool-{split}-local.npz")["hidden"]
        prob["original"] = old
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunrace-{split}-local.npz")["split"][:, :100].reshape(n, 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - pred[:, None]
        for mode in ("fixed", "full"):
            predictions = {}
            damage = {}
            for name, raw in prob.items():
                p = raw[:, :50].astype(float)
                if mode == "fixed":
                    p = rescale(p, old[:, :50])
                assert np.max(p[~valid[:n]]) < 1e-7
                adjustment = (p - old[:, :50]) * effect
                predictions[name] = np.clip(pred + adjustment.sum(1), 0, 1)
                damage[name] = ((np.column_stack([p, 1 - p.sum(1)]) - target) ** 2).sum(1)
            for key, ref in [(k, "original") for k in prob if k != "original"] + [
                ("current", "hidden"),
                ("prior", "current"),
                ("prior", "lag"),
                ("prior", "swap"),
            ]:
                a = predictions[key]
                b = predictions[ref]
                delta = (b - y) ** 2 - (a - y) ** 2
                by = pd.Series(w * delta).groupby(dev["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        recipe=key,
                        control=ref,
                        damage=w @ damage[key],
                        damage_gain=w @ (damage[ref] - damage[key]),
                        map_count=len(by),
                        maps_better=(by > 0).sum(),
                        min_remaining_gain=by.sum() - by.max(),
                        **score(a, y, w),
                        **interval(dev, w, delta),
                    )
                )
    table = pd.DataFrame(rows)
    print(
        table[(table.split == "maps")][
            ["mode", "recipe", "control", "damage", "brier", "ece", "gain", "lower", "upper", "improved", "maps_better"]
        ].to_string(index=False)
    )
    table.to_csv(OUT / "preaim.csv", index=False)


if __name__ == "__main__":
    main()
