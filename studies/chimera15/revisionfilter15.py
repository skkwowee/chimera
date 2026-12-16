"""Test causal smoothing between observed changes in replay state."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from revisionevents15 import strata
from swing15 import DEST, load_forecasts, weights


def smooth(p, prev, order, keep, strength):
    out = p.copy()
    seen = np.zeros(len(p), bool)
    for i in order:
        if keep[i]:
            assert prev[i] >= 0 and seen[prev[i]]
            out[i] += strength * (out[prev[i]] - p[i])
        seen[i] = True
    np.testing.assert_array_equal(out[~keep], p[~keep])
    return out


def main(transfer):
    from features14 import development

    d, _, m = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(d)]
    prev, groups = windows(d, h)
    parts = strata(h, np.load(DEST / "observed_local.npy", mmap_mode="r")[: len(d)], groups)
    masks = dict(
        linked=groups["linked"],
        roster=groups["stable"],
        health=groups["stable"] & ~parts["objective"] & ~parts["health"],
        clear=groups["stable"] & parts["none"],
        quiet=groups["quiet"],
    )
    order = np.argsort(d.seconds.to_numpy())
    y = d.win.to_numpy()
    prefix = "steadymaps" if transfer else "steady"
    forecasts = {"candidate": m["candidate"]["win"][:, 1], "control": m["control"]["win"][:, 1]}
    for mode in ("stable", "plain", "repeat"):
        forecasts[mode] = np.load(DEST / f"{prefix}-{mode}.npy").mean(0)
    rows = []
    w = weights(d)
    for model, p in forecasts.items():
        for rule, keep in masks.items():
            for strength in (0.5, 1.0):
                pred = smooth(p, prev, order, keep, strength)
                if strength == 1:
                    ancestor = np.arange(len(p))
                    for _ in range(100):
                        active = keep[ancestor]
                        if not active.any():
                            break
                        ancestor[active] = prev[ancestor[active]]
                    assert not keep[ancestor].any()
                    np.testing.assert_allclose(pred, p[ancestor], atol=1e-12)
                cut = d.seconds.to_numpy() <= 30
                changed = p.copy()
                changed[~cut] = 1 - p[~cut]
                np.testing.assert_array_equal(smooth(changed, prev, order, keep, strength)[cut], pred[cut])
                before = (p - y) ** 2
                after = (pred - y) ** 2
                rows.append(
                    dict(
                        model=model,
                        rule=rule,
                        weight=strength,
                        windows=keep.sum(),
                        reference=w @ before,
                        brier=w @ after,
                        **interval(d, w, before - after),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.model.isin(["candidate", "stable"])].round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_filter.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
