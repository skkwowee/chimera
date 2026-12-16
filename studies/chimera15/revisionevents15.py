"""Decompose the observed gain from updating winner forecasts during unchanged rosters."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def strata(h, signals, groups):
    recent = h[:, 6:]
    objective = (recent[:, :, 0, 13] != recent[:, 0:1, 0, 13]).any(1)
    hp = (recent[:, :, :, 5] != recent[:, 0:1, :, 5]).any((1, 2))
    mark = signals[:, 6:, :, 0].any((1, 2))
    strata = dict(
        objective=objective, health=hp & ~objective, flag=mark & ~hp & ~objective, none=~mark & ~hp & ~objective
    )
    np.testing.assert_array_equal(sum(strata.values()), np.ones(len(h)))
    np.testing.assert_array_equal(strata["none"] & groups["ten"], groups["quiet"])
    return strata


def main(transfer):
    from features14 import development

    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    h = h[:n]
    signals = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n]
    prev, groups = windows(dev, h)
    parts = strata(h, signals, groups)
    prefix = "steadymaps" if transfer else "steady"
    forecasts = {"candidate": m["candidate"]["win"][:, 1], "control": m["control"]["win"][:, 1]}
    for mode in ("stable", "plain", "repeat"):
        forecasts[mode] = np.load(DEST / f"{prefix}-{mode}.npy").mean(0)
    rows = []
    for label, mask in [
        ("stable", groups["stable"]),
        ("ten", groups["ten"]),
        ("reduced", groups["stable"] & ~groups["ten"]),
    ]:
        frame = dev[mask]
        w = weights(frame)
        y = frame.win.to_numpy()
        for key, p in forecasts.items():
            old = p[prev[mask]]
            new = p[mask]
            diff = (old - y) ** 2 - (new - y) ** 2
            total = 0.0
            for group, keep in parts.items():
                use = keep[mask]
                if not use.any():
                    continue
                mass = w @ use
                contribution = diff * use
                total += w @ contribution
                rows.append(
                    dict(
                        roster=label,
                        model=key,
                        event=group,
                        windows=use.sum(),
                        weight=mass,
                        conditional=w @ contribution / mass,
                        energy=w @ ((old - new) ** 2 * use) / mass,
                        **interval(frame, w, contribution),
                    )
                )
            np.testing.assert_allclose(total, w @ diff, atol=1e-12)
    table = pd.DataFrame(rows)
    print(table[table.model.isin(["candidate", "stable"])].round(7).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_events.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
