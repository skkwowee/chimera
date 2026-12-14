"""Compare direction and count predictions after sharing the encoder."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from dual15 import MODES
from integrate15 import summary
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    old = construct(ref)["both"]
    lead = update(old, predictions())
    single = update(old, predictions()[:3])
    valid = y < 3
    use = np.isin(y, [0, 2])
    mass = lead[:, [0, 2]].sum(1)
    control = lead[:, 2] / mass
    side = {"leading": control[use]}
    changes = {"single": change(single)[valid], "leading": change(lead)[valid]}
    log = []
    rows = []
    for key in MODES:
        with np.load(DEST / f"dual-{key}.npz") as z:
            a = z["forecast"]
            angles = z["angles"]
        assert a.shape == (3, len(y), 4) and np.all((a >= 0) & (a <= 1))
        np.testing.assert_allclose(a[:, :, :3].sum(2), 1, atol=1e-5)
        if key == "detach":
            assert not angles.any()
        else:
            assert np.all(np.abs(angles) <= 1.00001)
            log.append(dict(recipe=key, batches=len(angles), negative=(angles < 0).mean(), mean=angles.mean()))
        s = a[:, :, 3].mean(0)
        prob = 0.75 * control + 0.25 * s
        side[key] = s[use]
        side[key + "_quarter"] = prob[use]
        out = lead.copy()
        out[:, 0] = mass * (1 - prob)
        out[:, 2] = mass * prob
        count = update(old, a[:, :, [0, 2]].sum(2))
        changes[key] = change(count)[valid]
        for task, start, end in [("direction", lead, out), ("change", single, count)]:
            np.testing.assert_allclose(end.sum(1), 1, atol=1e-6)
            rows.append(summary(d, y, {**ref, "endpoint": start}, end).assign(recipe=key, component=task))
    tables = {
        "angles": pd.DataFrame(log),
        "endpoint": pd.concat(rows, ignore_index=True),
        "change": contrasts(d[valid], (y[valid] != 1).astype(int), changes, "single"),
        "direction": contrasts(d[use], (y[use] == 2).astype(int), side, "leading"),
    }
    for key, table in tables.items():
        table.to_csv(DEST / f"dual_{key}.csv", index=False)
        print(
            table[
                [
                    c
                    for c in (
                        "recipe",
                        "component",
                        "brier",
                        "gain",
                        "lower",
                        "upper",
                        "gain_outside",
                        "negative",
                        "mean",
                    )
                    if c in table
                ]
            ]
            .round(6)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
