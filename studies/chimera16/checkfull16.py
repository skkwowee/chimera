"""Separate tick resolution and future coverage on identical replay windows."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from severity16 import exact_targets, outcomes

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, _, endpoint = development()
    nxt, _ = outcomes(d, h, first=True)
    truth = exact_targets(h, nxt, d.win.to_numpy(), True)[:n]
    linked = nxt[:n] >= 0
    restricted = exact_targets(h, nxt, d.win.to_numpy(), False)[:n]
    np.testing.assert_array_equal(truth[linked], restricted[linked])
    assert (restricted[~linked] == -1).all()
    live = truth[..., 20] >= 0
    first = np.column_stack([truth[..., 21], truth[:, 0, 22]]).clip(min=0)
    actual = truth[..., 20].clip(min=0)
    w = weights(dev)
    rows = []
    for split in ["teams", "maps"]:
        errors = {}
        for key in ("race", "exact", "full"):
            raw = np.load(OUT / f"{key}-{split}-events.npz")["person"].mean(0, dtype=float)
            p = np.column_stack([raw[..., 21] * live, raw[:, 0, 22]])
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            risk = raw[..., 20]
            win = np.load(OUT / f"{key}-{split}-local.npz")["mix_person"]
            errors[key] = dict(
                first=((p - first) ** 2).sum(1),
                risk=(((risk - actual) ** 2) * live).sum(1) / live.sum(1),
                winner=(win - dev.win.to_numpy()) ** 2,
            )
        for a, b in [("race", "exact"), ("exact", "full"), ("race", "full")]:
            for task, loss in errors[b].items():
                prior = errors[a][task]
                for group, mask in dict(
                    all=np.ones(n, bool), linked=linked, ended=endpoint[:n] >= 3, other=(~linked) & (endpoint[:n] < 3)
                ).items():
                    local = w * mask / (w @ mask)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            windows=mask.sum(),
                            mass=w @ mask,
                            control=a,
                            model=b,
                            brier=local @ loss,
                            reference=local @ prior,
                            **interval(dev, w, (prior - loss) * mask),
                        )
                    )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose((report.reference - report.brier) * report.mass, report.gain, atol=1e-10)
    report.to_csv(OUT / "fullaudit.csv", index=False)
    print(report[report.group == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
