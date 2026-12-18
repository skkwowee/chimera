"""Audit time available to observe a trade. Ranking conditions on the credited first pair.

The late two-second label is truncated at the five-second observation limit.
The half-second comparison uses only openings by 4.5 seconds. Existing
two-second forecasts are used as rankings only for that shorter horizon.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from pathtrade16 import C, I, J, truth


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    ok = valid[..., None] & live[:, C]
    r, e, y = truth(valid, ok)
    keep = r < n
    r, e = r[keep], e[keep]
    assert len(np.unique(r)) == len(r)
    when = np.load(OUT / "outcomes-local.npz")["when"]
    t = when[r, J[e]]
    gap = when[r, I[e]] - t
    available = 320 - t
    choices = ok[r, e]
    traded = y[r, e, :4].sum(1) > 0
    assert ((gap[traded] > 0) & (gap[traded] <= 128) & (gap[traded] <= available[traded])).all()
    actor = y[r, e, :4].argmax(1)
    distance = np.linalg.norm(h[r[:, None], -1, C[e], :3] - h[r, -1, I[e], None, :3], axis=-1)
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"pathtrade-{split}-local.npz") as cache:
            scores = {k: cache[k][r, e].astype(float) for k in ("state", "forward", "reverse", "pool")}
        scores.update(nearest=-distance, uniform=np.zeros_like(distance))
        for lo, hi in ((0, 64), (64, 192), (192, 320)):
            for horizon in (128, 32):
                mask = (t > lo) & (t <= hi)
                if horizon == 32:
                    mask &= available >= 32
                actual = traded & (gap <= horizon)
                eligible = mask & (choices.sum(1) >= 2)
                ix = np.flatnonzero(eligible & actual)
                assert len(ix) > 0
                for key, z in scores.items():
                    value = z[ix, actor[ix], None]
                    higher = ((z[ix] > value) & choices[ix]).sum(1)
                    tied = ((z[ix] == value) & choices[ix]).sum(1)
                    assert (tied >= 1).all()
                    top = (higher == 0) / tied
                    forecast = key not in ("nearest", "uniform") and horizon == 128
                    rows.append(
                        dict(
                            split=split,
                            start=lo / 64,
                            end=min(hi, 320 - horizon if horizon == 32 else 320) / 64,
                            seconds=horizon / 64,
                            recipe=key,
                            openings=mask.sum(),
                            full_followup=(mask & (available >= horizon)).sum(),
                            trades=actual[mask].sum(),
                            rate=actual[mask].mean(),
                            predicted=z[mask].sum(1).mean() if forecast else np.nan,
                            eligible=eligible.sum(),
                            ranked=len(ix),
                            series=dev.series.iloc[r[ix]].nunique(),
                            accuracy=top.mean(),
                            mean_rank=(higher + (tied + 1) / 2).mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    assert table[(table.split == "maps") & (table.recipe == "forward") & (table.seconds == 2)].openings.sum() == len(r)
    print(
        table[(table.split == "maps") & table.recipe.isin(["forward", "state", "nearest"])]
        .round(4)
        .to_string(index=False)
    )
    table.to_csv(OUT / "tradelag.csv", index=False)


if __name__ == "__main__":
    main()
