"""Timing of multiple distinct opponents hitting one player and subsequent loss rates."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    with np.load(OUT / "outcomes-local.npz") as data:
        damage = data["damage"][:n]
        when = data["when"][:n]
    # An attacker must be alive at the cut and immediately before the hit.
    valid = (damage > 0) & live[:, :, None] & ((when[:, :, None] == 0) | (when[:, :, None] >= damage))
    assert not (valid & ~live[:, None, :]).any()
    assert not (valid & (when[:, None, :] > 0) & (damage > when[:, None, :])).any()
    first, second = np.sort(np.where(valid, damage, 999), axis=1)[:, :2].transpose(1, 0, 2)
    side = np.arange(10) // 5
    enemies = (live[:, :, None] & (side[:, None] != side)).sum(1)
    rows = []
    for cohort, cut, endpoint in (("fixed", 128, np.full_like(first, 128)), ("from_hit", 192, first + 128)):
        for scope in ("all", "choice"):
            r, v = np.where((first <= cut) & (enemies >= (2 if scope == "choice" else 1)))
            delay = second[r, v] - first[r, v]
            multi = second[r, v] <= endpoint[r, v]
            prior_hit = prior[r, :, v].any(1)
            prior_same = (prior[r, :, v] & valid[r, :, v] & (damage[r, :, v] <= endpoint[r, v, None])).any(1)
            died = when[r, v] > 0
            early = died & (when[r, v] <= endpoint[r, v])
            assert not (multi & (enemies[r, v] < 2)).any()
            for lag, group in (
                ("all", np.ones_like(multi)),
                ("one", ~multi),
                ("multi", multi),
                ("same_tick", multi & (delay == 0)),
                ("1_16", multi & (delay > 0) & (delay <= 16)),
                ("17_32", multi & (delay > 16) & (delay <= 32)),
                ("33_64", multi & (delay > 32) & (delay <= 64)),
                ("65_128", multi & (delay > 64)),
            ):
                for previous, mask in (("all", group), ("yes", group & prior_hit), ("no", group & ~prior_hit)):
                    if not mask.any():
                        continue
                    rows.append(
                        dict(
                            cohort=cohort,
                            scope=scope,
                            lag_ticks=lag,
                            prior=previous,
                            targets=mask.sum(),
                            windows=np.unique(r[mask]).size,
                            series=dev.series.iloc[r[mask]].nunique(),
                            prior_any=prior_hit[mask].sum(),
                            prior_same=prior_same[mask].sum(),
                            lost_by_end=early[mask].sum(),
                            rate_by_end=early[mask].mean(),
                            lost_5s=died[mask].sum(),
                            rate_5s=died[mask].mean(),
                        )
                    )
    t = pd.DataFrame(rows)
    for _, part in t[t.prior == "all"].groupby(["cohort", "scope"]):
        assert part.targets.iloc[0] == part.targets.iloc[1:3].sum()
        assert part.targets.iloc[2] == part.targets.iloc[3:].sum()
    print(t[(t.scope == "choice") & (t.prior == "all")].round(4).to_string(index=False))
    t.to_csv(OUT / "collapseclock.csv", index=False)


if __name__ == "__main__":
    main()
