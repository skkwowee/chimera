"""Development-only competing event labels. No forecasts or future inputs.

Count reports, including repeated clocks. The first completed plant takes
priority over a subsequent round end. Unplanted CT wins without a fifth T
death at the end are kept separate without inferring the reason.
"""

import numpy as np
import pandas as pd
from crocoitemapscore16 import cohort, development, m, sample, setup
from crocoiterolealert16 import k


def main():
    z = sample()
    d = development()[0]
    b, _, free, lag = setup(z)
    use = cohort(z)
    r, t = b["r"], b["t"]
    update = t + 16
    end = t + z["remaining"][use]
    info = d.iloc[r].reset_index(drop=True)
    key = info.series.astype(str) + "_" + info.demo
    for demo, q in info.groupby(key).indices.items():
        with np.load(m.OUT / "smokecenters_local" / (demo + ".npz")) as f:
            bounds = f["rounds"][info["round"].to_numpy()[q] - 1]
        np.testing.assert_array_equal(end[q], bounds[:, 1])
        np.testing.assert_array_equal(z["start"][use][q], bounds[:, 0])
    assert (end > update).all() and (lag > 0).all()
    assert ((lag <= end - update) | np.isposinf(lag)).all()
    win = info.win.to_numpy().astype(bool)
    assert d.groupby(["series", "demo", "round"]).win.nunique().max() == 1
    dead = k.events()["dead"]
    base = (100 * r[:, None].astype(np.int64) + np.arange(10)) * 10**7
    clock = np.append(dead, 10**17)[np.searchsorted(dead, base)]
    # A missing event can search into another player or round.
    at = np.where(clock < base + 10**7, clock - base, np.inf)
    last_t = at[:, :5].max(1)
    last_ct = at[:, 5:].max(1)
    assert (last_ct[np.isinf(lag) & win] == end[np.isinf(lag) & win]).all()
    rows = []
    for scope, mask in [("all", free | ~free), ("unselected", free)]:
        for seconds in (8, 12, 20, 0):
            h = seconds * 64 if seconds else np.inf
            plant = np.isfinite(lag) & (lag <= h)
            done = (end - update <= h) & ~plant
            paths = {
                "plant": plant,
                "t_clear": done & win,
                "ct_clear": done & ~win & (last_t == end),
                "ct_other": done & ~win & (last_t != end),
                "open": ~plant & ~done,
            }
            assert (np.stack(list(paths.values())).sum(0) == 1).all()
            for name, ids in paths.items():
                ids = ids & mask
                rows.append(
                    dict(
                        scope=scope,
                        horizon=str(seconds) if seconds else "eventual",
                        path=name,
                        reports=ids.sum(),
                        rounds=np.unique(r[ids]).size,
                        t_wins=win[ids].sum(),
                        ct_last_death_at_end=(last_ct[ids] == end[ids]).sum(),
                        t_last_death_at_end=(last_t[ids] == end[ids]).sum(),
                        plant_after_horizon=(np.isfinite(lag[ids]) & (lag[ids] > h)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathaudit.csv", index=False)


if __name__ == "__main__":
    main()
