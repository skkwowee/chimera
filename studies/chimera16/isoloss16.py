"""First CT losses by preplant isolation rank, subsequent losses and CT wins."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    x = h[:n, -1]
    live = x[..., 5] > 0
    ct = live[:, 5:]
    own = ct.sum(1)
    other = live[:, :5].sum(1)
    xyz = x[:, 5:, :3].astype(float)
    dist = np.linalg.norm(xyz[:, None] - xyz[:, :, None], axis=-1)
    possible = ct[:, None, :] & ~np.eye(5, dtype=bool)
    nearest = np.where(ct, np.where(possible, dist, np.inf).min(2), -1)
    unique = (nearest == nearest.max(1, keepdims=True)).sum(1) == 1
    with np.load(OUT / "outcomes-local.npz") as data:
        when = data["when"][:n]
    assert not ((when > 0) & ~live).any() and when.max() <= 320
    ticks = np.where(when > 0, when, 999)
    order = ticks.argsort(axis=1)
    first, second, third = np.take_along_axis(ticks, order[:, :3], axis=1).T
    base = (x[:, 0, 13] == 0) & (own >= 3) & (first < second) & (order[:, 0] >= 5)
    print("CT first, rank ties excluded", base.sum(), (base & ~unique).sum())
    cohort = base & unique
    isolated = order[:, 0] == nearest.argmax(1) + 5
    win = dev.win.to_numpy() == 0
    rows = []
    top = nearest == nearest.max(1, keepdims=True)
    tied_top = top[np.arange(n), (order[:, 0] - 5).clip(min=0)]
    assert np.array_equal(tied_top[cohort], isolated[cohort])
    groups = (("unique", cohort, isolated), ("include_ties", base, tied_top))
    for rank, cohort, isolated in groups:
        for horizon, complete in (("cut_5s", cohort), ("first_2s", cohort & (first <= 192))):
            seen = (second <= 320) if horizon == "cut_5s" else (second - first <= 128)
            next_ct = seen & (second < third) & (order[:, 1] >= 5)
            next_t = seen & (second < third) & (order[:, 1] < 5)
            tied = seen & (second == third)
            assert np.array_equal(next_ct | next_t | tied, seen)
            for state, parity in (
                ("all", cohort),
                ("even", own == other),
                ("ahead", own > other),
                ("behind", own < other),
                ("5v5", own + other == 10),
            ):
                for label, role in (("isolated", isolated), ("other", ~isolated)):
                    mask = complete & parity & role
                    assert mask.any()
                    f = dev[mask]
                    rows.append(
                        dict(
                            rank=rank,
                            horizon=horizon,
                            ct_balance=state,
                            first_ct=label,
                            windows=len(f),
                            rounds=f.groupby(["series", "demo", "round"]).ngroups,
                            series=f.series.nunique(),
                            next_ct=next_ct[mask].sum(),
                            next_t=next_t[mask].sum(),
                            tied=tied[mask].sum(),
                            no_next=(~seen[mask]).sum(),
                            next_ct_rate=next_ct[mask].mean(),
                            next_t_rate=next_t[mask].mean(),
                            ct_wins=win[mask].sum(),
                            ct_win_rate=win[mask].mean(),
                        )
                    )
    t = pd.DataFrame(rows)
    assert (t.windows == t.next_ct + t.next_t + t.tied + t.no_next).all()
    print(t.round(3).to_string(index=False))
    t.to_csv(OUT / "isoloss.csv", index=False)


if __name__ == "__main__":
    main()
