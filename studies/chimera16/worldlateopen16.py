"""Refresh trade and round forecasts after 500 ms without a sampled opening. Development only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, cohort, design, fit
from worldopenvalue16 import aggregate, trades


def report(rows, d, y, bank, target, wait=None):
    series = d.series.to_numpy()
    g = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(g)
    samples = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    for split, fold in [("series", g % 5), ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1])]:
        scores = {name: fit(z, y, fold, series) for name, z in bank.items()}
        for name, p in scores.items():
            assert np.isfinite(p).all()
            ref = "frozen" if name in ("frozen", "base", "corner", "motion") else "motion"
            err = (p - y) ** 2
            diff = err - (scores[ref] - y) ** 2
            totals = np.bincount(g, weights=diff)
            lo, hi = np.quantile(totals[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975])
            for cutoff in [0.05, 0.1, 0.25] if wait is not None else [0.5]:
                call = p >= cutoff
                rows.append(
                    dict(
                        target=target,
                        split=split,
                        model=name,
                        ref=ref,
                        n=len(y),
                        events=y.sum(),
                        expected=p.sum(),
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        cutoff=cutoff,
                        calls=call.sum(),
                        false=(call & ~y).sum(),
                        expected_calls=p[call].sum(),
                        quarter=(call & y & (wait >= 16)).sum() if wait is not None else -1,
                    )
                )


def main():
    d, x, k, age, stop, u, i, j, old, first = cohort(poses=True)
    trade = trades(d, k, stop, u, i)
    keep = (stop[u] > 32) & (first > 32)
    assert trade.sum() == 262 and trade[keep].sum() == 80
    print(
        "earlier, opened, still blocked",
        trade[stop[u] <= 32].sum(),
        trade[(stop[u] > 32) & (first <= 32)].sum(),
        trade[keep].sum(),
        flush=True,
    )
    take, g = np.unique(u[keep], return_inverse=True)
    actors = i[keep]
    n = len(take)
    frame = d.iloc[take].reset_index(drop=True)
    now = x[take, 5]
    past = x[take, 3]
    np.testing.assert_array_equal(now[:, :, 5] > 0, past[:, :, 5] > 0)
    _, _, _, fresh = design(frame, past, now, k[take], age[take] + 32, candidates=(g, actors))
    killer = k[take]
    side = killer >= 5
    win = frame.win.to_numpy() == side
    np.testing.assert_array_equal(win[g], d.win.to_numpy()[u[keep]] == (actors < 5))

    def context(pose):
        live = pose[:, :, 5] > 0
        values = [np.ones(n), side, age[take] / 6400, np.bincount(g)]
        for mask in (np.arange(10) // 5 != killer[:, None] // 5, np.arange(10) // 5 == killer[:, None] // 5):
            use = mask & live
            values.extend(
                [use.sum(1)]
                + [(use * pose[:, :, c]).sum(1) / scale for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
            )
        return np.column_stack(values)

    frozen = context(x[take, 1])
    current = context(now)
    actor = {}
    winner = {}
    for name, z in dict(frozen=old["motion"][keep], **fresh).items():
        state = frozen if name == "frozen" else current
        actor[name] = np.c_[state[g], z[:, 1:]]
        winner[name] = np.c_[state, aggregate(z[:, 1:], g, n)]
    actor["history"] = np.c_[actor["motion"], actor["frozen"][:, 4:]]
    winner["history"] = np.c_[winner["motion"], winner["frozen"][:, 4:]]
    wall = fresh["base"][:, -1] > 0
    smoke = fresh["base"][:, 4] > 0
    flash = now[g, actors, 14] >= 0.1
    assert (~wall | smoke | flash).all()
    for name, mask in dict(blocked=~wall, smoke=wall & smoke, flash=wall & ~smoke & flash).items():
        print(name, mask.sum(), trade[keep][mask].sum(), flush=True)
    rows = []
    report(rows, frame.iloc[g], trade[keep], actor, "trade", stop[u[keep]] - 32)
    report(rows, frame, win, winner, "win")
    pd.DataFrame(rows).to_csv(OUT / "worldlateopen16_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
