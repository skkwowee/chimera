"""Development CT motion around a team sight onset at forecast minus two seconds.

Sites are arrival15's cross-fitted plant clusters. Use the nearest living T
to each site within 650 units. A cue requires no CT potential sight of that T
in the preceding four frames, then sight by another CT. Compare a no-onset
window in the same fold/map/site with replacement. Neither player attention
nor communication is observed. Two-second progress is direct distance saved.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, partition


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    fold = np.full(n, -1)
    for f in range(8):
        _, test = partition(d, f)
        assert (test < n).all() and (fold[test] < 0).all()
        fold[test] = f
    assert (fold >= 0).all()
    dist = np.load(DEST / "arrival.npy", mmap_mode="r")[fold, np.arange(n), :, :, :, 1] * 1500
    # CT occupies slots 5:10, T slots 0:5.
    sight = np.load(OUT / "pastview-local.npz")["possible"][:n, :, 5:, :5]
    sight &= (h[:n, -9:, 5:, 5, None] > 0) & (h[:n, -9:, None, :5, 5] > 0)
    preplant = h[:n, -5, 0, 13] == 0
    alive = h[:n, -5, :5, 5] > 0
    nearest = np.where(alive[:, :, None], dist[:, -2, :5], np.inf)
    r, s = np.where(preplant[:, None] & (nearest.min(1) <= 650) & (dist[:, -2].max((1, 2)) > 0)[:, None])
    t = nearest[r, :, s].argmin(1)
    unseen = ~sight[r, :4, :, t].any((1, 2))
    eligible = (h[r, -1, 5:, 5] > 0) & ~sight[r, 4].any(2) & (dist[r, -2, 5:, s] >= 900)
    g, j = np.where(unseen[:, None] & eligible)
    r, s, t = r[g], s[g], t[g]
    cue = sight[r, 4, :, t].any(1)
    clean = ~sight[r, 5:, j, t].any(1)
    x = dist[r, :, j + 5, s]
    before, prior, after = -np.diff(x[:, 1:], axis=1).T
    other = dist[r, :, j + 5, 1 - s]
    off = other[:, -2] - other[:, -1] - (other[:, -3] - other[:, -2])
    maps = d["map"].to_numpy()[r]
    series = d.series.to_numpy()[r]
    demo = d.demo.to_numpy()[r]
    rnd = d["round"].to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    near = nearest[r, t, s]
    rows = []
    for label, mask in [("all", r >= 0), ("no_later_sight", clean)]:
        pairs = []
        for i in np.flatnonzero(cue & mask):
            ok = (
                (~cue)
                & mask
                & (fold[r] == fold[r[i]])
                & (maps == maps[i])
                & (s == s[i])
                & ((demo != demo[i]) | (rnd != rnd[i]) | (series != series[i]))
            )
            delta = np.abs(
                np.column_stack([prior, x[:, -2], near, clock]) - np.array([prior[i], x[i, -2], near[i], clock[i]])
            )
            score = delta / [80, 500, 300, 35]
            ids = np.flatnonzero(ok & (score <= 1).all(1))
            if len(ids):
                pairs.append((i, ids[(score[ids] ** 2).sum(1).argmin()]))
        i, k = np.array(pairs).T
        gap = (after - prior)[i] - (after - prior)[k]
        by_series = pd.Series(gap).groupby(series[i]).mean()
        by_window = pd.Series(gap).groupby(r[i]).mean()
        for group, ix in [("onset", np.flatnonzero(cue & mask)), ("matched_onset", i), ("matched_hidden", k)]:
            rows.append(
                dict(
                    sample=label,
                    group=group,
                    actors=len(ix),
                    paired_window_change=by_window.mean() if group == "matched_onset" else np.nan,
                    positive_series=(by_series > 0).sum() if group == "matched_onset" else np.nan,
                    windows=len(np.unique(r[ix])),
                    series=len(np.unique(series[ix])),
                    ct_range=x[ix, -2].mean(),
                    t_range=near[ix].mean(),
                    prior=prior[ix].mean(),
                    after=after[ix].mean(),
                    change=(after - prior)[ix].mean(),
                    prior_change=(prior - before)[ix].mean(),
                    other_site_change=off[ix].mean(),
                    advance_100=(after[ix] > 100).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    table.to_csv(OUT / "rotatecue.csv", index=False)


if __name__ == "__main__":
    main()
