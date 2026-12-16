"""Compare rounds from different training series with the same clock and map."""

import sys

import numpy as np
from roundcontrast15 import EPOCHS, main


def across(d, h, tr):
    n = len(d)
    full = (h[:, -1, :, 5] > 0).all(1)
    usable = tr[full[tr] & (d["round"].to_numpy()[tr] <= 24)]
    series = d.series.to_numpy()
    status = h[:, -1, 0, 13]
    resources = h[:, -1, :, 5:8].reshape(n, 2, 5, 3).sum(2) / np.array([50, 100, 2500])
    result = np.tile(np.arange(n), (EPOCHS, 1))
    rng = np.random.default_rng(1515)
    frame = d.iloc[usable]
    for local in frame.groupby(["map", "seconds", status[usable]]).indices.values():
        ix = usable[local]
        if len(set(series[ix])) < 2:
            continue
        z = resources[ix].reshape(len(ix), -1)
        dist = np.abs(z[:, None] - z[None]).sum(-1)
        dist[series[ix, None] == series[ix][None]] = np.inf
        for row in result:
            busy = np.zeros(len(ix), bool)
            for i in rng.permutation(len(ix)):
                if busy[i]:
                    continue
                cost = np.where(busy, np.inf, dist[i])
                j = cost.argmin()
                if not np.isfinite(cost[j]):
                    continue
                row[ix[i]], row[ix[j]] = ix[j], ix[i]
                busy[[i, j]] = True
    for row in result:
        a = tr[row[tr] != tr]
        b = row[a]
        np.testing.assert_array_equal(np.sort(row[tr]), np.sort(tr))
        assert (series[a] != series[b]).all() and full[a].all()
        np.testing.assert_array_equal(d.seconds.to_numpy()[a], d.seconds.to_numpy()[b])
        np.testing.assert_array_equal(d["map"].to_numpy()[a], d["map"].to_numpy()[b])
        np.testing.assert_array_equal(status[a], status[b])
    return result


if __name__ == "__main__":
    main("--maps" in sys.argv, "--test" in sys.argv, across)
