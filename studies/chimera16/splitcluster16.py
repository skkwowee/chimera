"""Do linked three-second CT shifts cluster toward the same frozen region?

Permutation within pre-cut map, route-distance and motion cells. For the
direction-only null, keep the set of shifting players fixed in every row.
All results condition on linkage and survival, not a test of communication.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")
REPS = 499


def statistics(labels):
    a = (labels == 1).sum(1)
    b = (labels == 2).sum(1)
    pairs = a * (a - 1) // 2 + b * (b - 1) // 2
    return dict(
        multiple=a + b >= 2,
        same=pairs > 0,
        near=a >= 2,
        far=b >= 2,
        triple=(a >= 3) | (b >= 3),
        opposite=a * b > 0,
        same_pairs=pairs,
        opposite_pairs=a * b,
    )


def simulate(labels, active, fields, seed, series):
    i, j = np.where(active)
    _, cell, sizes = np.unique(
        np.column_stack([v[i, j] for v in fields]), axis=0, return_inverse=True, return_counts=True
    )
    cell = cell.ravel()
    ordered = cell.argsort(kind="stable")
    # Sorting independent random keys within each cell samples a uniform
    # permutation without replacement, including the identity for singletons.
    original = labels[i, j]
    target = (i[ordered], j[ordered])
    shuffled = labels.copy()
    observed = statistics(labels)
    per_window = {key: np.zeros(len(labels)) for key in observed}
    values = {key: np.empty(REPS) for key in observed}
    rng = np.random.default_rng(seed)
    for rep in range(REPS):
        order = np.argsort(cell + rng.random(len(cell)))
        if rep == 0:
            np.testing.assert_array_equal(cell[ordered], cell[order])
        shuffled[target] = original[order]
        for key, result in statistics(shuffled).items():
            values[key][rep] = result.sum()
            per_window[key] += result
    np.testing.assert_array_equal(np.bincount(shuffled.ravel()), np.bincount(labels.ravel()))
    for key, result in observed.items():
        benchmark = values[key]
        diff = result - per_window[key] / REPS
        gap = pd.Series(diff).groupby(series).mean()
        low, high = np.quantile(benchmark, [0.025, 0.975])
        yield dict(
            metric=key,
            windows=len(labels),
            actors=len(i),
            non_singleton=(sizes[cell] > 1).sum(),
            observed=result.sum(),
            expected=benchmark.mean(),
            null_lower=low,
            null_upper=high,
            series=len(gap),
            above=(gap > 0).sum(),
            below=(gap < 0).sum(),
            series_mean_gap=gap.mean(),
            repetitions=REPS,
        )


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    data = np.load(OUT / "splitall-local.npz")
    rows = data["use"] < len(d)
    ix = data["use"][rows]
    before, after, live, shift = [data[k][rows] for k in ("before", "after", "live", "shift")]
    live, shift = live.astype(bool), shift.astype(bool)
    assert before.shape == after.shape == shift.shape == (len(ix), 2, 5)
    assert not (shift & ~live[:, None]).any() and not (shift.sum(1) > 1).any()
    step = before - after
    assert (step[shift] >= 150 - 1e-3).all() and ((step - step[:, ::-1])[shift] >= 300 - 1e-3).all()
    labels = shift[:, 0].astype(int) + 2 * shift[:, 1].astype(int)
    ref = pd.read_csv(OUT / "splitfuture.csv").query("threshold == 300").iloc[0]
    assert len(ix) == ref.windows - ref.unlinked
    assert statistics(labels)["multiple"].sum() == ref.multiple

    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    dist = np.load(OUT / "forkpath-local.npz")["dist"][ix, ..., 0]
    row = np.arange(len(ix))
    order = dist[row, :, -1, c].argsort(1)
    length = dist[row[:, None], order, :, 5:]
    np.testing.assert_allclose(before, length[:, :, -1], atol=1e-3)
    speed = np.linalg.norm(h[ix, -1, 5:, :3] - h[ix, -3, 5:, :3], axis=2)
    change = length[:, :, -2] - before
    tendency = np.digitize(change[:, 0] - change[:, 1], [-100, 100])

    def repeat(v):
        return np.broadcast_to(np.asarray(v)[:, None], live.shape)

    maps = repeat(pd.factorize(d["map"].iloc[ix])[0])
    clock = repeat(d.seconds.to_numpy()[ix] // 40)
    state = [maps, before[:, 0] // 500, before[:, 1] // 500, speed // 50]
    groups = dict(state=state, progress=[*state, tendency], clock=[*state, tendency, clock])
    records = []
    for m, (key, fields) in enumerate(groups.items()):
        for k, (scope, active) in enumerate([("all", live), ("direction", labels > 0)]):
            for stats in simulate(labels, active, fields, 1616 + 2 * m + k, d.series.to_numpy()[ix]):
                records.append(dict(matching=key, scope=scope, **stats))
    table = pd.DataFrame(records)
    table.to_csv(OUT / "splitcluster.csv", index=False)
    print(
        table[table.metric.isin(["multiple", "same", "same_pairs", "opposite_pairs"])].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
