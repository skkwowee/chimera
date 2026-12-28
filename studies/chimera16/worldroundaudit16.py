"""Development round label and selection audit. Future clocks used for audit only."""

import itertools

import numpy as np
import pandas as pd
from history16 import DEST
from worldopenrisk16 import OUT, development, load


def main():
    full, h, *_ = development()
    keys = ["series", "demo", "round"]
    assert full.groupby(keys).win.nunique().max() == 1
    first = full.drop_duplicates(keys)
    verified = set()
    total = 0
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    audit = []
    for (s, name), rows in first.groupby(keys[:2]):
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        total += len(bounds)
        plants = np.load(DEST / "clock_local" / f"{s}_{name}.npy")[:, 0]
        for ix0 in rows.index:
            num = full.at[ix0, "round"] - 1
            start, end = bounds[num]
            lo, hi = np.searchsorted(log[:, 0], [ix0, ix0 + 1])
            _, ticks, src, dst, gun, kind, _ = log[lo:hi].T
            assert ((ticks >= start) & (ticks <= end)).all()
            deaths = np.flatnonzero(kind == 1)
            alive = np.ones(10, bool)
            for q in deaths:
                if 0 <= dst[q] < 10:
                    alive[dst[q]] = False
                if not (
                    gun[q] and 0 <= src[q] < 10 and 0 <= dst[q] < 10 and src[q] // 5 != dst[q] // 5 and alive[src[q]]
                ):
                    continue
                if ticks[q] < start + 64 or ticks[q] >= end or (ticks[deaths] == ticks[q]).sum() != 1:
                    continue
                counts = alive.reshape(2, 5).sum(1)
                side = src[q] // 5
                if counts[side] == 1 and counts[1 - side] >= 2:
                    audit.append((ix0, ticks[q], ticks[q] - start >= plants[num], full.at[ix0, "win"] == side))
        ix = rows.sort_values("round").index.to_numpy()
        for r, t in itertools.pairwise(ix):
            num = full.at[r, "round"]
            if full.at[t, "round"] != num + 1:
                continue
            before = h[r, 0, [0, 5], 9]
            after = h[t, 0, [0, 5], 9]
            if num == 12 or (num >= 24 and num % 3 == 0):
                after = after[::-1]
            win = full.at[r, "win"]
            np.testing.assert_array_equal(after - before, [win, 1 - win])
            verified.add(r)
    print("rounds, represented, scoreboard checked", total, len(first), len(verified), flush=True)
    d, x, k, age, stop = load()
    live = x[:, 1, :, 5] > 0
    same = np.arange(10) // 5 == k[:, None] // 5
    r = (live & ~same).sum(1)
    lone = ((live & same).sum(1) == 1) & (r >= 2)
    stable = (live == (x[:, 5, :, 5] > 0)).all(1) & (live == (x[:, 3, :, 5] > 0)).all(1)
    use = (stop > 32) & stable & (r > 0)
    assert not d[use].duplicated(keys + ["trigger_tick"]).any()
    assert d[use].trigger_row.nunique() == 1778
    assert (age[use] >= 64).all()
    assert (d.trigger_tick[use] + 32 < d.trigger_plant[use]).all()
    win = d.win.to_numpy() == (k >= 5)
    checked = d.trigger_row.isin(verified).to_numpy()
    plant = d.trigger_plant.to_numpy() - d.trigger_tick.to_numpy() < 1e7 - age
    independent = pd.DataFrame(audit, columns=["row", "tick", "post", "responder_win"])
    pre = independent[~independent.post]
    assert set(zip(pre.row, pre.tick, strict=True)) == set(zip(d.trigger_row[lone], d.trigger_tick[lone], strict=True))
    print(independent.groupby("post").responder_win.agg(["sum", "size"]))
    rows = []
    for name, m in dict(
        all=use,
        preplant_lone=lone,
        excluded=lone & ~use,
        lone=lone & use,
        early=lone & use & (age <= 64 * 60),
        late=lone & use & (age > 64 * 60),
        killer_T=lone & use & (k < 5),
        killer_CT=lone & use & (k >= 5),
        future_plant=lone & use & plant,
        no_plant=lone & use & ~plant,
    ).items():
        ids = d.trigger_row.to_numpy()[m]
        rows.append(
            dict(
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(ids)),
                checked=(checked & m).sum(),
                responder_wins=win[m].sum(),
                killer_rounds=len(np.unique(ids[~win[m]])),
                median_seconds=np.median(age[m]) / 64 if m.any() else 0,
            )
        )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldroundaudit16_counts.csv", index=False)


if __name__ == "__main__":
    main()
