"""Test as-of braking and view changes against stale and teammate histories."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapupdate16 import OUT, compare, data, folds, grid, models, sample, updates


def prepare(extra=None):
    b, d, src, n, _ = data()
    entry = dict(sample(d))[200]
    ids, lag, o = updates(d, entry)
    r = entry["r"]
    delay = entry["delay"]
    y = delay <= 128
    assert np.array_equal(ids[lag == 0], np.arange(len(r)))
    assert (delay[ids] > lag).all()
    state = models(d, o)
    x = o["x"]
    j = np.arange(len(ids))
    u = o["u"]
    gap = np.linalg.norm(x[j, -1, u, None, 2:5] - x[:, -1, 5:, 2:5], axis=2)
    other = (x[:, -1, 5:, 0] > 0) & (np.arange(5, 10) != u[:, None])
    mate = np.where(other.any(1), 5 + np.where(other, gap, np.inf).argmin(1), u)

    def path(slot, t):
        p = x[j, :, slot]
        a = p[:, t - 8, 2:5] - p[:, t - 16, 2:5]
        b = p[:, t, 2:5] - p[:, t - 8, 2:5]
        speed = np.linalg.norm(a, axis=1)
        now = np.linalg.norm(b, axis=1)
        brake = (speed - now) / 32
        turn = (speed * now - (a * b).sum(1)) / 1024
        diff = (p[:, t, 5:7] - p[:, t - 8, 5:7] + 180) % 360 - 180
        return np.c_[brake, brake.clip(0), turn, np.abs(diff[:, 0]) / 90, diff[:, 1] / 90]

    seq = path(u, 32)
    base = state["move"]
    z = dict(
        move=base,
        raw=state["raw"],
        path=np.c_[base, seq],
        old=np.c_[base, path(u, 16)],
        swap=np.c_[base, path(mate, 32)],
        brake=np.c_[base, seq[:, :2]],
        turn=np.c_[base, seq[:, 2:]],
    )
    if extra is not None:
        z = extra(d, o, z, mate)
    print("reads, teammate available", len(j), other.any(1).sum())
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    return b, d, r, ids, lag, delay, y, z, np.array([lookup[x] for x in code[r]])


def main():
    b, d, r, ids, lag, delay, y, z, source = prepare()
    rows = []
    rates = []
    contrasts = []
    series = np.unique(d.iloc[r].series, return_inverse=True)[1]
    size = series.max() + 1
    draws = np.random.default_rng(299).multinomial(size, np.full(size, 1 / size), size=2500)[:, series]
    for k, tr, te in folds(b, source):
        assert not tr[te, np.arange(len(r))].any()
        history = {name: np.full(len(ids), np.nan) for name in z}
        for t in np.unique(lag):
            take = lag == t
            idx = ids[take]
            rr = r[idx]
            weights = tr[:, idx] / np.bincount(rr)[rr]
            timely = y[idx] & (delay[idx] >= t + 32)
            target = np.c_[timely, y[idx] & ~timely, y[idx]]
            losses = {}
            for name, x in z.items():
                pen = np.full((len(weights), x.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                pred = np.stack(
                    [
                        grid(x[take], label * 0.998 + 0.001, weights, pen)[te[idx], np.arange(len(idx))]
                        for label in target.T
                    ],
                    1,
                )
                history[name][take] = pred[:, 0]
                losses[name] = (pred - target) ** 2
            pairs = [("path", tag) for tag in ["move", "old", "swap", "raw"]] + [("brake", "move"), ("turn", "move")]
            compare(rows, d, rr, rr >= 0, t, "eligible", k[:-1], losses, pairs, ["timely", "late", "any"])
        decisions = {}
        for name, pred in history.items():
            assert np.isfinite(pred).all()
            for cutoff in (0.35, 0.4, 0.45, 0.5, 0.6):
                hits = np.flatnonzero(pred >= cutoff)
                ix, first = np.unique(ids[hits], return_index=True)
                selected = hits[first]
                lead = delay[ix] - lag[selected]
                good = y[ix] & (lead >= 32)
                flags = np.zeros((len(r), 3))
                flags[ix] = np.c_[good, ~y[ix], y[ix] & ~good]
                decisions[name, cutoff] = flags
                if name != "move":
                    delta = flags - decisions["move", cutoff]
                    for h, metric in enumerate(["timely", "false", "late"]):
                        lo, hi = np.quantile(draws @ delta[:, h], [0.025, 0.975])
                        contrasts.append(
                            dict(
                                split=k[:-1],
                                model=name,
                                threshold=cutoff,
                                metric=metric,
                                vs_move=delta[:, h].sum(),
                                low=lo,
                                high=hi,
                            )
                        )
                rates.append(
                    dict(
                        split=k[:-1],
                        model=name,
                        threshold=cutoff,
                        approaches=len(r),
                        starts=y.sum(),
                        possible=(y & (delay >= 32)).sum(),
                        alerts=len(ix),
                        timely=good.sum(),
                        late=(y[ix] & ~good).sum(),
                        false_alerts=(~y[ix]).sum(),
                        precision=good.mean() if len(ix) else np.nan,
                        median_ticks=np.median(lead[good]) if good.any() else np.nan,
                    )
                )
    rows = [row for row in rows if row["lag"] or row["endpoint"] != "late"]
    for name, values in [("tapbrakecounts", contrasts), ("tapbrake", rows), ("tapbrakerates", rates)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
