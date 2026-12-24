"""Fixed two-second deadline, one alert per approaching CT, as-of updates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapradius16 import OUT, compare, data, folds, grid, models, rounds, sample


def updates(d, entry):
    by_round = {}
    for i, r in enumerate(entry["r"]):
        by_round.setdefault(r, []).append(i)
    rows = []
    for r, start, _, x, _ in rounds(d):
        if r not in by_round:
            continue
        active = (x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)
        taps = np.flatnonzero(active.any(1))
        stop = taps[0] if len(taps) else len(x)
        for i in by_round[r]:
            t = entry["age"][i]
            u = entry["u"][i]
            assert start + t == entry["tick"][i]
            for lag in range(0, 65, 16):
                at = t + lag
                if at >= stop or x[at, u, 0] <= 0 or not (x[at, :5, 0] > 0).any():
                    break
                rows.append((i, lag, x[at - 32 : at + 1].copy()))
    ids, lag, pose = map(np.array, zip(*rows, strict=True))
    out = {k: v[ids] for k, v in entry.items()}
    for k in ("tick", "age", "elapsed"):
        out[k] += lag
    np.testing.assert_array_equal(out["x"][lag == 0], pose[lag == 0])
    out["x"] = pose
    return ids, lag, out


def main():
    b, d, src, n, _ = data()
    entry = dict(sample(d))[200]
    ids, lag, o = updates(d, entry)
    r = entry["r"]
    delay = entry["delay"]
    y = delay <= 128
    assert np.array_equal(ids[lag == 0], np.arange(len(r)))
    assert (delay[ids] > lag).all()
    z = models(d, o)
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    rows = []
    rates = []
    for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
        assert not tr[te, np.arange(len(r))].any()
        history = {name: np.full(len(ids), np.nan) for name in z}
        for t in np.unique(lag):
            take = lag == t
            idx = ids[take]
            rr = r[idx]
            weights = tr[:, idx] / np.bincount(rr)[rr]
            losses = {}
            for name, x in z.items():
                pen = np.full((len(tr), x.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                p = grid(x[take], y[idx] * 0.998 + 0.001, weights, pen)[te[idx], np.arange(len(idx))]
                history[name][take] = p
                losses[name] = np.c_[(p - y[idx]) ** 2]
            if t:
                entry_z = z["move"][lag == 0][idx]
                pen = np.full((len(tr), entry_z.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                p = grid(entry_z, y[idx] * 0.998 + 0.001, weights, pen)[te[idx], np.arange(len(idx))]
                losses["refit_entry"] = np.c_[(p - y[idx]) ** 2]
                losses["frozen"] = np.c_[(history["move"][lag == 0][idx] - y[idx]) ** 2]
                compare(
                    rows,
                    d,
                    rr,
                    rr >= 0,
                    t,
                    "eligible",
                    k[:-1],
                    losses,
                    [("move", tag) for tag in ("frozen", "refit_entry", "distance", "prior", "raw")],
                    ["by_deadline"],
                )
        for name, pred in history.items():
            assert np.isfinite(pred).all()
            for cutoff in (0.5, 0.7):
                for last in (0, 32, 64):
                    hits = np.flatnonzero((lag <= last) & (pred >= cutoff))
                    ix, first = np.unique(ids[hits], return_index=True)
                    selected = hits[first]
                    lead = delay[ix] - lag[selected]
                    good = y[ix]
                    rates.append(
                        dict(
                            split=k[:-1],
                            model=name,
                            threshold=cutoff,
                            last=last,
                            approaches=len(r),
                            starts=y.sum(),
                            alerts=len(ix),
                            hits=good.sum(),
                            false_alerts=(~good).sum(),
                            precision=good.mean() if len(ix) else np.nan,
                            recall=good.sum() / y.sum(),
                            median_ticks=np.median(lead[good]) if good.any() else np.nan,
                            hits_32plus=(good & (lead >= 32)).sum(),
                        )
                    )
    for name, values in [("tapupdate", rows), ("tapupdaterates", rates)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
