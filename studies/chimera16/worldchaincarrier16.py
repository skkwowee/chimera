"""Kill-clock inventory, site routes and living carrier controls. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldchainwin16 import OUT, main, study, train, winner
from worldpreaim16 import ROOT, fit
from worldsiteaccess16 import distances, features


def possession(d, k, now):
    c4 = np.zeros((len(d), 10), bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT.parent / "crocoiteeuclasegaleitems" / f"{series}_{demo}.npz") as z:
            keys = pd.MultiIndex.from_arrays([z[j] for j in ("r", "t", "p", "w")])
            frame = d.iloc[ix]
            take = keys.get_indexer(pd.MultiIndex.from_arrays([frame.kill_row, frame.kill_tick, k[ix], frame.fallen]))
            assert (take >= 0).all()
            np.testing.assert_array_equal(z["hp"][take, 1], now[ix, :, 5])
            c4[ix] = z["inv"][take, 1, :, 0] > 0
    assert not c4[:, 5:].any() and c4.sum(1).max() == 1
    return c4


def evaluate(d, x, event, win, series, ids, sample, w, *, now, k, extension=None):
    n = len(d)
    row = np.arange(n)
    c4 = possession(d, k, now)
    has = c4.any(1)
    live = now[:, :, 5] > 0
    assert not (c4 & ~live).any()
    t = live & (np.arange(10) < 5)
    carrier = c4.argmax(1)
    peer = rotate(t)[row, carrier]
    choice = has & (t.sum(1) > 1)
    assert (peer[choice] != carrier[choice]).all() and t[row[has], peer[has]].all()
    print("carried, choice", has.sum(), choice.sum(), flush=True)
    route, line = distances(d, now)
    access = np.column_stack(features(route))

    def block(a):
        home = route[row, a].argmax(1)
        near = route[row, a, home]
        v = route[row, :, home]
        support = t & (np.arange(10) != a[:, None])
        gap = np.exp(-np.linalg.norm(now[:, :, :3] - now[row, a, None, :3], axis=2) / 600)
        ct = live & ~t
        return (
            np.c_[
                near,
                route[row, a, 1 - home],
                near - v[:, 5:].max(1),
                (v * support).max(1),
                (gap * support).max(1),
                (gap * ct).max(1),
                ((v > near[:, None]) & support).sum(1) / 4,
            ]
            * has[:, None]
        )

    real = block(carrier)
    wrong = block(peer)
    np.testing.assert_array_equal(real[~choice], wrong[~choice])
    zero = np.zeros_like(real)
    bank = dict(
        line=np.c_[np.column_stack(features(line)), has * 0, zero],
        wrong_site=np.c_[np.column_stack(features(route, True)), has * 0, zero],
        base=np.c_[access * 0, has * 0, zero],
        route=np.c_[access, has * 0, zero],
        status=np.c_[access, has, zero],
        carrier=np.c_[access, has, real],
        swap=np.c_[access, has, wrong],
    )
    plant = ((d.plant_tick <= d.kill_tick + 960) & (d.plant_tick <= d.round_end)).to_numpy(copy=True)
    assert (d.plant_tick > d.kill_tick).all()
    if extension is not None:
        return extension(d, x, event, win, series, ids, sample, w, now, k, bank["carrier"], plant, c4, line, route)
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for task, target in [("winner", win), ("plant", plant)]:
            loss = {}
            for name, extra in bank.items():
                raw = np.c_[x, extra]
                if task == "winner":
                    p = np.full(n, np.nan)
                    for f in np.unique(fold):
                        te = fold == f
                        tr = ~np.isin(series, series[te])
                        p[te] = train(raw, np.zeros((n, 2)), win, event, tr, te, direct_seeds=True).mean(1)
                else:
                    p = fit(np.c_[np.ones(n), raw], target, fold, series)
                assert np.isfinite(p).all()
                loss[name] = (p - target) ** 2
            for group, mask in [("all", np.ones(n, bool)), ("choice", choice)]:
                wt = w * mask
                count = np.bincount(ids, weights=wt)
                for name, ref in [
                    ("route", "line"),
                    ("route", "wrong_site"),
                    ("line", "base"),
                    ("wrong_site", "base"),
                    ("base", "base"),
                    ("route", "base"),
                    ("status", "route"),
                    ("carrier", "status"),
                    ("carrier", "swap"),
                    ("carrier", "base"),
                    ("swap", "status"),
                ]:
                    diff = loss[name] - loss[ref]
                    sums = np.bincount(ids, weights=wt * diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            n=mask.sum(),
                            carried=has[mask].sum(),
                            model=name,
                            ref=ref,
                            brier=np.average(loss[name], weights=wt),
                            delta=np.average(diff, weights=wt),
                            low=lo,
                            high=hi,
                        )
                    )
            print(split, task, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldchaincarrier16_scores.csv", index=False, float_format="%.10f")


def bridge(d, k, now, *args):
    return winner(d, k, now, *args, extension=partial(evaluate, now=now, k=k))


if __name__ == "__main__":
    main(extension=partial(study, winner=bridge))
