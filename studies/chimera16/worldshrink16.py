"""Shrink tactical blocks separately from first-kill state. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldchaincarrier16 import OUT, evaluate, fit, main, rotate, study, winner
from worldpreaim16 import degrees, rays


def exposure(d, now, k):
    wall, fog = rays(d, now, (d.kill_tick - d.round_start).to_numpy() / 64)
    live = now[:, :, 5] > 0
    clear = wall & ~fog & (now[:, :, 14, None] < 0.1)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    lock = clear * np.exp(-degrees(now) / 16) * ready[:, :, None]
    r = np.arange(len(k))
    allies = live & (np.arange(10) // 5 == k[:, None] // 5)
    enemies = live & ~allies
    peer = rotate(allies)[r, k]
    assert np.array_equal(peer != k, allies.sum(1) > 1)

    def block(j):
        incoming = lock[r, :, j] * enemies
        out = lock[r, j] * enemies
        return np.c_[incoming.max(1), out.max(1), (incoming > 0.5).sum(1), (incoming * (1 - out)).max(1)]

    return block(k), block(peer)


def run(d, x, event, win, series, ids, sample, w, now, k, base, plant, c4, line, route):
    ix = d.groupby(["series", "demo", "round"]).kill_tick.idxmin().to_numpy()
    frame = d.iloc[ix].reset_index(drop=True)
    n = len(ix)
    assert frame.kill_row.is_unique and n == 1779
    y, series, ids = win[ix], series[ix], ids[ix]
    state = np.c_[np.ones(n), x[ix, :12]]
    real, wrong = exposure(frame, now[ix], k[ix])
    blocks = dict(full=np.c_[x[ix, 12:], base[ix]], exposure=real, swap=wrong, site=base[ix])
    grid = (0.0625, 0.25, 1.0)
    rows = []
    names = frame.pair.str.split("|", regex=False)
    assert names.str.len().eq(2).all()
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(frame["map"], return_inverse=True)[1]),
        ("teams", np.unique(frame.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                blocked = set(names[te].explode())
                tr &= names.map(blocked.isdisjoint).to_numpy()
                assert blocked.isdisjoint(names[tr].explode())
            assert len(np.unique(series[tr])) >= 4
            masks.append((tr, te))
        pred = {"state": fit(state, y, fold, series, masks=masks)}
        selection = {}
        for key, extra in blocks.items():
            inputs = [state] + [np.c_[state, extra * s] for s in grid]
            pred[key] = np.full(n, np.nan)
            pred[key + "_unit"] = fit(inputs[-1], y, fold, series, masks=masks)
            choices = []
            for tr, te in masks:
                inner = np.unique(series[tr], return_inverse=True)[1] % 3
                assert len(np.unique(inner)) == 3
                loss = [np.mean((fit(a[tr], y[tr], inner, series[tr]) - y[tr]) ** 2) for a in inputs]
                best = int(np.argmin(loss))
                choices.append(best)
                pred[key][te] = fit(inputs[best], y, fold, series, masks=[(tr, te)])[te]
            selection[key] = choices
        assert all(np.isfinite(v).all() for v in pred.values())
        count = np.bincount(ids)
        assert (count > 0).all()
        for key, ref in (
            [(a, "state") for a in pred]
            + [(a, a + "_unit") for a in blocks]
            + [("exposure", "swap"), ("exposure_unit", "swap_unit")]
        ):
            p = pred[key]
            loss = (p - y) ** 2
            diff = loss - (pred[ref] - y) ** 2
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            choices = selection.get(key, [])
            rows.append(
                dict(
                    split=split,
                    n=n,
                    min_train=min(tr.sum() for tr, _ in masks),
                    folds=len(masks),
                    model=key,
                    ref=ref,
                    brier=loss.mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    expected=p.mean(),
                    observed=y.mean(),
                    off=choices.count(0),
                    pen256=choices.count(1),
                    pen16=choices.count(2),
                    unit=choices.count(3),
                )
            )
        print(split, selection, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldshrink16_scores.csv", index=False, float_format="%.10f")


def bridge(d, k, now, *args):
    return winner(d, k, now, *args, extension=partial(evaluate, now=now, k=k, extension=run))


if __name__ == "__main__":
    main(extension=partial(study, winner=bridge))
