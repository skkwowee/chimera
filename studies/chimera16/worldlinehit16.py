"""First directed damage through one second after a preplant opener. Development only."""

import numpy as np
import pandas as pd
from worldopenhandoff16 import OUT, fit, main


def compare(d, now, age, k, stop, e, a, b, eligible, new, base, probes, *, extension=None, all_pairs=False):
    n = len(d)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    event = np.full((n, 10, 10), 99)
    history = np.zeros((n, 10, 3))
    for h, (r, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        valid = (s >= 0) & (s < 10)
        use = (
            valid
            & (v >= 0)
            & (v < 10)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (dt > 0)
            & (dt <= min(64, stop[h]))
            & (tick < plant)
        )
        np.minimum.at(event[h], (s[use], v[use]), dt[use])
        for col, flag in enumerate(((kind == 2) & (gun == 1), kind == 3, (kind == 0) & (gun == 1) & (hp > 0))):
            sel = valid & flag & (dt > -32) & (dt <= 0)
            np.maximum.at(history[h, :, col], s[sel], np.exp(dt[sel] / 16))
    if all_pairs:
        assert extension is not None
        eligible = np.ones(len(e), bool)
    g = e[eligible]
    src = a[eligible]
    dst = b[eligible]
    first = event[g, src, dst]
    line = new[eligible]
    open_line = line < 99
    hit = first < 99
    after = hit & (first > line)
    same = hit & (first == line)
    before = hit & open_line & (first < line)
    missed = hit & ~open_line
    assert (after + same + before + missed == hit).all() and open_line.sum() == 841
    print("hits,after,same,before,without", hit.sum(), after.sum(), same.sum(), before.sum(), missed.sum())
    z = np.c_[base[eligible], probes[eligible, 0, :2].reshape(len(g), -1), now[g, src, 5] / 100, now[g, dst, 5] / 100]
    cues = np.c_[history[g, src], history[g, dst]]
    if extension is not None:
        return extension(d, k, g, src, dst, first, open_line, np.c_[z, cues])
    series = d.series.to_numpy()[g]
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[g], return_inverse=True)[1])]:
        masks = [(~np.isin(series, series[fold == f]), fold == f) for f in np.unique(fold)]
        for name, x in [("motion", z), ("history", np.c_[z, cues])]:
            opening = fit(x, open_line, fold, series)
            pos = [(tr & open_line, te) for tr, te in masks]
            neg = [(tr & ~open_line, te) for tr, te in masks]
            for endpoint, y in [("strict", after), ("any", hit)]:
                direct = fit(x, y, fold, series)
                staged = opening * fit(x, y, fold, series, masks=pos)
                if endpoint == "any":
                    staged += (1 - opening) * fit(x, y, fold, series, masks=neg)
                for model, p in [("direct", direct), ("staged", staged)]:
                    loss = (p - y) ** 2
                    diff = loss - (direct - y) ** 2
                    sums = np.bincount(ids, weights=diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                    # Highest score per round, ties broken by fixed slot order.
                    rank = np.lexsort((dst, src, -p, g))
                    pick = rank[np.r_[True, np.diff(g[rank]) != 0]]
                    assert len(pick) == n
                    call = pick[p[pick] >= 0.1]
                    good = call[y[call]]
                    rows.append(
                        dict(
                            split=split,
                            features=name,
                            endpoint=endpoint,
                            model=model,
                            rounds=n,
                            pairs=len(g),
                            opens=open_line.sum(),
                            after=after.sum(),
                            same=same.sum(),
                            before=before.sum(),
                            without=missed.sum(),
                            positive=y.sum(),
                            brier=loss.mean(),
                            delta=diff.mean(),
                            low=lo,
                            high=hi,
                            calls=len(call),
                            expected=p[call].sum(),
                            hits=len(good),
                            false=len(call) - len(good),
                            quarter=(first[good] >= 16).sum(),
                            half=(first[good] >= 32).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldlinehit16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare)
