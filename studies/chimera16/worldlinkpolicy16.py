"""Specificity and direction of first calls. Development spectator only."""

import numpy as np
import pandas as pd
from worldlinkorder16 import OUT, fit, joint, run

GRID = np.r_[np.arange(1, 41) / 50, np.inf]


def optimize(tr, score, hit, rounds, tick, grid=GRID):
    # Flatten in clock order, preferring the larger probability at simultaneous crossings.
    seq = np.flatnonzero(tr)
    seq = seq[np.lexsort((tick[seq], rounds[seq]))]
    keys = np.unique(rounds[seq], return_inverse=True)[1]
    n = keys.max() + 1
    rank = 2 * np.arange(len(seq))
    prefer = score[seq].argmax(1)
    correct = np.r_[np.take_along_axis(hit[seq], np.c_[prefer, 1 - prefer], axis=1).ravel(), False]
    sentinel = len(correct) - 1
    fronts = []
    for side in [0, 1]:
        bins = np.searchsorted(grid, score[seq, side], side="right")
        first = np.full((len(grid) + 1, n), sentinel)
        np.minimum.at(first, (bins, keys), rank + (prefer != side))
        fronts.append(np.minimum.accumulate(first[::-1], axis=0)[::-1][1:])
    good = np.empty((len(grid), len(grid)), int)
    bad = np.empty_like(good)
    for j, v in enumerate(fronts[0]):
        at = np.minimum(v, fronts[1])
        good[j] = correct[at].sum(1)
        bad[j] = (at < sentinel).sum(1) - good[j]
    for model in ("shared", "separate"):
        feasible = bad <= n // 20
        if model == "shared":
            feasible &= np.eye(len(grid), dtype=bool)
        a, b = np.where(feasible)
        choice = np.lexsort((-a, -b, np.abs(a - b), bad[a, b], -good[a, b]))[0]
        j, h = a[choice], b[choice]
        yield model, grid[[j, h]], good[j, h], bad[j, h]


def apply(mask, score, cut, rounds, tick):
    valid = score >= cut
    ix = np.flatnonzero(mask & valid.any(1))
    ix = ix[np.lexsort((tick[ix], rounds[ix]))]
    take = ix[np.unique(rounds[ix], return_index=True)[1]]
    side = np.where(valid[take], score[take], -1).argmax(1)
    return take, side


def casualty(d, k, y, lag):
    side = np.full(len(k), 2)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for j in np.flatnonzero(lag >= 32):
        key = d.trigger_row.iloc[j]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, _, victim, _, kind, _ = log[lo:hi].T
        v = victim[(stamp == d.trigger_tick.iloc[j] + lag[j]) & (kind == 1)]
        if len(v) == 1 and 0 <= v[0] < 10:
            side[j] = int(v[0] // 5 != k[j] // 5)
    match = (y < 20) & (lag >= 32)
    np.testing.assert_array_equal(side[match], y[match] // 10)
    return side


def study(d, k, past, now, enemy, r, s, z, y, lag, clear):
    n = len(y)
    target = np.where((y < 20) & (lag >= 32), y, 20)
    side = casualty(d, k, y, lag)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    tick = d.trigger_tick.to_numpy()
    names = d.pair.str.split("|", regex=False)
    sel = s < 20
    u, i = r[sel], s[sel]
    observed = y[u] == i
    other = z[s == 20]
    np.testing.assert_array_equal(r[s == 20], np.arange(n))
    ox = np.repeat(other, 2, axis=0)
    oi = np.tile([0, 1], n)
    ox = np.c_[ox, ox * oi[:, None]]
    labels = dict(named=target // 10, event=target // 10, side=side)
    total = np.bincount(ids, weights=1 / np.bincount(rounds)[rounds])
    output = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        results = {(task, policy): [] for task in labels for policy in ["shared", "separate"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in masks)
            full = joint(z, r, s, y, masks, slots=21)
            cond = fit(z[sel], lag[u] >= 32, None, ids[u], masks=[(a[u] & observed, b[u]) for a, b in masks])
            stage = np.zeros((n, 20))
            stage[u, i] = full[u, i] * cond
            extra = joint(ox, np.repeat(np.arange(n), 2), oi, side, [(a & (y == 20), b) for a, b in masks], slots=2)
            edges = stage.reshape(n, 2, 10)
            event = edges.sum(2)
            scores = dict(named=edges.max(2), event=event, side=event + full[:, 20, None] * extra[:, :2])
            for task, p in scores.items():
                assert np.isfinite(p).all() and (p.sum(1) <= 1 + 1e-9).all()
                hit = (
                    (edges.argmax(2) + [0, 10] == target[:, None])
                    if task == "named"
                    else (labels[task][:, None] == [0, 1])
                )
                for policy, cut, g, b in optimize(tr, p, hit, rounds, tick):
                    h, j = apply(tr, p, cut, rounds, tick)
                    assert hit[h, j].sum() == g and len(h) == g + b
                    a, j = apply(te, p, cut, rounds, tick)
                    results[task, policy].append(
                        pd.DataFrame(dict(row=a, direction=j, correct=hit[a, j], expected=p[a, j]))
                    )
        for task in labels:
            for direction in [-1, 0, 1]:
                pos = labels[task] < 2 if direction < 0 else labels[task] == direction
                positive = len(np.unique(rounds[pos]))
                for policy in ["shared", "separate"]:
                    g = pd.concat(results[task, policy], ignore_index=True)
                    if direction >= 0:
                        g = g[g.direction == direction]
                    ix = g.row.to_numpy()
                    assert len(np.unique(rounds[ix])) == len(ix)
                    good = ix[g.correct.to_numpy()]
                    assert (lag[good] >= 32).all()
                    counts = np.bincount(ids[good], minlength=len(total))
                    if policy == "shared":
                        base = counts
                    diff = counts - base
                    low, high = np.quantile(100 * diff[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                    output.append(
                        dict(
                            split=split,
                            task=task,
                            direction=direction,
                            policy=policy,
                            rounds=rounds.max() + 1,
                            positive=positive,
                            calls=len(ix),
                            correct=len(good),
                            false=len(ix) - len(good),
                            expected=g.expected.sum(),
                            median_s=np.median(lag[good]) / 64 if len(good) else None,
                            delta_per100=100 * diff.sum() / total.sum(),
                            low=low,
                            high=high,
                        )
                    )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinkpolicy16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
