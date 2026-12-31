"""First exchange and conditional trade conversion. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldpairlead16 import OUT, fit, run, timing
from worldpreaim16 import ROOT


def labels(d, actor, delay, enemy):
    last, _, hurt, _, _ = timing(d, delay, actor, enemy)
    n = len(d)
    r = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    end = np.zeros(n, int)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as z:
            bounds = dict(zip(zip(z["r"], z["t"], strict=True), z["remaining"], strict=True))
            end[ix] = [bounds[key] for key in zip(d.kill_row.iloc[ix], d.kill_tick.iloc[ix], strict=True)]
    stamp = np.full((n, 10), 999)
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t - 32
        k = s[(dt == -32) & (kind == 1)].item()
        death = dt[(kind == 1) & (v == k) & (dt > 0)]
        limit = min(320, end[j] - 32, death.min(initial=999))
        ok = (dt > 0) & (dt <= limit) & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (v >= 0) & (s < 10) & (v < 10)
        for a, b in [(s, v), (v, s)]:
            pair = ok & (b == k)
            np.minimum.at(stamp[j], a[pair], dt[pair])
    stamp[~enemy] = 999
    valid = actor < 10
    np.testing.assert_array_equal(stamp[r[valid], actor[valid]], hurt[valid])
    eligible = (stamp >= 32) & (stamp <= 320) & ~last
    target = np.where(valid & eligible[r, actor.clip(max=9)], actor, 10)
    assert (target < 10).sum() == 1215

    def first(z):
        earliest = z.min(1)
        ties = ((z == earliest[:, None]).sum(1) > 1) & (earliest < 999)
        who = np.where(earliest < 999, z.argmin(1), 10)
        assert ((target == 10) | (who < 10)).all()
        unique = (who < 10) & ~ties
        print(
            "exchanges, ties, same trade, same timely, different timely, same lethal tick",
            (who < 10).sum(),
            ties.sum(),
            (unique & (who == actor)).sum(),
            (unique & (who == target)).sum(),
            (unique & (target < 10) & (who != target)).sum(),
            (unique & (who == actor) & (earliest == delay)).sum(),
            flush=True,
        )
        return who

    return last, target, first(stamp), first(np.where(eligible, stamp, 999))


def stages(x, u, i, y, first, available, masks, enemy, *, forecast_only=False):
    # Every live opponent is a possible first participant. Only observed branches train the second stage.
    p = fit(x, u, i, first, masks)
    correct = first[u] == i
    assert correct.sum() == (first < 10).sum()
    g, j = np.where(available[u])
    lookup = np.full(enemy.shape, -1)
    lookup[u, i] = np.arange(len(u))
    candidate = lookup[u[g], j]
    same = j == i[g]
    attributes = x[g][:, [4, 5, 7, 8, 10, 12, 13, 15, 16, 19, 20, 21]]
    z = np.c_[x[candidate], same, attributes, attributes * same[:, None]]
    branch = [(tr[u] & correct, te[u]) for tr, te in masks]
    conditional = fit(z, g, j, y[u], branch)
    out = np.zeros_like(p)
    out[:, 10] = p[:, 10]
    np.add.at(out, u, conditional * p[u, i, None])
    np.testing.assert_allclose(out.sum(1), 1)
    pool = np.zeros_like(enemy)
    pool[u, i] = True
    peer = rotate(pool)[u, i]
    swapped = np.zeros_like(out)
    swapped[:, 10] = p[:, 10]
    np.add.at(swapped, u, conditional * p[u, peer, None])
    np.testing.assert_allclose(swapped.sum(1), 1)
    if forecast_only:

        def transitions(a):
            mass = p[u, a]
            trade = np.bincount(u, weights=mass * (1 - conditional[:, 10]), minlength=len(p))
            same_mass = np.bincount(u, weights=mass * conditional[np.arange(len(u)), i], minlength=len(p))
            assert (same_mass <= trade + 1e-9).all() and (trade <= 1 - p[:, 10] + 1e-9).all()
            return np.c_[1 - p[:, 10], trade, trade - same_mass]

        actual, wrong = transitions(i), transitions(peer)
        np.testing.assert_allclose(actual[:, 1], 1 - out[:, 10], atol=1e-9)
        np.testing.assert_allclose(wrong[:, 1], 1 - swapped[:, 10], atol=1e-9)
        return actual, wrong
    return out, p, conditional[np.flatnonzero(correct)], swapped


def study(d, x, u, i, delay, actor, enemy, ids, sample, order, split, masks, *, cache, rows):
    if not cache:
        cache.extend(labels(d, actor, delay, enemy))
    last, y, first, fresh = cache
    n = len(y)
    r = np.arange(n)
    available = enemy & ~last
    use = available[u, i]
    keys = d.kill_row.to_numpy()
    direct = fit(x, u, i, y, masks)
    gated = fit(x[use], u[use], i[use], y, masks)
    bank = dict(direct=direct, gated=gated)
    for name, label in [("any", first), ("fresh", fresh)]:
        if name == "any":
            xx, uu, ii = x, u, i
        else:
            xx, uu, ii = x[use], u[use], i[use]
        out, prob, q, swapped = stages(xx, uu, ii, y, label, available, masks, enemy)
        bank[name] = out
        if name == "any":
            bank["swap"] = swapped
            anon = fit(x[use], u[use], i[use], y, [(tr & (label < 10), te) for tr, te in masks])
            anon *= 1 - prob[:, 10, None]
            anon[:, 10] += prob[:, 10]
            np.testing.assert_allclose(anon.sum(1), 1)
            bank["anonymous"] = anon
        ix = np.flatnonzero(label < 10)
        np.testing.assert_array_equal(uu[label[uu] == ii], ix)
        print(
            split,
            name,
            "stage 1 expected/actual, conditional expected/actual",
            (1 - prob[:, 10]).sum(),
            len(ix),
            (1 - q[:, 10]).sum(),
            (y < 10).sum(),
            flush=True,
        )
    for name, ref in [
        ("direct", "direct"),
        ("swap", "gated"),
        ("anonymous", "gated"),
        ("any", "swap"),
        ("any", "anonymous"),
        ("gated", "direct"),
        ("any", "direct"),
        ("any", "gated"),
        ("fresh", "direct"),
        ("fresh", "gated"),
        ("fresh", "any"),
    ]:
        p = bank[name]

        def loss(a, y=y):
            return dict(
                joint=-np.log(a[r, y]), brier=(1 - a[:, 10] - (y < 10)) ** 2, multi=(a * a).sum(1) + 1 - 2 * a[r, y]
            )

        top = p[:, :10].argmax(1)
        conf = p[r, top]
        rank = np.argsort(-conf, kind="stable")
        replay = rank[np.sort(np.unique(keys[rank], return_index=True)[1])[:150]]
        pool = order[conf[order] >= 0.2]
        calls = pool[np.unique(keys[pool], return_index=True)[1]]
        assert (conf[replay] > 0).all()
        for metric, v in loss(p).items():
            diff = v - loss(bank[ref])[metric]
            sums = np.bincount(ids, weights=diff)
            count = np.bincount(ids)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    metric=metric,
                    n=n,
                    loss=v.mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    expected=(1 - p[:, 10]).sum(),
                    observed=(y < 10).sum(),
                    correct=(top == y).sum(),
                    replay_hits=(top[replay] == y[replay]).sum(),
                    replay_expected=conf[replay].sum(),
                    calls=len(calls),
                    hits=(top[calls] == y[calls]).sum(),
                    false_calls=(top[calls] != y[calls]).sum(),
                    call_expected=conf[calls].sum(),
                )
            )


if __name__ == "__main__":
    rows = []
    run(extension=partial(study, cache=[], rows=rows))
    pd.DataFrame(rows).to_csv(OUT / "worldpairstage16_scores.csv", index=False, float_format="%.10f")
