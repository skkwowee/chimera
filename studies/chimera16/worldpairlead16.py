"""Lead to first pair damage and responder discharge. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldutilityid16 import OUT, fit, run


def timing(d, delay, actor, enemy):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(d)
    last = np.zeros((n, 10), bool)
    fired = np.zeros_like(last)
    hurt, shot = np.full((2, n), 999)
    ties = np.zeros(n, bool)
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t - 32
        k = s[(dt == -32) & (kind == 1)].item()
        assert 0 <= k < 10 and not enemy[j, k]
        fire = (kind == 2) & (gun == 1) & (s >= 0) & (s < 10)
        damage = (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (s < 10) & (v >= 0) & (v < 10)
        recent = damage & (dt > -64) & (dt <= 0)
        last[j, s[recent & (v == k)]] = True
        last[j, v[recent & (s == k)]] = True
        fired[j, s[fire & (dt > -16) & (dt <= 0)]] = True
        if actor[j] == 10:
            continue
        assert enemy[j, actor[j]] and 1 <= delay[j] <= 320
        first = damage & (dt > 0) & (dt <= delay[j])
        forward = first & (s == actor[j]) & (v == k)
        reverse = first & (s == k) & (v == actor[j])
        pair = forward | reverse
        if pair.any():
            hurt[j] = dt[pair].min()
            ties[j] = (forward & (dt == hurt[j])).any() and (reverse & (dt == hurt[j])).any()
        discharge = fire & (s == actor[j]) & (dt > 0) & (dt <= delay[j])
        if discharge.any():
            shot[j] = dt[discharge].min()
    return last, fired, hurt, shot, ties


def study(d, x, u, i, delay, actor, enemy, ids, sample, order, split, masks, *, rows, cache):
    if not cache:
        cache.extend(timing(d, delay, actor, enemy))
    last, fired, hurt, shot, ties = cache
    n = len(d)
    r = np.arange(n)
    keys = d.kill_row.to_numpy()
    valid = actor < 10
    a = actor.clip(max=9)
    fresh = valid & ~last[r, a] & (hurt < 999)
    timely = fresh & (hurt >= 32)
    quiet = timely & ~fired[r, a] & (shot >= 32) & (shot < 999)
    targets = dict(trade=valid, death=valid & (delay >= 32), damage=timely, quiet=quiet)
    if split == "series":
        print(
            "trades, missing pair, ties, lethal tick, prior pair, missing shot",
            valid.sum(),
            (valid & (hurt == 999)).sum(),
            ties.sum(),
            (valid & (hurt == delay)).sum(),
            (valid & last[r, a]).sum(),
            (valid & (shot == 999)).sum(),
        )
        print({k: v.sum() for k, v in targets.items()}, flush=True)
    scores = {}
    thresholds = {}
    for name, target in targets.items():
        y = np.where(target, actor, 10)
        p = fit(x, u, i, y, masks)
        assert not p[:, :10][~enemy].any()
        scores[name] = p
        cut = np.full(n, np.nan)
        for tr, te in masks:
            inner = [(tr, ~tr)] + [(tr & (ids % 3 != j), tr & (ids % 3 == j)) for j in range(3)]
            assert all(not np.intersect1d(ids[t], ids[v]).size for t, v in inner)
            oof = fit(x, u, i, y, inner)
            np.testing.assert_allclose(oof[te], p[te], atol=1e-6)
            labels = np.unique(keys[tr], return_inverse=True)[1]
            peaks = np.zeros(labels.max() + 1)
            np.maximum.at(peaks, labels, oof[tr, :10].max(1))
            cut[te] = np.quantile(peaks, 0.90)
        assert np.isfinite(cut).all()
        thresholds[name] = cut
    cache_baseline = {}
    for name, p in scores.items():
        top = p[:, :10].argmax(1)
        conf = p[r, top]
        correct = actor == top
        for gate, allowed in [
            ("all", np.ones(n, bool)),
            ("fresh", ~last[r, top]),
            ("quiet", ~last[r, top] & ~fired[r, top]),
        ]:
            # Keep the chosen name fixed. Gates use past observations only.
            for policy in ("replay", "first", "nested"):
                if policy == "replay":
                    ranked = np.argsort(-conf, kind="stable")
                    pool = ranked[allowed[ranked]]
                    sel = pool[np.sort(np.unique(keys[pool], return_index=True)[1])[:150]]
                    assert len(sel) == 150
                else:
                    pool = order[(allowed & (conf >= (thresholds[name] if policy == "nested" else 0.2)))[order]]
                    sel = pool[np.unique(keys[pool], return_index=True)[1]]
                assert len(np.unique(keys[sel])) == len(sel)
                ok = sel[correct[sel]]
                good = ok[timely[ok]]
                record = np.zeros(n)
                record[good] = 1
                if name == "trade" and gate == "all":
                    cache_baseline[policy] = record
                diff = np.bincount(ids, weights=record - cache_baseline[policy])
                lo, hi = np.quantile(diff[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        gate=gate,
                        policy=policy,
                        n=len(sel),
                        excluded=(~allowed).sum(),
                        expected=conf[sel].sum(),
                        target_hits=targets[name][ok].sum(),
                        correct=len(ok),
                        false_names=len(sel) - len(ok),
                        death_half=(delay[ok] >= 32).sum(),
                        prior=last[ok, a[ok]].sum(),
                        missing=(hurt[ok] == 999).sum(),
                        hurt_half=len(good),
                        hurt_second=(hurt[good] >= 64).sum(),
                        quiet_half=quiet[ok].sum(),
                        positive_rounds=len(np.unique(keys[timely])),
                        delta=diff.sum(),
                        low=lo,
                        high=hi,
                    )
                )
        print(split, name, flush=True)


if __name__ == "__main__":
    rows = []
    run(extension=partial(study, rows=rows, cache=[]))
    pd.DataFrame(rows).to_csv(OUT / "worldpairlead16_scores.csv", index=False, float_format="%.10f")
