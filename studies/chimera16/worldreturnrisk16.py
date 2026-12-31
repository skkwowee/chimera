"""At an eligible gun kill, estimate trade risk and covering angles. Spectator development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldpreaim16 import fit
from worldreturnangle16 import OUT, degrees, load, rays


def run():
    d, _, now, k, age, enemy, fire, y, delay = load()
    n = len(d)
    r = np.arange(n)
    assert np.array_equal(y < 10, delay <= 320)
    ally = (now[:, :, 5] > 0) & ~enemy
    peer = rotate(ally)[r, k]
    assert np.array_equal(peer != k, ally.sum(1) > 1)
    wall, fog = rays(d, now, age / 64)
    clear = wall & ~fog & (now[:, :, 14, None] < 0.1)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    aim = clear * np.exp(-degrees(now) / 16) * ready[:, :, None]
    xyz = now[:, :, :3]
    near = np.exp(-np.linalg.norm(xyz - xyz[r, k, None], axis=2) / 600)
    parts = [np.ones(n), age / 6400, k >= 5, now[r, k, 5] / 100, now[r, k, 7] / 5000, ready[r, k], fire[r, k]]
    for mask in (enemy, ally):
        parts.extend(
            [
                mask.sum(1),
                (mask * now[:, :, 5]).sum(1) / 100,
                (mask * now[:, :, 7]).sum(1) / 5000,
                (mask * fire).max(1),
                (mask * near * (np.arange(10) != k[:, None])).max(1),
            ]
        )
    base = np.column_stack(parts)

    def risk(j):
        inc = aim[r, :, j] * enemy
        out = aim[r, j] * enemy
        return np.c_[
            (clear[r, :, j] * enemy).sum(1), inc.max(1), out.max(1), (inc * (1 - out)).max(1), (inc * fire).max(1)
        ]

    supporting = ally & (np.arange(10) != k[:, None])
    # Enemy viewpoint, azimuth separation between original killer and covering ally.
    delta = xyz[:, None, :, :2] - xyz[:, :, None, :2]
    unit = delta / np.linalg.norm(delta, axis=3, keepdims=True).clip(1)
    width = (1 - (unit * unit[r, :, k][:, :, None, :]).sum(3)).clip(0, 2) / 2
    support = aim.transpose(0, 2, 1) * supporting[:, None, :] * enemy[:, :, None]
    top = support.max(2)
    wide = (support * width).max(2)
    threat = aim[r, :, k] * enemy
    perm = np.where(enemy, rotate(enemy), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), perm.shape))

    def link(v):
        return np.c_[v.max(1), (v * threat).max(1), ((1 - v) * threat).max(1)]

    exposed = np.c_[base, risk(k)]
    cover = np.c_[exposed, link(top)]
    bank = dict(
        base=base,
        sight=np.c_[base, risk(k)[:, 0]],
        peer=np.c_[base, risk(peer)],
        exposed=exposed,
        cover=cover,
        wide=np.c_[cover, link(wide)],
        wrong=np.c_[exposed, link(top[r[:, None], perm]), link(wide[r[:, None], perm])],
    )
    pairs = [
        ("base", "base"),
        ("peer", "base"),
        ("exposed", "base"),
        ("sight", "base"),
        ("exposed", "sight"),
        ("exposed", "peer"),
        ("cover", "exposed"),
        ("wide", "cover"),
        ("wide", "wrong"),
        ("wide", "exposed"),
        ("wrong", "exposed"),
    ]
    groups = [("all", np.ones(n, bool)), ("choice", (peer != k) & (enemy.sum(1) >= 2))]
    score(d, bank, delay, pairs, groups, [(1, 1), (1, 5), (32, 5)], "worldreturnrisk16_scores.csv")


def score(d, bank, delay, pairs, groups, windows, output):
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    assert names.str.len().eq(2).all()
    order = np.lexsort((d.kill_tick.to_numpy(), d.kill_row.to_numpy()))
    rows = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                blocked = set(names[te].explode())
                tr &= names.map(blocked.isdisjoint).to_numpy()
                assert blocked.isdisjoint(names[tr].explode())
            masks.append((tr, te))
        for lower, sec in windows:
            target = (delay >= lower) & (delay <= 64 * sec)
            pred = {name: fit(a, target, fold, series, masks=masks) for name, a in bank.items()}
            assert all(np.isfinite(p).all() for p in pred.values())
            for name, ref in pairs:
                p = pred[name]
                loss = (p - target) ** 2
                diff = loss - (pred[ref] - target) ** 2
                for group, mask in groups:
                    count = np.bincount(ids, weights=mask)
                    sums = np.bincount(ids, weights=diff * mask)
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    candidates = order[(mask & (p >= 0.5))[order]]
                    calls = candidates[np.unique(d.kill_row.to_numpy()[candidates], return_index=True)[1]]
                    hits = calls[target[calls]]
                    rows.append(
                        dict(
                            split=split,
                            seconds=sec,
                            min_tick=lower,
                            group=group,
                            n=mask.sum(),
                            model=name,
                            ref=ref,
                            brier=loss[mask].mean(),
                            delta=diff[mask].mean(),
                            low=lo,
                            high=hi,
                            expected=p[mask].mean(),
                            observed=target[mask].mean(),
                            rounds=d.kill_row[mask].nunique(),
                            positive_rounds=d.kill_row[mask & target].nunique(),
                            calls=len(calls),
                            forecast_hits=p[calls].sum(),
                            hits=len(hits),
                            false_calls=len(calls) - len(hits),
                            half_second=(delay[hits] >= 32).sum(),
                            median_lead=np.median(delay[hits]) / 64 if len(hits) else -1,
                        )
                    )
            print(split, sec, flush=True)
    pd.DataFrame(rows).to_csv(OUT / output, index=False, float_format="%.10f")


if __name__ == "__main__":
    run()
