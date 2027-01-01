"""Separate injured ally firing history from any other live ally's history."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekhurtturn16 import OUT, choice, cohort


def main():
    d, teams, pair, s, u, a, b, z, hit, _, y, start, mid_error, log, mid = cohort()
    assert len(y) == 7370 and hit.sum() == 718
    ids = np.where(hit)[0]
    events = []
    for l in ids:
        row = d.iloc[u[l]]
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, who, victim, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick
        damage = (
            (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (victim >= 0)
            & (victim < 10)
            & (who >= 0)
            & (who < 10)
            & (who // 5 != victim // 5)
        )
        take = damage & (who == b[l]) & (dt > 0) & (dt <= 16)
        first = dt[take].min()
        victims = np.unique(victim[take & (dt == first)])
        if len(victims) != 1:
            continue
        v = victims[0]
        assert v != a[l] and v // 5 == a[l] // 5
        alive = mid[u[l], :, 5] > 0
        others = [p for p in range(10) if p // 5 == v // 5 and p not in [v, a[l]] and alive[p]]

        def fire(p, dt=dt, kind=kind, gun=gun, who=who, first=first):
            shots = dt[(kind == 2) & (gun == 1) & (who == p)]
            return [
                np.any((shots >= first - 16) & (shots < first)),
                np.any(shots == first),
                np.any((shots > first) & (shots <= 16)),
                np.any((shots > 16) & (shots <= 32)),
                np.any((shots > 32) & (shots <= 64)),
            ]

        pre, same, post, during, late = fire(v)
        peer = fire(others[0]) if others else [False] * 5
        reply = damage & (who == v) & (victim == b[l]) & (dt > first)
        events.append(
            dict(
                idx=l,
                first=first,
                dead=not alive[v],
                peer=bool(others),
                pre=pre,
                same=same,
                post=post,
                during=during,
                late=late,
                confirmed=np.any(reply & (dt <= 16)),
                peer_pre=peer[0],
                peer_same=peer[1],
                peer_post=peer[2],
                self_fire=np.any((who == a[l]) & (kind == 2) & (gun == 1) & (dt > 0) & (dt <= 16)),
            )
        )
    f = pd.DataFrame(events)
    f["turn"] = y[f.idx]
    live = ~f.dead
    quiet = live & ~f.pre & ~f.same & ~f.post
    rows = []
    for name, mask in [
        ("dead_by16", f.dead),
        ("already_firing", live & f.pre),
        ("same_tick_only_prior", live & ~f.pre & f.same),
        ("new_shot", live & ~f.pre & ~f.same & f.post),
        ("quiet", quiet),
        ("quiet_then_during", quiet & f.during),
        ("quiet_then_late", quiet & ~f.during & f.late),
        ("confirmed", live & f.confirmed),
    ]:
        g = f[mask]
        rows.append(
            dict(
                group=name,
                n=len(g),
                turns=g.turn.sum(),
                rounds=len(np.unique(u[g.idx])),
                post=g.post.sum(),
                confirmed=g.confirmed.sum(),
            )
        )
    table = pd.DataFrame(rows)
    assert table.n[:5].sum() == len(f)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekreturnturn16_counts.csv", index=False)
    f = f[live & f.peer]
    ids = f.idx.to_numpy()
    r = u[ids]
    series = np.unique(s[ids], return_inverse=True)[1]
    truth = y[ids]
    base = np.column_stack(
        [
            np.ones(len(ids)),
            z[ids],
            f["first"] / 16,
            f.self_fire,
            (start[ids] - mid_error[ids]) / 30,
            mid_error[ids] / 45,
        ]
    )
    draws = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    results = []
    for name, fold in [("series", series % 5), ("map", d["map"].to_numpy()[r]), ("team", pair[r])]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if name == "team":
                tr &= teams.map(set(teams.iloc[r[te]].explode()).isdisjoint).to_numpy()[r]
            assert tr.any() and not np.isin(series[tr], series[te]).any()
            masks.append((tr, te))
        losses = {}
        for key, cols in [
            ("base", []),
            ("peer", ["peer_pre", "peer_same", "peer_post"]),
            ("victim", ["pre", "same", "post"]),
        ]:
            design = np.column_stack([base[:, :-2], f[cols].to_numpy(float), base[:, -2:]])
            pred = choice(np.stack([design * 0, design], 1), truth, np.ones(len(ids)), masks)[:, 1]
            losses[key] = (pred - truth) ** 2
        for ref in ["base", "peer"]:
            delta = losses["victim"] - losses[ref]
            boot = np.bincount(series, weights=delta)[draws].sum(1) / np.bincount(series)[draws].sum(1)
            top = np.argsort(-pred)[:50]
            results.append(
                dict(
                    split=name,
                    ref=ref,
                    n=len(ids),
                    events=truth.sum(),
                    brier=losses["victim"].mean(),
                    baseline=losses[ref].mean(),
                    delta=delta.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    correct50=truth[top].sum(),
                    mean50=pred[top].mean(),
                )
            )
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekhurtturn16_scores.csv")
    assert old.n.dropna().eq(len(y)).all() and old.events.dropna().eq(y.sum()).all()
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(OUT / "worldrelaypeekreturnturn16_scores.csv", index=False)


if __name__ == "__main__":
    main()
