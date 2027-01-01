"""Forecast who responds from the observed first gun damage clock."""

import numpy as np
import pandas as pd
from worldrelaypeeksecond16 import OUT, choice, damage, history, inputs, inventory, models, projections, rotate, second


def run(refresh=None, primary="role", refs=("side", "swap"), prefix="worldrelaypeekrespond16", *, landmark=None):
    d, _, s, teams, pair, _, features, i, j, _ = inputs(resources=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = projections(d, i, j, burst["count"])["path"]
    hit, lead, _ = damage(d, i, j, timing=True)
    y, stamp = second(d, i, j, hit, lead, stamp_ties=landmark is not None)
    take = hit < 40
    if landmark is not None:
        assert landmark == 32
        resolved = (stamp > 0) & (stamp <= landmark)
        print("already resolved, including ambiguous", sum(resolved), sum(resolved & (y == 40)))
        take &= ~resolved
    z, i, j, s, pair, hit, lead, y, stamp = [v[take] for v in [z, i, j, s, pair, hit, lead, y, stamp]]
    teams = teams[take].reset_index(drop=True)
    d = d[take].reset_index(drop=True)
    s = np.unique(s, return_inverse=True)[1]
    n = len(d)
    r = np.arange(n)
    a, b = i[r, hit], j[r, hit]
    clock = lead if landmark is None else np.full(n, landmark)
    assert (stamp[y < 40] > clock[y < 40]).all()
    live = np.arange(10) != d.v.to_numpy()[:, None]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, _, victim, _, kind, _ = log[lo:hi].T
        dead = (kind == 1) & (tick > row.tick) & (tick <= row.tick + clock[u]) & (victim >= 0) & (victim < 10)
        live[u, victim[dead].astype(int)] = False
    lethal = ~live[r, b]
    allowed = np.pad(live[r[:, None], i] & live[r[:, None], j], ((0, 0), (0, 1)), constant_values=True)
    allowed[r, hit] = False
    assert allowed[r, y].all()

    def role(first, second):
        reverse = (i == second[:, None]) & (j == first[:, None])
        assist = (j == first[:, None]) & ~reverse
        return [reverse, assist, i == first[:, None], j == second[:, None], i == second[:, None]]

    actual = role(a, b)
    peer = rotate(live)

    def design(flags):
        cols = [
            i // 5 == a[:, None] // 5,
            np.broadcast_to(lethal[:, None], i.shape),
            np.broadcast_to(lead[:, None] / 32, i.shape),
        ]
        for flag in flags:
            cols.extend([flag, flag * z[:, :40, 5], flag * z[:, :40, 7]])
        return np.concatenate([z[:, :, :-2], np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0))), z[:, :, -2:]], 2)

    designs = dict(side=design([]), role=design(actual), swap=design(role(peer[r, a], peer[r, b])))
    if refresh is not None:
        designs = refresh(d, i, j, lead, live, log, actual, b, designs["role"])
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        losses = {}
        for key, x in designs.items():
            p = choice(x, y, np.ones(n), masks, allowed=allowed)
            assert (p[~allowed] == 0).all()
            losses[key] = dict(joint=((p - np.eye(41)[y]) ** 2).sum(1))
            for name, category in zip(["reverse", "teammate"], actual[:2], strict=True):
                truth = np.pad(category, ((0, 0), (0, 1)))[r, y]
                prob = (p[:, :40] * category).sum(1)
                losses[key][name] = (prob - truth) ** 2
                ids = np.argsort(-prob, kind="stable")[:50]
                ok = ids[truth[ids]]
                calls.append(
                    dict(
                        split=split,
                        model=key,
                        task=name,
                        events=sum(truth),
                        dead=sum(lethal),
                        events_dead=sum(truth & lethal),
                        correct=len(ok),
                        false=50 - len(ok),
                        mean_prob=prob[ids].mean(),
                        precision=len(ok) / 50,
                        recall=len(ok) / sum(truth),
                        median_ms=np.median(stamp[ok] - clock[ok]) * 1000 / 64,
                    )
                )
        for task, err in losses[primary].items():
            for ref in refs:
                old = losses[ref][task]
                delta = err - old
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=n,
                        brier=err.mean(),
                        baseline=old.mean(),
                        delta=delta.mean(),
                        low=low,
                        high=high,
                    )
                )
    for label, df in [("scores", pd.DataFrame(rows)), ("calls", pd.DataFrame(calls))]:
        print(df.to_string(index=False))
        df.to_csv(OUT / f"{prefix}_{label}.csv", index=False, float_format="%.8f")
    return y, stamp


if __name__ == "__main__":
    run()
