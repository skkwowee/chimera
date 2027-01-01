"""Forecast the next distinct directed damage pair from the opening kill."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekrole16 import marginal, states
from worldrelaypeekskip16 import OUT, choice, damage, history, inputs, inventory, models, nested, projections


def second(d, i, j, hit, lead, *, stamp_ties=False):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    y = np.full(len(d), 40)
    stamp = np.zeros(len(d), int)
    ties = 0
    for u in np.flatnonzero(hit < 40):
        row = d.iloc[u]
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick
        other = (a != i[u, hit[u]]) | (b != j[u, hit[u]])
        take = (
            other
            & (dt > lead[u])
            & (dt <= 128)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (a >= 0)
            & (b >= 0)
            & (a < 10)
            & (b < 10)
            & (a // 5 != b // 5)
        )
        if take.any():
            first = take & (dt == dt[take].min())
            ids = np.unique(a[first] * 10 + b[first])
            if len(ids) > 1:
                if stamp_ties:
                    stamp[u] = dt[take].min()
                ties += 1
                continue
            (y[u],) = np.flatnonzero(i[u] * 10 + j[u] == ids[0])
            stamp[u] = dt[take].min()
    ok = y < 40
    assert (hit[ok] != y[ok]).all()
    rev = (i[ok, y[ok]] == j[ok, hit[ok]]) & (j[ok, y[ok]] == i[ok, hit[ok]])
    print("first, second, tied second, reversed", sum(hit < 40), sum(ok), ties, sum(rev))
    return y, stamp


def links(z, p, i, j, peer):
    r = np.arange(len(i))[:, None]
    matrix = np.zeros((len(i), 10, 10))
    matrix[r, i, j] = p[:, :40]
    same = i // 5 == i[:, 0:1] // 5
    total = (p[:, :40] * same).sum(1, keepdims=True)
    other = (p[:, :40] * ~same).sum(1, keepdims=True)
    side = [np.where(same, total, other), np.where(same, other, total)]

    def add(cols):
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

    result = {"direct": z, "side": add(side)}
    for key, a, b in [("pair", i, j), ("swap", peer[r, i], peer[r, j])]:
        shoot = matrix.sum(2)
        hurt = matrix.sum(1)
        edge = matrix[r, a, b]
        np.testing.assert_allclose((edge * same).sum(1), total[:, 0])
        np.testing.assert_allclose((edge * ~same).sum(1), other[:, 0])
        cols = side + [shoot[r, a], hurt[r, a], shoot[r, b], hurt[r, b]]
        if key == "pair":
            result["player"] = add(cols)
        result[key] = add(cols + [edge, matrix[r, b, a]])
    return result


def run():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = projections(d, i, j, burst["count"])["path"]
    hit, lead, _ = damage(d, i, j, timing=True)
    y, stamp = second(d, i, j, hit, lead)
    peer = rotate(np.arange(10) != d.v.to_numpy()[:, None])
    win = d.win.to_numpy(copy=True)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        preds = {key: np.full((n, 41), np.nan) for key in ["direct", "side", "pair", "player", "swap"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
            p = nested(z, hit, s, tr, te)
            for key, x in links(z, p, i, j, peer).items():
                preds[key][te] = choice(x, y, np.ones(n), [(tr, np.ones(n, bool))])[te]
        values = marginal(states(i, j, d.k.to_numpy(), "side"), y, direct, win, s, masks)
        losses = {}
        truth = np.eye(41)[y]
        for key, p in preds.items():
            np.testing.assert_allclose(p.sum(1), 1)
            q = p[:, :40] / p[:, :40].sum(1, keepdims=True)
            losses[key] = dict(
                joint=((p - truth) ** 2).sum(1),
                event=(p[:, 40] - truth[:, 40]) ** 2,
                identity=((q - truth[:, :40]) ** 2).sum(1),
                winner=((p * values).sum(1) - win) ** 2,
            )
            best = p[:, :40].max(1)
            ids = np.argsort(-best, kind="stable")[:50]
            ok = ids[p[ids, :40].argmax(1) == y[ids]]
            calls.append(
                dict(
                    split=split,
                    model=key,
                    correct=len(ok),
                    false=50 - len(ok),
                    precision=len(ok) / 50,
                    recall=len(ok) / sum(y < 40),
                    mean_prob=best[ids].mean(),
                    median_ms=np.median(stamp[ok]) * 1000 / 64 if len(ok) else np.nan,
                )
            )
        for task in losses["pair"]:
            keep = y < 40 if task == "identity" else np.ones(n, bool)
            for ref in ["direct", "side", "player", "swap"]:
                err = losses["pair"][task]
                old = losses[ref][task]
                delta = err - old
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=sum(keep),
                        brier=err[keep].mean(),
                        baseline=old[keep].mean(),
                        delta=delta[keep].mean(),
                        low=low,
                        high=high,
                    )
                )
    for label, df in [("scores", pd.DataFrame(rows)), ("calls", pd.DataFrame(calls))]:
        print(df.query("split=='series'").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeeksecond16_{label}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
