"""Kill-tick competing returns and repeats with ordered damage history. Development only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, degrees, load, rays
from worldpreaim16 import fit
from worldutilityid16 import fit as joint
from worldutilityid16 import rotate


def events(d, k, enemy):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(k)
    y = np.full(n, 21)
    lag = np.zeros(n, int)
    hist = np.zeros((n, 10, 3, 4))
    ties = 0
    for j, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        death = (kind == 1) & (dt > 0) & (dt <= 128)
        if death.any():
            lag[j] = dt[death].min()
            first = np.flatnonzero(death & (dt == lag[j]))
            y[j] = 20
            if len(first) > 1:
                ties += 1
            else:
                s, v = a[first[0]], b[first[0]]
                if v == k[j] and 0 <= s < 10 and enemy[j, s]:
                    y[j] = s
                if s == k[j] and 0 <= v < 10 and enemy[j, v]:
                    y[j] = 10 + v
        hit = (dt < 0) & (dt >= -128) & (kind == 0) & (hp > 0) & (gun == 1) & (a >= 0) & (a < 10) & (b >= 0) & (b < 10)
        for rank, stamp in enumerate(np.unique(dt[hit])[::-1][:3]):
            pick = hit & (dt == stamp)
            for c, (idx, sel) in enumerate([(a, pick), (b, pick), (a, pick & (b == k[j])), (b, pick & (a == k[j]))]):
                hist[j, idx[sel], rank, c] = 1
    print(
        "trade repeat other none ties",
        *(np.sum(y // 10 == i) for i in [0, 1]),
        (y == 20).sum(),
        (y == 21).sum(),
        ties,
        flush=True,
    )
    return y, lag, hist


def alerts(split, p, y, lag, rounds, ticks):
    # At most one call per round, in clock order. A retry after a miss is disallowed.
    named = p[:, :20]
    best = named.argmax(1)
    confidence = named.max(1)
    positive = np.unique(rounds[y < 20]).size
    for cut in [0.2, 0.4, 0.6]:
        ix = np.flatnonzero(confidence >= cut)
        ix = ix[np.lexsort((ticks[ix], rounds[ix]))]
        take = ix[np.unique(rounds[ix], return_index=True)[1]]
        correct = best[take] == y[take]
        ahead = lag[take][correct]
        yield dict(
            split=split,
            cut=cut,
            positive_rounds=positive,
            calls=len(take),
            correct=correct.sum(),
            false=len(take) - correct.sum(),
            expected=confidence[take].sum(),
            early=(ahead >= 32).sum(),
            median_seconds=np.median(ahead) / 64 if len(ahead) else None,
        )


def run(*, extension=None):
    d, x, k, age, _ = load()
    live = x[:, 1, :, 5] > 0
    enemy = live & (np.arange(10) // 5 != k[:, None] // 5)
    mask = enemy.any(1)
    d = d.loc[mask].reset_index(drop=True)
    now, k, age, live, enemy = (v[mask] for v in (x[:, 1], k, age, live, enemy))
    n = len(k)
    idx = np.arange(n)
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    y, lag, hist = events(d, k, enemy)
    u, i = np.where(enemy)
    j = k[u]
    wall, fog = rays(d, now, age / 64)
    clear = wall & ~fog & (now[:, :, 14, None] < 0.1)
    aim = np.exp(-degrees(now) / 16)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    near = np.exp(-np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1) / 600)
    state = [np.ones(n), k >= 5, age / 6400, now[idx, k, 5] / 100]
    for side in (enemy, live & ~enemy):
        state.extend(
            [side.sum(1)]
            + [(side * now[:, :, c]).sum(1) / scale for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    state = np.column_stack(state)

    def side(a, b):
        return np.c_[
            now[u, a, 5] / 100,
            now[u, a, 7] / 5000,
            ready[u, a],
            clear[u, a, b],
            aim[u, a, b],
            aim[u, a, b] * clear[u, a, b],
            now[u, a, 14].clip(0, 3),
        ]

    left, right = side(i, j), side(j, i)
    pair = np.c_[near, left, right]
    peer = rotate(enemy)[u, i]
    assert (enemy[u, peer]).all()
    memory = hist[u, i]
    ordered = memory[:, 0] - memory[:, 2]
    pooled = memory.sum(1)
    wrong = hist[u, peer, 0] - hist[u, peer, 2]

    def pool(m):
        out = np.full((n, m.shape[1]), -np.inf)
        np.maximum.at(out, u, m)
        return out

    direct = np.c_[state, pool(pair), pool(pooled), pool(ordered), hist[idx, k, :, :2].reshape(n, -1)]
    rows = np.r_[u, u, idx]
    slots = np.r_[i, 10 + i, np.full(n, 20)]
    assert np.isin(idx * 22 + y, rows * 22 + slots).sum() == (y != 21).sum()

    def features(mem):
        def action(a, b):
            return np.c_[near, a, b, mem]

        edge = np.vstack([action(left, right), action(right, left)])
        z = np.zeros((len(rows), edge.shape[1]))
        z[: len(edge)] = edge
        return np.c_[
            state[rows],
            slots >= 10,
            slots == 20,
            z,
            z * ((slots < 10)[:, None]),
            pool(pair)[rows] * (slots == 20)[:, None],
        ]

    bank = dict(pooled=features(pooled), order=features(np.c_[pooled, ordered]), peer=features(np.c_[pooled, wrong]))
    if extension is not None:
        return extension(d, k, x[mask, 0], now, enemy, rows, slots, bank["order"], y, lag, clear)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    names = d.pair.str.split("|", regex=False)
    output = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        preds = {name: np.full((n, 22), np.nan) for name in bank}
        wins = {name: np.full(n, np.nan) for name in ("direct", "mass", "identity", "swap")}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(not np.intersect1d(ids[t], ids[v]).size for t, v in masks)
            for name, z in bank.items():
                p = joint(z, rows, slots, y, masks, slots=21)
                preds[name][te] = p[te]
                if name == "order":
                    forecast = p
            mass = np.c_[direct, forecast[:, :10].sum(1), forecast[:, 10:20].sum(1), forecast[:, 20]]

            def linked(person, forecast=forecast, mass=mass):
                val = now[u, person, 5:8] / [100, 100, 5000]
                result = np.zeros((n, 2, 3))
                np.add.at(result, u, forecast[u[:, None], i[:, None] + [0, 10]][:, :, None] * val[:, None, :])
                return np.c_[mass, result.reshape(n, -1)]

            for name, z in dict(direct=direct, mass=mass, identity=linked(i), swap=linked(peer)).items():
                wins[name][te] = fit(z, win, None, ids, masks=[(tr, te)], sample_weight=weight)[te]

        def score(task, model, ref, loss, base, split=split):
            sums = np.bincount(ids, weights=weight * (loss - base))
            count = np.bincount(ids, weights=weight)
            low, high = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            output.append(
                dict(
                    split=split,
                    task=task,
                    model=model,
                    ref=ref,
                    n=n,
                    rounds=rounds.max() + 1,
                    brier=weight @ loss / weight.sum(),
                    reference=weight @ base / weight.sum(),
                    delta=weight @ (loss - base) / weight.sum(),
                    low=low,
                    high=high,
                )
            )

        for task in ("named", "type"):
            losses = {}
            for name, p in preds.items():
                q = p if task == "named" else np.c_[p[:, :10].sum(1), p[:, 10:20].sum(1), p[:, 20:]]
                label = y if task == "named" else np.where(y < 20, y // 10, y - 18)
                losses[name] = ((q - np.eye(q.shape[1])[label]) ** 2).sum(1)
            for ref in ("pooled", "peer"):
                score(task, "order", ref, losses["order"], losses[ref])
        for a, b in [("mass", "direct"), ("identity", "mass"), ("identity", "swap"), ("identity", "direct")]:
            score("winner", a, b, (wins[a] - win) ** 2, (wins[b] - win) ** 2)
        calls.extend(alerts(split, preds["order"], y, lag, rounds, d.trigger_tick.to_numpy()))
        print(split, flush=True)
    pd.DataFrame(calls).to_csv(OUT / "worldlinkorder16_calls.csv", index=False, float_format="%.10f")
    pd.DataFrame(output).to_csv(OUT / "worldlinkorder16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run()
