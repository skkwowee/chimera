"""Who is observed holding C4 at the next preplant snapshot? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldguard16 import OUT, compare, development, fit, prepare


def panel(g, held, delay):
    d, h = development()[:2]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(OUT / "deltarole-local.npz") as f:
        nine = (f["x"][:, -1, :, 5] > 0).sum(1) == 9
        ix = pd.Index(group[f["r"][nine]]).get_indexer(g)
        assert (ix >= 0).all()
        r = f["r"][nine][ix]
        lag = f["lag"][nine][ix]
        tick = f["tick"][nine][ix]
        horizon = 320 - lag
        end = f["remaining"][nine][ix]
        x = f["x"][nine][ix, :, :5]
        dist = f["dist"][nine][ix, 0, :, :5]
    now = x[:, -1]
    current = now[:, :, 15] > 0
    np.testing.assert_array_equal(held, current.any(1))
    with np.load(OUT / "commitgrid-local.npz") as f:
        j = pd.Index(f["r"]).get_indexer(r)
        assert (j >= 0).all()
        after = f["after"][j]
    keep = (end > horizon) & (delay > horizon)
    assert (after[keep] >= 0).all()
    np.testing.assert_array_equal(group[after[keep]], g[keep])
    np.testing.assert_array_equal(d.seconds.to_numpy()[after[keep]] - d.seconds.to_numpy()[r[keep]], 5)
    inventory = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    future = (inventory[after.clip(min=0), -1, :5, 0] > 0) & keep[:, None]
    legal = (now[:, :, 5] > 0) & ~current
    truth = future & ~current
    assert (future.sum(1) <= 1).all() and not (truth & ~legal).any()
    past = np.concatenate([inventory[r, :, :5, 0] > 0, x[:, :, :, 15] > 0], 1)
    times = np.c_[lag[:, None] + 32 * np.arange(16, -1, -1), np.tile([128, 64, 32, 16, 8, 1, 0], (len(g), 1))]
    assert (times >= 0).all() and (past.sum(2) <= 1).all()
    xyz = np.concatenate([h[r, :, :5, :3], x[:, :, :, :3]], 1)
    age = np.where(past.any(2), times, 9999)
    j = age.argmin(1)
    last = age.min(1)
    known = last < 9999
    u = np.arange(len(g))
    owner = past[u, j].argmax(1)
    loc = xyz[u, j, owner]
    np.testing.assert_array_equal(last == 0, held)
    with np.load(OUT / "gapc4drop-local.npz") as f, np.load(OUT / "gapcarrier-local.npz") as q:
        np.testing.assert_array_equal(f["r"], q["r"])
        j = pd.Index(f["r"]).get_indexer(r)
        assert (j >= 0).all()
        np.testing.assert_array_equal(q["tick"][j], tick)
        add = f["available"][j] & (f["age"][j] * 64 < last)
        assert not (add & held).any()
        loc[add] = f["xyz"][j][add]
        last[add] = (f["age"][j][add] * 64).astype(int)
        owner[add] = -1
        known = last < 9999
    # Verify snapshot recipients against recorded pickups. Event times are labels only.
    matches = np.zeros(len(r), bool)
    for (series, demo), indices in d.iloc[r].groupby(["series", "demo"]).indices.items():
        z = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        for h in indices:
            nowtick = d.seconds.iloc[r[h]] * 64 + lag[h]
            dt = z[:, 1] + z[:, 4] - nowtick
            ok = (z[:, 0] == d["round"].iloc[r[h]]) & (z[:, 4] > 0) & (z[:, 6] == 0) & (dt > 0) & (dt <= horizon[h])
            matches[h] = truth[h, z[ok, 5]].any()
    for mask in [keep & held, keep & ~held & known, keep & ~known]:
        print(mask.sum(), truth[mask].sum(), matches[mask].sum(), flush=True)
    return keep, legal, truth, now, x, loc, owner, last, known, horizon, dist


def main():
    meta, g, folds, designs, delay, _, held, win, _ = prepare()
    keep, legal, truth, now, x, loc, owner, last, known, horizon, dist = panel(g, held, delay)
    i, a = np.where(legal)
    n = len(g)
    hit = truth.any(1)
    prev = (a == owner[i]) & known[i]
    delta = loc[i] - now[i, a, :3]
    distance = np.linalg.norm(delta, axis=1)

    def path(k):
        p = x[i, k, a, :3]
        return np.clip((np.linalg.norm(loc[i] - p, axis=1) - distance) / 125, -2, 2) * known[i]

    approach = path(2)
    peer = np.arange(len(i))
    for h in range(n):
        ids = np.flatnonzero(i == h)
        peer[ids] = np.roll(ids, 1)
    yaw = np.deg2rad(now[i, a, 3])
    angle = (delta[:, 0] * np.cos(yaw) + delta[:, 1] * np.sin(yaw)) / np.linalg.norm(delta[:, :2], axis=1).clip(1)
    base = np.c_[
        np.ones(len(i)),
        held[i],
        known[i],
        last[i].clip(max=640) / 640,
        horizon[i] / 320,
        prev,
        np.exp(-dist[i, :, a].min(1) / 800),
    ]
    near = np.c_[base, np.exp(-distance / 300) * known[i], np.exp(-distance / 900) * known[i]]
    move = np.c_[near, approach, known[i] * angle]
    features = dict(
        base=base,
        near=near,
        move=move,
        wrong=np.c_[near, approach[peer], known[i] * angle[peer]],
        stale=np.c_[near, path(1) - path(2), known[i] * angle],
    )
    ctx = designs["route"][:, :-12]
    quality = np.exp(-dist.min(1) / 800)
    event = np.stack([np.ones_like(quality), quality, np.broadcast_to(held[:, None], quality.shape)], 2)
    actual = (truth[:, :, None] * event).sum(1)
    rows = []
    stats = []
    for split, (tr, test) in folds.items():
        use = test.any(0) & keep

        def estimate(z, tr=tr, test=test):
            return fit(z, win * 0.998 + 0.001, np.arange(n), (tr & keep).astype(float), True, pen=25)[test.argmax(0)]

        direct = expit((estimate(ctx) * ctx).sum(1))
        w = estimate(np.c_[ctx, actual])
        logit = (w[:, :-3] * ctx).sum(1)
        value = expit(logit[:, None] + np.einsum("ij,ikj->ik", w[:, -3:], event)) - expit(logit[:, None])
        winners = {"direct": ((direct - win) ** 2)[:, None]}
        scores = {}
        ranks = {}
        for key, z in features.items():
            w = fit(z, truth[i, a], i, (tr & keep).astype(float), True, pen=10)
            rate = np.exp(np.einsum("ij,ij->i", w[test.argmax(0)[i]], z))
            p = np.zeros((n, 5))
            p[i, a] = rate / (1 + np.bincount(i, rate)[i])
            winners[key] = ((expit(logit) + (p * value).sum(1) - win) ** 2)[:, None]
            if key == "move":
                uniform = legal * p.sum(1, keepdims=True) / legal.sum(1, keepdims=True)
                winners["uniform"] = ((expit(logit) + (uniform * value).sum(1) - win) ** 2)[:, None]
            diff = p - truth
            scores[key] = np.c_[(diff**2).sum(1) + diff.sum(1) ** 2, diff.sum(1) ** 2]
            ranks[key] = np.where(legal, p, -1)
        closest = np.full((n, 5), -np.inf)
        closest[i, a] = -distance * known[i]
        ranks["closest"] = closest
        err = {}
        for name, p in ranks.items():
            top = p == p.max(1, keepdims=True)
            err[name] = (1 - (top * truth).sum(1) / top.sum(1))[:, None]
        tests = [("near", "base"), ("move", "near"), ("move", "wrong"), ("move", "stale")]
        for scope, mask in [("all", use), ("held", use & held), ("open", use & ~held), ("recent", use & ~held & known)]:
            if not (mask & hit).any():
                continue
            compare(rows, meta, g, mask, 0, scope, split, scores, tests, ["holder", "change"])
            compare(rows, meta, g, mask, 0, scope, split, winners, [("move", "direct"), ("move", "uniform")], ["win"])
            if scope in ("held", "recent"):
                compare(rows, meta, g, mask & hit, 0, scope, split, err, tests + [("move", "closest")], ["top_error"])
            for name, p in ranks.items():
                if name == "closest":
                    continue
                total = p.clip(min=0).sum(1)
                pick = np.flatnonzero(mask)
                selected = pick[np.argsort(-total[pick], kind="stable")[:20]]
                stats.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        n=mask.sum(),
                        events=hit[mask].sum(),
                        correct=(1 - err[name][mask & hit]).sum(),
                        expected=total[mask].sum(),
                        actual20=hit[selected].sum(),
                        expected20=total[selected].sum(),
                    )
                )
    for key, items in [("scores", rows), ("counts", stats)]:
        pd.DataFrame(items).to_csv(OUT / f"worldrecipient16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
