"""Test other opponents covering feasible projected firing positions."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelayland16 import degrees, rays
from worldrelaystage16 import OUT, choose, controls, fit, main, read, rotate, routes, updates


def measure(d, lead, i, m, active, extra, who, response, *, audit=None):
    endpoints = []
    route = routes(d, lead, i, m, active, extra, endpoints=endpoints)
    ((opens, xyz),) = endpoints
    z = read()
    a = np.flatnonzero(active)
    src = d.source_row.to_numpy()[a]
    ix = np.searchsorted(z["off"], 8 + lead[a], side="right") - 1
    now = z["x"][src, ix]
    seconds = (z["tick"][src] + z["off"][ix] - z["start"][src]) / 64
    r, v = np.where(m[a])
    np.testing.assert_array_equal(opens.any(1), route[a[r], v, 4:6].any(1))
    slots = np.arange(10)
    enemies = (now[:, :, 5] > 0) & (slots // 5 == i[a, None] // 5) & (slots != i[a, None])

    def coverage(rows, target, pose, projected=False):
        wall, smoke = rays(d.iloc[a[rows]].reset_index(drop=True), pose, seconds[rows])
        idx = (np.arange(len(rows)), slice(None), target)
        valid = enemies[rows]
        visible = valid & wall[idx] & ~smoke[idx] & (pose[:, :, 14] < 0.1)
        if projected and audit is not None:
            audit(now[rows], pose, target, visible, valid, row, col, opens, a[r], v)
        aim = np.exp(-degrees(pose)[idx] / 16)
        near = np.exp(-np.linalg.norm(pose[:, :, :3] - pose[np.arange(len(rows)), target, None, :3], axis=-1) / 600)
        return np.c_[valid.sum(1) / 4, (near * valid).max(1), visible.any(1), (visible * aim).max(1)]

    current = coverage(r, v, now[r])
    row, col = np.where(opens)
    p = now[r[row]].copy()
    p[np.arange(len(p)), v[row], :3] = xyz[row, col]
    risk = coverage(r[row], v[row], p, projected=True)
    threatened = np.zeros_like(opens)
    threatened[row, col] = risk[:, 2] > 0
    pressure = np.zeros_like(opens, float)
    pressure[row, col] = risk[:, 3]
    context = np.zeros((*m.shape, 7))
    context[a[r], v] = np.c_[current, (opens & ~threatened).any(1), threatened.any(1), pressure.max(1)]
    print(
        "open pairs, covered only, mixed",
        opens.any(1).sum(),
        (opens.any(1) & ~(opens & ~threatened).any(1)).sum(),
        (threatened.any(1) & (opens & ~threatened).any(1)).sum(),
        flush=True,
    )
    survive = np.zeros(len(d), bool)
    killed = other = 0
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for h in np.flatnonzero(active & (who >= 0)):
        lo, hi = np.searchsorted(log[:, 0], [d.key.iloc[h], d.key.iloc[h] + 1])
        _, tick, actor, victim, _, kind, _ = log[lo:hi].T
        end = z["remaining"][d.source_row.iloc[h]] - 8 - response[h]
        dt = tick - d.clock.iloc[h] - response[h]
        dead = (kind == 1) & (victim == who[h]) & (dt >= 0) & (dt <= min(64, end))
        survive[h] = end >= 64 and not dead.any()
        if dead.any():
            killed += 1
            killer = actor[dead].item()
            other += int(0 <= killer < 10 and killer // 5 == i[h] // 5 and killer != i[h])
    assert survive.sum() == 648 and killed == 63
    print("deaths, other opponents", killed, other, flush=True)
    return route, context, survive


def run():
    cache, rows = [], []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaystage16_scores.csv")

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            active, stats = updates(d, lead, m, i, j)
            extra = controls(d, lead, m, i, active)["actual"]
            cache.append((active, stats, extra, *measure(d, lead, i, m, active, extra, who, response)))
        active, stats, extra, route, context, survive = cache[0]
        base = np.c_[
            np.ones(len(d)),
            state,
            lead.clip(max=64) / 64,
            stats.max(1),
            (extra * m[:, :, None]).max(1),
            route.max(1)[:, :8],
        ]
        swap = context[np.arange(len(d))[:, None], rotate(m), 4:] * m[:, :, None]
        actors = np.concatenate([features, stats, extra, context, swap], axis=2)
        masks = np.ones((4, actors.shape[-1]))
        masks[0, -10:] = 0
        masks[1, -6:] = 0
        masks[2, -3:] = 0
        masks[3, -6:-3] = 0
        train = [(tr & active, te) for tr, te in folds]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        groups = np.unique(d.key, return_inverse=True)[1]
        weight = wt * active

        def boot(x):
            return np.bincount(series, weights=x * weight)[sample].sum(1)

        for task, event in [("trade", who >= 0), ("survive", survive)]:
            target = truth & event[:, None]
            c = choose(actors, m, event & active, target, wt, train, masks)
            p = [
                fit(
                    np.c_[base, context.max(1)[:, :size]],
                    event.astype(float),
                    None,
                    series,
                    masks=train,
                    sample_weight=wt,
                )
                for size in [0, 4, 7]
            ]
            models = {
                "baseline": (0, 0),
                "current": (1, 1),
                "risk": (2, 1),
                "choice": (1, 2),
                "full": (2, 2),
                "swap": (2, 3),
            }

            def err(a, b, p=p, c=c, target=target):
                return ((p[a][:, None] * c[b] - target) ** 2).sum(1)

            if task == "trade":
                expected = prior.query("split==@split and scope=='all' and model=='helper_risk'").brier.iloc[0]
                np.testing.assert_allclose(np.average(err(0, 0), weights=weight), expected, atol=1e-7)
            for name, (a, b) in models.items():
                loss = err(a, b)
                diff = loss - err(1, 1)
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                q = p[a][:, None] * c[b]
                prob = q.max(1)
                rank = np.argsort(-prob)
                rank = rank[active[rank]]
                calls = rank[np.sort(np.unique(groups[rank], return_index=True)[1])[:100]]
                hits = calls[target[calls, q.argmax(1)[calls]]]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        n=active.sum(),
                        events=sum(active & event),
                        brier=np.average(loss, weights=weight),
                        minus_current=np.average(diff, weights=weight),
                        low=lo,
                        high=hi,
                        expected=prob[calls].sum(),
                        hits=len(hits),
                        lead=np.median(response[hits] - lead[hits]),
                    )
                )

    main(evaluate)
    out = pd.DataFrame(rows)
    print(out.query("split=='series' or model=='full'").to_string(index=False))
    out.to_csv(OUT / "worldrelaysafe16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
