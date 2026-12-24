"""Opening to plant, no-plant round end or continued play. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldobjective16 import OUT, align, compare, data, design, fit, forecast, inputs, price


def main():
    meta, g, folds, i, _, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    valid, delay, common, _, route, site, near, carrier, _ = data(ids, ctx)
    n = len(g)
    assert valid.all()
    s, v, tick, r = ids
    with np.load(OUT / "deltarole-local.npz") as f:
        j = pd.Index(f["r"]).get_indexer(r)
        assert (j >= 0).all()
        np.testing.assert_array_equal(tick, f["tick"][j])
        remaining = f["remaining"][j]
    assert (remaining >= 0).all() and (delay[np.isfinite(delay)] <= remaining[np.isfinite(delay)]).all()
    # No access to remaining time or actual site in the predictors.
    order = np.arange(n)
    sign = np.where(s < 5, 1.0, -1.0)
    z = np.stack([sign, np.ones(len(i)), sign * near[i, 0, v], sign * near[i, 0, s], carrier[i, v]], 1)
    scenario = np.pad(z.reshape(n, 40, -1), ((0, 0), (0, 1), (0, 0)))
    observed = y & (lag[i] < delay[i])
    actual = observed.reshape(n, 40)
    chosen = np.where(actual.any(1), actual.argmax(1), 40)

    def mass(p):
        a = p.reshape(n, 40)
        return np.c_[a, 1 - a.sum(1)]

    def features(x):
        return np.broadcast_to(x[:, None], (n, 41, x.shape[1]))

    simple = features(common)
    access = features(route[:, 0])
    bankx = dict(
        clock=simple,
        route=access,
        duel=np.concatenate([access, scenario[:, :, :2]], 2),
        local=np.concatenate([access, scenario], 2),
    )
    rows = []
    counts = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        p = forecast(bank["pair"], observed, i, tr, test)
        masses = dict(local=mass(p), flip=mass(p[rev]), equal=mass((p + p[rev]) * 0.5))
        # Conditional winner projection using the same reply side distribution.
        reply = np.c_[np.bincount(i, observed * (s < 5), minlength=n), np.bincount(i, observed * (s >= 5), minlength=n)]
        direct, offset, change = price(ctx, win, tr, test, reply)
        side_mass = np.c_[np.bincount(i, p * (s < 5), minlength=n), np.bincount(i, p * (s >= 5), minlength=n)]
        fast = offset + (change * side_mass).sum(1)
        rich = price(route[:, 0], win, tr, test, site)[0]

        def logistic(x, label, mask, pen=40, tr=tr, fold=fold):
            pick = x[order, chosen]
            w = fit(pick, label * 0.998 + 0.001, order, (tr & mask).astype(float), True, pen=pen)[fold]
            return expit(np.einsum("ijk,ik->ij", x, w))

        for sec in [15, 30, 45]:
            plant = delay <= sec * 64
            end = (remaining <= sec * 64) & ~plant
            resolved = end | plant
            focus = site[:, 0]
            target = np.c_[plant & focus, plant & ~focus, end & (win == 1), end & (win == 0), ~resolved]
            assert (target.sum(1) == 1).all()
            print(split, sec, target[use].sum(0), flush=True)
            # Value of unresolved play and a plant, fitted only on training rows.
            # Same winner heads for every branch to isolate differences in paths.
            cont = logistic(features(ctx), win, ~resolved)
            post = logistic(features(ctx), win, plant)
            winners = dict(direct=direct, rich=rich, reply=fast)
            scores = {}
            for name, x in bankx.items():
                resolve = logistic(x, resolved, valid)
                bomb = logistic(x, plant, resolved)
                side = logistic(x, win, end)
                where = logistic(x, focus, plant)
                paths = np.stack(
                    [
                        resolve * bomb * where,
                        resolve * bomb * (1 - where),
                        resolve * (1 - bomb) * side,
                        resolve * (1 - bomb) * (1 - side),
                        1 - resolve,
                    ],
                    2,
                )
                for key, m in masses.items() if name == "local" else [(name, masses["local"])]:
                    a = np.einsum("ij,ijk->ik", m, paths)
                    np.testing.assert_allclose(a.sum(1), 1)
                    diff = a - target
                    scores[key] = np.c_[
                        (diff**2).sum(1),
                        diff[:, :2].sum(1) ** 2,
                        diff[:, 2:4].sum(1) ** 2,
                        (diff[:, 2] - diff[:, 3]) ** 2,
                    ]
                    winners[key] = a[:, 2] + a[:, :2].sum(1) * post[:, 0] + a[:, 4] * cont[:, 0]
                    eligible = np.flatnonzero(use)
                    prob = a[:, :2].sum(1)
                    top = eligible[np.argsort(-prob[eligible], kind="stable")[:50]]
                    counts.append(
                        dict(
                            top50_expected=prob[top].sum(),
                            top50_actual=plant[top].sum(),
                            top50_lead5=(plant[top] & (delay[top] >= 320)).sum(),
                            split=split,
                            seconds=sec,
                            model=key,
                            n=use.sum(),
                            plant=plant[use].sum(),
                            plant_expected=a[use, :2].sum(),
                            end=end[use].sum(),
                            end_expected=a[use, 2:4].sum(),
                        )
                    )
            tests = [("route", "clock"), ("duel", "route")] + [("local", k) for k in ["route", "duel", "equal", "flip"]]
            compare(
                rows, meta, g, use, 64 * sec, "objective", split, scores, tests, ["state", "plant", "end", "end_side"]
            )
            # Hold direct level fixed. Transfer only the directional part of the state forecast.
            increment = winners["local"] - winners["equal"]
            winners["adjusted"] = np.clip(direct + increment, 0, 1)
            winners["reversed"] = np.clip(direct - increment, 0, 1)
            winners["residual"] = np.clip(direct + winners["local"] - winners["route"], 0, 1)
            err = {k: ((a - win) ** 2)[:, None] for k, a in winners.items()}
            compare(
                rows,
                meta,
                g,
                use,
                64 * sec,
                "objective",
                split,
                err,
                tests
                + [
                    ("local", "direct"),
                    ("local", "rich"),
                    ("duel", "direct"),
                    ("adjusted", "direct"),
                    ("adjusted", "reversed"),
                    ("adjusted", "reply"),
                    ("residual", "direct"),
                ],
                ["win"],
            )
    for name, items in [("scores", rows), ("counts", counts)]:
        pd.DataFrame(items).to_csv(OUT / f"worldconvert16_{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
