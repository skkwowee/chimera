"""Opening tick to eventual plant via all possible directed replies. Development only."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from worldduel16 import OUT, align, compare, design, fit, forecast, inputs, price


def data(ids, ctx):
    s, v, tick, r = ids
    with np.load(OUT / "deltarole-local.npz") as t, np.load(OUT / "breachgrid-local.npz") as p:
        j = pd.Index(t["r"]).get_indexer(r)
        k = pd.Index(p["r"]).get_indexer(r)
        assert (j >= 0).all() and (k >= 0).all()
        np.testing.assert_array_equal(t["tick"][j], tick)
        delay = p["delay"][k] * 64 - t["lag"][j]
        site = p["site"][k]
        now = t["x"][j, -1]
        live = now[:, :, 5] > 0
        carrier = now[:, :, 15] * live
        dist = t["dist"][j, 0]
        clock = t["clock"][j]
    valid = (delay > 0) & ~now[:, :, 13].astype(bool).any(1)
    print(
        "preplant",
        valid.sum(),
        "early",
        ((delay <= 128) & valid).sum(),
        "plants",
        (np.isfinite(delay) & valid).sum(),
        flush=True,
    )
    near = live[:, None] * np.exp(-dist / 800)
    carried = (near * carrier[:, None]).sum(2)
    tcount = near[:, :, :5].sum(2)
    ctcount = near[:, :, 5:].sum(2)
    focus = np.where(carrier.any(1), carried.argmax(1), tcount.argmax(1))
    order = np.c_[focus, 1 - focus]
    rows = np.arange(len(r))[:, None]
    # Site indices are map specific. Reorder features and labels with current information.
    z = np.stack([carried, tcount, ctcount, near[:, :, :5].max(2), near[:, :, 5:].max(2), carried * ctcount], 2)[
        rows, order
    ]
    common = np.c_[ctx, clock / 115, carrier.any(1)]
    base = np.repeat(common[:, None], 2, 1)
    route = np.concatenate([base, z, z[:, ::-1]], 2)
    target = (site[:, None] == order) & np.isfinite(delay[:, None])
    with np.load(OUT / "pressgrid-local.npz") as old:
        assert old["live"][r].all()
        olddist = old["dist"][r, :, :, :, 0]

    def history(k, wrong=False):
        past = olddist[:, :, k]
        change = np.clip((past - dist) / 500, -1, 1) * live[:, None]
        if wrong:
            alt = change.copy()
            for h in range(len(r)):
                for team in [0, 5]:
                    ix = np.flatnonzero(live[h, team : team + 5]) + team
                    alt[h, :, ix] = change[h, :, np.roll(ix, 1)]
            change = alt
        weighted = near * change
        motion = np.stack(
            [
                (change * carrier[:, None]).sum(2),
                weighted[:, :, :5].sum(2),
                weighted[:, :, 5:].sum(2),
                weighted[:, :, :5].max(2),
            ],
            2,
        )[rows, order]
        return np.concatenate([route, motion], 2)

    variants = dict(motion=history(1), stale=history(0), wrong=history(1, True))
    return valid, delay, common, base, route, target, near[rows, order], carrier, variants


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    valid, delay, common, base, route, target, near, carrier, moves = data(ids, ctx)
    n = len(g)
    s, v = ids[:2]
    sign = np.where(s < 5, 1.0, -1.0)
    # Remove replies that come after or on the plant tick from training labels.
    observed = y & (lag[i] < delay[i])

    def scenarios(a):
        block = a.reshape(n, 40, 2, -1)
        return np.pad(block, ((0, 0), (0, 1), (0, 0), (0, 0)))

    direction = scenarios(np.repeat(sign[:, None], 2, axis=1))
    local = scenarios(
        np.stack(
            [near[i, :, v] * sign[:, None], near[i, :, s] * sign[:, None], np.repeat(carrier[i, v, None], 2, axis=1)], 2
        )
    )
    factors = np.concatenate([direction, local], 3)
    idx = np.where(observed.reshape(n, 40).any(1), observed.reshape(n, 40).argmax(1), 40)
    rows = []
    stats = []
    for split, (train, te) in folds.items():
        tr = train & valid
        test = te & valid
        use = test.any(0)
        fold = test.argmax(0)
        p = forecast(bank["pair"], observed, i, tr, test)

        def mass(a):
            b = a.reshape(n, 40)
            return np.c_[b, 1 - b.sum(1)]

        def predict(z, extra=None, tr=tr, fold=fold):
            selected = z if extra is None else np.concatenate([z, extra[np.arange(n), idx]], 2)
            co = fit(
                selected.reshape(2 * n, -1), target.ravel(), np.repeat(np.arange(n), 2), tr.astype(float), True, pen=25
            )[fold]
            raw = np.einsum("ijk,ik->ij", z, co[:, : z.shape[2]])[:, None, :]
            if extra is not None:
                raw = raw + np.einsum("ihjk,ik->ihj", extra, co[:, z.shape[2] :])
            return softmax(np.pad(raw, ((0, 0), (0, 0), (0, 1))), axis=2)[:, :, :2]

        cond = predict(route, factors)

        def integrate(m, cond=cond):
            return np.einsum("ij,ijk->ik", m, cond)

        preds = dict(
            clock=predict(base)[:, 0],
            route=predict(route)[:, 0],
            duel=integrate(mass(p), predict(route, direction)),
            local=integrate(mass(p)),
            flip=integrate(mass(p[rev])),
            even=integrate(mass((p + p[rev]) / 2)),
        )
        # Swap just the hypothetical reply participants' site distances.
        shuffled = np.concatenate([direction, local[:, :, ::-1]], 3)
        # Refit the control within each training fold.
        preds["swap"] = integrate(mass(p), predict(route, shuffled))
        # Preserve clock-only plant probability and learn the preferred site's share in training.
        counts = tr.astype(float) @ target
        share = (counts + 1) / (counts.sum(1, keepdims=True) + 2)
        preds["focus"] = preds["clock"].sum(1, keepdims=True) * share[fold]
        for key, z in moves.items():
            preds[key] = predict(z)[:, 0]
        compact = np.c_[common, route[:, 0, common.shape[1] :]]
        direct, intercept, delta = price(compact, win, tr, test, target)
        winners = dict(direct=((direct - win) ** 2)[:, None])
        scores = {}
        for key, a in preds.items():
            diff = a - target
            scores[key] = np.c_[diff.sum(1) ** 2, (diff**2).sum(1) + diff.sum(1) ** 2]
            winners[key] = ((intercept + (a * delta).sum(1) - win) ** 2)[:, None]
            stats.append(
                dict(
                    split=split,
                    model=key,
                    n=use.sum(),
                    observed=target[use].sum(),
                    expected=a[use].sum(),
                    correct_site=((a.argmax(1) == target.argmax(1)) & target.any(1) & use).sum(),
                )
            )
        tests = [
            ("motion", "route"),
            ("motion", "stale"),
            ("motion", "wrong"),
            ("route", "focus"),
            ("route", "clock"),
            ("duel", "route"),
        ] + [("local", k) for k in ["route", "duel", "flip", "even", "swap"]]
        compare(rows, meta, g, use, 128, "plant", split, scores, tests, ["plant", "site"])
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "plant",
            split,
            winners,
            tests + [("local", "direct"), ("route", "direct")],
            ["win"],
        )
        # Joint distributions over no reply, T reply, CT reply and no plant, focus, alternate.
        category = np.eye(3)[np.where(sign.reshape(n, 40) > 0, 1, 2)]
        category = np.concatenate([category, np.tile([1, 0, 0], (n, 1, 1))], axis=1)

        def complement(a):
            return np.concatenate([1 - a.sum(-1, keepdims=True), a], axis=-1)

        def joint(a, cond=cond, category=category):
            return np.einsum("ik,ikj,ikl->ijl", mass(a), category, complement(cond))

        obs = category[np.arange(n), idx, :, None] * complement(target)[:, None, :]
        full = joint(p)
        np.testing.assert_allclose(full.sum(1), complement(preds["local"]), atol=1e-6)
        independent = full.sum(2, keepdims=True) * full.sum(1, keepdims=True)
        simple, offset, shift = price(ctx, win, tr, test, obs.reshape(n, 9)[:, 1:])
        _, plbase, plshift = price(ctx, win, tr, test, target)
        _, dbase, dshift = price(ctx, win, tr, test, obs.sum(2)[:, 1:])
        variants = dict(
            context=simple,
            plant=plbase + (plshift * preds["local"]).sum(1),
            reply=dbase + (dshift * full.sum(2)[:, 1:]).sum(1),
        )
        for key, distribution in dict(
            joint=full,
            independent=independent,
            flip=joint(p[rev]),
            prior=(tr.astype(float) @ obs.reshape(n, 9) / tr.sum(1, keepdims=True))[fold],
        ).items():
            variants[key] = offset + (shift * distribution.reshape(n, 9)[:, 1:]).sum(1)
        errors = {k: ((a - win) ** 2)[:, None] for k, a in variants.items()}
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "joint",
            split,
            errors,
            [("joint", k) for k in errors if k != "joint"] + [("plant", "context"), ("reply", "context")],
            ["win"],
        )
        print(split, flush=True)
    for key, items in [("scores", rows), ("counts", stats)]:
        pd.DataFrame(items).to_csv(OUT / f"worldobjective16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
