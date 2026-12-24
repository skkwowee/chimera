"""Hold the unordered duel distribution fixed while changing direction and cancellation forecasts."""

import numpy as np
import pandas as pd
from worldoverlap16 import OUT, align, compare, design, development, expit, fit, forecast, inputs, price


def outcome(ids, y, i):
    s, v, tick, r = ids
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    net = np.zeros(len(tick), int)
    allnet = np.zeros_like(net)
    traded = np.zeros(len(tick), bool)
    for j, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick[j]
        legal = (dt > 0) & (dt <= 128) & (kind == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1)
        first = legal & (dt == dt[legal].min(initial=999))
        assert (first.sum() == 1) == y[i == j].any()
        deaths = (dt > 0) & (dt <= 128) & (kind == 1) & (b >= 0)
        allnet[j] = np.where(b[deaths] >= 5, 1, -1).sum()
        net[j] = np.where(a[legal] < 5, 1, -1).sum()
        if first.sum() == 1:
            shooter = a[first].item()
            assert shooter == s[y & (i == j)].item()
            traded[j] = (legal & (b == shooter) & ~first).any()
        elif first.sum() > 1:
            print("tied reply net", net[j], flush=True)
    return net, traded, allnet


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    net, traded, allnet = outcome(ids, y, i)
    s = ids[0]
    n = len(g)
    positive = s < 5
    sign = 2 * positive.astype(int) - 1
    observed = i[y]
    assert len(np.unique(observed)) == len(observed)
    rel = net[observed] * sign[y]
    print(len(rel), (rel > 0).sum(), (rel == 0).sum(), (rel < 0).sum(), traded.sum(), flush=True)
    target = np.c_[net > 0, net < 0]
    pair = bank["pair"]

    def asym(a):
        return np.c_[np.ones(len(i)), sign, a - a[rev]]

    def group(a):
        return np.bincount(i, a, minlength=n)

    rows = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        mass = forecast(pair, y, i, tr, test)
        duel = mass + mass[rev]

        def conditional(x, t, weight=30, tr=tr, fold=fold):
            w = fit(x[y], t, np.arange(len(observed)), tr[:, observed].astype(float), True, pen=weight)
            return np.einsum("ij,ij->i", w[fold[i]], x)

        def direction(a, tr=tr, fold=fold):
            # Mirror training examples so the direction logit has no intercept.
            x = asym(a)
            X = np.r_[x[y], x[rev[y]]]
            w = fit(
                X,
                np.r_[np.ones(len(observed)), np.zeros(len(observed))],
                np.arange(len(X)),
                np.tile(tr[:, observed], 2) * 0.5,
                True,
                pen=35,
            )
            z = expit(np.einsum("ij,ij->i", w[fold[i]], x))
            np.testing.assert_allclose(z + z[rev], 1, atol=1e-5)
            return z

        q = direction(pair)
        controls = dict(
            raw=mass / duel.clip(min=1e-15),
            equal=np.full(len(i), 0.5),
            flip=1 - q,
            space=direction(models["space"]),
            aim=direction(models["aim"]),
            cue=direction(models["cue"]),
            swing=q,
        )
        known = group(y) > 0
        scores = {}
        conditional_scores = {}
        for name, z in controls.items():
            p = z * duel
            np.testing.assert_allclose(p + p[rev], duel, atol=1e-6)
            scores[name] = np.c_[
                group((p - y) ** 2) + (group(p) - group(y)) ** 2, (group(p * sign) - group(y * sign)) ** 2
            ]
            conditional_scores[name] = group(y * (1 - z) ** 2)[:, None]
        tests = [("swing", k) for k in controls if k != "swing"] + [("raw", "equal")]
        compare(rows, meta, g, use, 128, "opening", split, scores, tests, ["race", "direction"])
        compare(rows, meta, g, use & known, 128, "known_pair", split, conditional_scores, tests, ["orientation"])
        # Fit retention given a reply and integrate all 40 hypothetical replies.
        retention = expit(conditional(bank["joint"], rel > 0))
        rate = (tr[:, observed].astype(float) @ (rel > 0) / tr[:, observed].sum(1))[fold[i]]
        # Reversals among unresolved replies share one training frequency.
        rev_rate = (
            (tr[:, observed].astype(float) @ (rel < 0) + 0.5) / (tr[:, observed].astype(float) @ (rel <= 0) + 1)
        )[fold[i]]

        def retain(p, keep, rev_rate=rev_rate):
            return p * keep + (p * (1 - keep) * rev_rate)[rev]

        pred = dict(
            raw=mass,
            swing=duel * q,
            constant=retain(duel * q, rate),
            retain=retain(duel * q, retention),
            raw_retain=retain(mass, retention),
            even=retain(duel * 0.5, retention),
        )
        # Marginalize a second-stage forecast of a return kill on the reply shooter.
        reply_trade = expit(conditional(bank["joint"], traded[observed]))

        def frequency(mask, tr=tr, fold=fold):
            w = tr[:, observed].astype(float) * mask
            return ((w @ (rel > 0) + 0.5) / (w.sum(1) + 1))[fold[i]]

        kept = reply_trade * frequency(traded[observed]) + (1 - reply_trade) * frequency(~traded[observed])
        pred["trade"] = retain(duel * q, kept)
        direct, base, change = price(ctx, win, tr, test, target)
        vals = dict(direct=((direct - win) ** 2)[:, None])
        lead = {}
        for name, p in pred.items():
            a = np.c_[group(p * positive), group(p * ~positive)]
            diff = a - target
            signed = a[:, 0] - a[:, 1]
            lead[name] = np.c_[
                (diff**2).sum(1) + diff.sum(1) ** 2, (diff[:, 0] - diff[:, 1]) ** 2, (signed - allnet) ** 2
            ]
            vals[name] = ((base + (change * a).sum(1) - win) ** 2)[:, None]
        ref = pd.read_csv(OUT / "worldresource16.csv")
        # Compare to the pooled individual-risk model on exactly the same outcomes.
        from worldresource16 import resource

        u, slot, _, _, dead, _, _, xs = resource(ids, i, role, models, bank)
        side = np.where(slot < 5, -1.0, 1.0)
        np.testing.assert_array_equal((side * dead).reshape(n, 9).sum(1), allnet)
        counts = {name: a[:, 2:] for name, a in lead.items()}
        for key in ["base", "swing"]:
            x = xs[key]
            coef = fit(x, dead, np.arange(len(u)), tr[:, u].astype(float), True, pen=35)
            risk = expit(np.einsum("ij,ij->i", coef[fold[u]], x))
            err = ((side * risk).reshape(n, 9).sum(1) - allnet) ** 2
            counts["victim_" + key] = err[:, None]
            if key == "swing":
                row = ref[
                    (ref.split == split)
                    & (ref.design == "swing_vs_base")
                    & (ref.endpoint == "net_deaths")
                    & (ref.scope == "opening")
                ]
                np.testing.assert_allclose(err[use].mean(), row.one.item(), atol=1e-6)
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "all_deaths",
            split,
            counts,
            [(name, k) for name in ["retain", "raw", "constant"] for k in ["victim_base", "victim_swing"]],
            ["net_deaths"],
        )
        tests = [("retain", k) for k in pred if k != "retain"] + [("constant", "swing"), ("raw_retain", "raw")]
        compare(rows, meta, g, use, 128, "net", split, lead, tests, ["class", "signed", "net_deaths"])
        compare(rows, meta, g, use, 128, "net", split, vals, tests + [("retain", "direct")], ["win"])
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldduel16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
