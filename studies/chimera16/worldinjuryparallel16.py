"""Parallel casualty forecasts for the other eight slots. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagerescue16 import rotate
from worldinjuryorder16 import OUT, compare, fit, folds, injury_data, load_forecasts


def main(extension=None, prefix="worldinjuryparallel16"):
    roster = {}
    d, r, keep, _, vt, at, helper, killer, side, base, full, signed, y, counts = injury_data(
        with_counts=True, roster=roster
    )
    t, c = counts.T
    own = np.where(side > 0, t, c)
    foe = t + c - own
    assert (own[keep] >= 2).all() and (foe[keep] >= 1).all()
    np.testing.assert_array_equal(own[keep], 1 + full[keep, base.shape[1]])
    a = at <= 64
    v = vt <= 64
    gap = t - c
    size = (t + c - 6) / 4
    raw = np.c_[t, c, gap * size, own == 2, foe == 1, own - foe, side * size, side * (own == 2), side * (foe == 1)]
    rich = np.c_[signed, raw, base[:, 7:10] * size[:, None]]
    q = np.arange(len(r))

    z = roster["z"]
    x = roster["x"]
    i, j = z["i"], z["j"]
    alive = roster["after"][:, :, 5] > 0
    lag = np.full_like(alive, 999, dtype=int)
    parallel = np.zeros(len(r), bool)
    first = np.zeros((len(r), 10, 10), bool)
    lead = np.zeros(len(r))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k in q:
        lo, hi = np.searchsorted(log[:, 0], [r[k], r[k] + 1])
        _, stamp, src, dst, gun, kind, _ = log[lo:hi].T
        dt = stamp - z["t"][k]
        died = (kind == 1) & (dst >= 0) & (dst < 10) & (dt > 0) & (dt <= 64)
        np.minimum.at(lag[k], dst[died], dt[died])
        other = (src >= 0) & (src < 10) & (src // 5 != dst // 5) & (gun == 1)
        for focal in (i[k], j[k]):
            other &= (src != focal) & (dst != focal)
        parallel[k] = (died & other).any()
        if parallel[k]:
            lead[k] = dt[died & other].min()
            selected = died & other & (dt == lead[k])
            first[k, src[selected], dst[selected]] = True
    np.testing.assert_array_equal(lag[q, i], at)
    np.testing.assert_array_equal(lag[q, j], vt)
    missing = ((lag <= 64) & ~alive).any(1)
    external = alive.copy()
    external[q, i] = False
    external[q, j] = False
    u, s = np.where(external & keep[:, None])
    side2 = np.where(s < 5, -1, 1)
    enemy = (np.arange(10) // 5 != s[:, None] // 5) & alive[u]
    victim = (lag[u, s] <= 64).astype(float)

    def total(f):
        return np.bincount(u, f, minlength=len(r))

    n = total(np.ones(len(u))).clip(1)
    actual = total(side2 * victim)

    def graph(l, f):
        incoming = l[u, :, s] & enemy
        outgoing = l[u, s] & enemy
        threat = f[u, :, s] * enemy
        focus = f[u, s] * enemy
        return np.c_[
            incoming.sum(1),
            outgoing.sum(1),
            threat.max(1),
            focus.max(1),
            (incoming & ~outgoing).sum(1),
            (threat * (~outgoing)).sum(1),
        ]

    current = graph(roster["line"], roster["aim"])
    stale = graph(roster["old"], roster["earlier"])
    peer = rotate(2 * u + (s >= 5))
    dist = np.linalg.norm(x[u, :, :3] - x[u, s, None, :3], axis=2)
    row = np.arange(len(u))
    pos = np.c_[
        np.ones(len(u)),
        side2,
        side[u] * side2,
        x[u, s, 5] / 100,
        x[u, s, 6] / 100,
        x[u, s, 7] / 4500,
        x[u, s, 8].clip(0, 30) / 30,
        x[u, s, 9:11],
        x[u, s, 14].clip(0, 1),
        enemy.sum(1),
        (np.exp(-dist / 650) * enemy).sum(1),
        ((dist < 750) & enemy).sum(1),
        np.exp(-dist[row, i[u]] / 450),
        np.exp(-dist[row, j[u]] / 450),
    ]
    variants = dict(
        local=pos,
        angle=np.c_[pos, current[:, :4]],
        full=np.c_[pos, current],
        old=np.c_[pos, stale],
        swap=np.c_[pos, current[peer]],
    )
    matched = np.c_[rich, np.column_stack([total(side2 * col) for col in variants["full"][:, 3:].T])]
    rows = []
    audit = []
    for split in ["teams", "maps", "strict"]:
        mask, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), mask)
        use = mask & keep
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        w = train * keep / np.bincount(r[keep], minlength=len(d))[r].clip(1)
        fold = test.argmax(0)

        def coef(x, label, subset=True, weights=w, idx=fold):
            ww = weights * subset
            assert (ww.sum(1) > 0).all()
            return np.vstack(
                [fit(x, 0.998 * label + 0.001, q, ww[b : b + 5], True, pen=30) for b in range(0, len(ww), 5)]
            )[idx]

        def prob(x, label, subset=True, model=coef):
            return expit((x * model(x, label, subset)).sum(1))

        pa = prob(rich, a)
        pv1 = prob(rich, v, a)
        pv0 = prob(rich, v, ~a)
        focal = np.c_[(1 - pa) * pv0, (1 - pa) * (1 - pv0) + pa * pv1, pa * (1 - pv1)]
        fn = side[:, None] * np.arange(-1, 2)
        observed = side * (a.astype(int) - v)

        def price(inputs, extra, model=coef, observed=observed, fn=fn, focal=focal):
            target = np.c_[observed, actual] if extra else observed[:, None]
            co = model(np.c_[inputs, target], y)
            raw = (inputs * co[:, : inputs.shape[1]]).sum(1)
            val = raw[:, None] + fn * co[:, inputs.shape[1], None]
            if not extra:
                return (expit(val) * focal).sum(1)
            return (expit(val[:, :, None] + co[:, -1, None, None] * np.arange(-4, 5)) * focal[:, :, None]).sum(1)

        values = price(matched, True)
        predictions = dict(direct=prob(matched, y), pair=price(matched, False), prior=price(rich, False))
        if extension is not None:
            extension(
                rows,
                audit,
                d,
                r,
                use,
                keep,
                split,
                w,
                fold,
                roster,
                external,
                first,
                lead,
                matched,
                coef,
                observed,
                focal,
                fn,
                predictions,
                y,
            )
            continue
        scores = {}
        for name, f in variants.items():
            weights = w[:, u] / n[u]
            co = np.vstack(
                [fit(f, victim, np.arange(len(u)), weights[b : b + 3], True, pen=30) for b in range(0, len(w), 3)]
            )
            p = expit((f * co[fold[u]]).sum(1))
            scores[name] = np.c_[total((p - victim) ** 2) / n, (total(side2 * p) - actual) ** 2]
            # Convolve independent Bernoulli deaths outside the two focal slots.
            grid = np.zeros_like(alive, float)
            grid[u, s] = p
            mass = np.zeros((len(r), 9))
            mass[:, 4] = 1
            for slot in range(10):
                rate = grid[:, slot, None]
                mass = mass * (1 - rate) + rate * np.roll(mass, -1 if slot < 5 else 1, axis=1)
            np.testing.assert_allclose(mass @ np.arange(-4, 5), total(p * side2), atol=1e-8)
            predictions[name] = (mass * values).sum(1)
            for threshold in [0.1, 0.25, 0.5]:
                take = use[u] & (p >= threshold)
                ok = take & (victim > 0)
                audit.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        missing=missing[use].sum(),
                        parallel=parallel[use].sum(),
                        candidates=use[u].sum(),
                        events=victim[use[u]].sum(),
                        expected=p[use[u]].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=p[take].sum(),
                        half=(ok & (lag[u, s] >= 32)).sum(),
                    )
                )
        tests = [("full", k) for k in variants if k != "full"]
        compare(rows, d, r, use, 0, "parallel", split, scores, tests, ["player", "net"])
        compare(
            rows,
            d,
            r,
            use,
            0,
            "price",
            split,
            {k: ((p - y) ** 2)[:, None] for k, p in predictions.items()},
            tests + [("full", "direct"), ("full", "pair"), ("pair", "prior"), ("pair", "direct"), ("full", "prior")],
            ["winner"],
        )
        print(split, audit[-1], flush=True)
    for suffix, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
