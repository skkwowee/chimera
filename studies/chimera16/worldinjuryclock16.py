"""First-kill timing and remaining trade window. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjuryorder16 import OUT, compare, fit, folds, injury_data, load_forecasts


def main():
    d, r, keep, _, vt, at, helper, killer, side, base, full, signed, y, counts = injury_data(with_counts=True)
    t, c = counts.T
    own = np.where(side > 0, t, c)
    foe = t + c - own
    assert (own[keep] >= 2).all() and (foe[keep] >= 1).all()
    np.testing.assert_array_equal(own[keep], 1 + full[keep, base.shape[1]])
    a = at <= 64
    v = vt <= 64
    both = v & a
    trade = (helper > 0) & (killer > 0) & (vt < at)
    held = (helper > 0) & ~v
    assert not (trade & ~both).any() and not (held & ~a).any()
    gap = t - c
    size = (t + c - 6) / 4
    raw = np.c_[t, c, gap * size, own == 2, foe == 1, own - foe, side * size, side * (own == 2), side * (foe == 1)]
    rich = np.c_[signed, raw, base[:, 7:10] * size[:, None]]
    q = np.arange(len(r))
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

        def coef(x, label, subset=True, smooth=0.001, weights=w, idx=fold):
            ww = weights * subset
            assert (ww.sum(1) > 0).all()
            return np.vstack(
                [
                    fit(x, (1 - 2 * smooth) * label + smooth, q, ww[b : b + 5], True, pen=30)
                    for b in range(0, len(ww), 5)
                ]
            )[idx]

        def prob(x, label, subset=True, model=coef):
            return expit((x * model(x, label, subset)).sum(1))

        pv = prob(rich, v)
        co = coef(np.c_[rich, v], a)
        pa = expit((co[:, :-1] * rich).sum(1) + co[:, -1])
        pt = prob(rich, trade, both)
        # A kill on tick 64 leaves no later tick for a trade.
        first = (killer > 0) & (vt < 64) & (vt < at)
        assert not (trade & ~first).any()
        pk = prob(rich, first)
        ret = prob(rich, trade, first)
        # Conditional distribution of first kill time on eligible paths.
        remain = np.ones(len(r))
        mass = []
        for ceiling, lower in [(16, 0), (32, 16), (48, 32)]:
            rate = prob(rich, vt <= ceiling, first & (vt > lower))
            mass.append(remain * rate)
            remain = remain * (1 - rate)
        bins = np.column_stack([*mass, remain])
        np.testing.assert_allclose(bins.sum(1), 1)
        clock = np.log(np.array([56, 40, 24, 8]) / 32)
        tickbin = ((vt - 1) // 16).clip(0, 3).astype(int)
        co = coef(np.c_[rich, clock[tickbin]], trade, first)
        conditional = expit((co[:, :-1] * rich).sum(1)[:, None] + co[:, -1, None] * clock)
        preds = dict(
            chain=pv * pa * pt,
            direct=prob(rich, trade),
            raw=expit((rich * coef(rich, trade, smooth=0)).sum(1)),
            ordered=pk * ret,
            clock=pk * (bins * conditional).sum(1),
            reverse=pk * (bins[:, ::-1] * conditional).sum(1),
        )
        tests = [("clock", i) for i in ["direct", "ordered", "reverse", "chain"]] + [
            ("ordered", "chain"),
            ("direct", "chain"),
            ("raw", "direct"),
        ]
        compare(
            rows,
            d,
            r,
            use,
            0,
            "trade",
            split,
            {k: ((p - trade) ** 2)[:, None] for k, p in preds.items()},
            tests,
            ["brier"],
        )
        weight = 1 / np.bincount(r[keep], minlength=len(d))[r].clip(1)
        for name, p, label, subset in [(k, p, trade, keep) for k, p in preds.items()] + [
            ("victim", pv, v, keep),
            ("attackerGivenDeath", pa, a, v),
            ("tradeGivenBoth", pt, trade, both),
            ("first", pk, first, keep),
            ("tradeGivenFirst", ret, trade, first),
        ]:
            assert ((p >= 0) & (p <= 1)).all()
            for group, flag in [
                ("all", keep),
                ("low", p < 0.1),
                ("call", p >= 0.1),
                ("even", t == c),
                ("behind", own < foe),
                ("ahead", own > foe),
            ]:
                sel = use & subset & flag
                audit.append(
                    dict(
                        split=split,
                        model=name,
                        group=group,
                        reads=sel.sum(),
                        actual=label[sel].sum(),
                        expected=p[sel].sum(),
                        weighted=weight[sel].sum(),
                        weighted_actual=weight[sel] @ label[sel],
                        weighted_expected=weight[sel] @ p[sel],
                        half=(sel & trade & (at >= 32)).sum(),
                        late=(sel & trade & (at - vt >= 32)).sum(),
                    )
                )
        print(split, rows[-1], flush=True)
    for suffix, items in [("scores", rows), ("cal", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryclock16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
