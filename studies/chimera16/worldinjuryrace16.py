"""Competing paths to the first focal death and ordered return kills. Development only."""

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
    # Neither, victim alone, attacker alone by other/helper, both without/with exact trade.
    state = np.eye(6)[v.astype(int) + 2 * a + both + held + trade]
    vv = np.array([0, 1, 0, 0, 1, 1])
    aa = np.array([0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(state @ vv, v)
    np.testing.assert_array_equal(state @ aa, a)
    net = aa - vv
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

        def coef(x, label, subset=True, weights=w, idx=fold):
            ww = weights * subset
            assert (ww.sum(1) > 0).all()
            return np.vstack(
                [fit(x, 0.998 * label + 0.001, q, ww[b : b + 5], True, pen=30) for b in range(0, len(ww), 5)]
            )[idx]

        def prob(x, label, subset=True, model=coef):
            return expit((x * model(x, label, subset)).sum(1))

        def forecast(x, predict=prob, model=coef):
            pv = predict(x, v)
            co = model(np.c_[x, v], a)
            raw = (co[:, :-1] * x).sum(1)
            alive = expit(raw)
            dead = expit(raw + co[:, -1])
            ph = predict(x, held, a & ~v)
            pt = predict(x, trade, both)
            return np.c_[
                (1 - pv) * (1 - alive),
                pv * (1 - dead),
                (1 - pv) * alive * (1 - ph),
                (1 - pv) * alive * ph,
                pv * dead * (1 - pt),
                pv * dead * pt,
            ]

        chain = forecast(rich)

        happened = v | a
        tied = both & (vt == at)
        vf = vt < at
        af = at < vt
        assert np.array_equal(vf | af | tied, happened)
        # Model a rare same-tick outcome by training-fold incidence among focal deaths.
        tie = (w @ tied / (w @ happened))[fold]
        first = prob(rich, happened)
        direction = prob(rich, vf, vf | af)
        victim_first = first * (1 - tie) * direction
        attacker_first = first * (1 - tie) * (1 - direction)

        def paths(pv, pa, none, same, predict=prob, vf=vf, af=af):
            second_v = predict(rich, v, af)
            second_a = predict(rich, a, vf)
            exact = predict(rich, trade, vf & a)
            helper_given_alive = predict(rich, held, a & ~v)
            second = pv * second_a + pa * second_v + same
            only = pa * (1 - second_v)
            traded = pv * second_a * exact
            return np.c_[
                none,
                pv * (1 - second_a),
                only * (1 - helper_given_alive),
                only * helper_given_alive,
                second - traded,
                traded,
            ]

        race = paths(victim_first, attacker_first, 1 - first, first * tie)
        # Split the victim-first path by whether a return gun kill is possible.
        eligible = vf & (killer > 0) & (vt < 64)
        assert not (trade & ~eligible).any()
        possible = victim_first * prob(rich, eligible, vf)
        traded = possible * prob(rich, trade, eligible)
        other = prob(rich, a, eligible & ~trade) * (possible - traded) + prob(rich, a, vf & ~eligible) * (
            victim_first - possible
        )
        strict = race.copy()
        strict[:, 1] = victim_first - traded - other
        strict[:, 4] = other + first * tie + attacker_first * prob(rich, v, af)
        strict[:, 5] = traded
        # Attacker death first in the factorization, with separate victim fits per branch.
        reverse = prob(rich, a)
        dead = prob(rich, v, a)
        alive = prob(rich, v, ~a)
        ph = prob(rich, held, a & ~v)
        pt = prob(rich, trade, both)
        flip = np.c_[
            (1 - reverse) * (1 - alive),
            (1 - reverse) * alive,
            reverse * (1 - dead) * (1 - ph),
            reverse * (1 - dead) * ph,
            reverse * dead * (1 - pt),
            reverse * dead * pt,
        ]
        models = dict(chain=chain, race=race, ordered=strict, flip=flip)
        tests = [("race", "chain"), ("ordered", "chain"), ("ordered", "race"), ("flip", "chain"), ("ordered", "flip")]

        def errors(p):
            np.testing.assert_allclose(p.sum(1), 1)
            assert (p >= -1e-10).all()
            e = p - state
            return np.c_[
                (e**2).sum(1),
                e[:, 3] ** 2,
                e[:, 5] ** 2,
                (e @ net) ** 2,
                (e @ aa) ** 2,
                (e @ vv) ** 2,
                (e[:, 4] + e[:, 5]) ** 2,
            ]

        compare(
            rows,
            d,
            r,
            use,
            0,
            "sequence",
            split,
            {k: errors(p) for k, p in models.items()},
            tests,
            ["joint", "held", "trade", "net", "attacker", "victim", "both"],
        )
        delta = side[:, None] * net
        co = coef(np.c_[rich, (state * delta).sum(1)], y)
        value = expit((rich * co[:, :-1]).sum(1)[:, None] + co[:, -1, None] * delta)
        pred = {k: (value * p).sum(1) for k, p in models.items()}
        pred["direct"] = prob(rich, y)
        compare(
            rows,
            d,
            r,
            use,
            0,
            "price",
            split,
            {k: ((p - y) ** 2)[:, None] for k, p in pred.items()},
            tests + [(k, "direct") for k in models],
            ["winner"],
        )
        for name, p in models.items():
            for event, truth, estimate in [
                ("both", both, p[:, 4:].sum(1)),
                ("trade", trade, p[:, 5]),
                ("held", held, p[:, 3]),
            ]:
                take = use & (estimate >= 0.1)
                ok = take & truth
                audit.append(
                    dict(
                        split=split,
                        model=name,
                        event=event,
                        reads=use.sum(),
                        ties=tied[use].sum(),
                        actual=truth[use].sum(),
                        expected=estimate[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=estimate[take].sum(),
                        half=(ok & (at >= 32)).sum(),
                    )
                )
        print(split, rows[-1], flush=True)
    for suffix, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryrace16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
