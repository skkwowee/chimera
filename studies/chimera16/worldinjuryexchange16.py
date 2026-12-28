"""Manpower and trade attribution for nonlethal injuries. Development only."""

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
        plain = forecast(signed)

        def errors(p):
            np.testing.assert_allclose(p.sum(1), 1)
            e = p - state
            return np.c_[(e**2).sum(1), e[:, 3] ** 2, e[:, 5] ** 2, (e @ net) ** 2]

        compare(
            rows,
            d,
            r,
            use,
            0,
            "sequence",
            split,
            {"rich": errors(chain), "plain": errors(plain)},
            [("rich", "plain")],
            ["joint", "held", "trade", "net"],
        )
        delta = side[:, None] * net
        exchange = np.broadcast_to(aa * vv, delta.shape)
        attr = side[:, None] * np.eye(6)[[3, 5], None, :]

        def price(*flags, model=coef, chain=chain):
            arr = np.stack(flags, axis=2)
            obs = (state[:, :, None] * arr).sum(1)
            co = model(np.c_[rich, obs], y)
            values = expit(
                (rich * co[:, : rich.shape[1]]).sum(1)[:, None] + (arr * co[:, None, rich.shape[1] :]).sum(2)
            )
            return (values * chain).sum(1)

        identity = [delta, exchange, *attr]
        context = [
            delta * size[:, None],
            exchange * gap[:, None],
            exchange * size[:, None],
            side[:, None] * aa * (foe == 1)[:, None],
            side[:, None] * vv * (own == 2)[:, None],
        ]
        pred = dict(
            signed=prob(signed, y),
            direct=prob(rich, y),
            net=price(delta),
            exchange=price(delta, exchange),
            identity=price(*identity),
            size=price(delta, exchange, *context),
            joint=price(*identity, *context),
        )
        tests = [(k, "direct") for k in pred if k != "direct"] + [
            ("identity", "exchange"),
            ("joint", "size"),
            ("size", "exchange"),
            ("joint", "identity"),
        ]
        compare(
            rows, d, r, use, 0, "price", split, {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, tests, ["winner"]
        )
        for name, group in [
            ("all", use),
            ("five", use & (t == 5) & (c == 5)),
            ("four", use & (t == 4) & (c == 4)),
            ("ahead", use & (own > foe)),
            ("behind", use & (own < foe)),
        ]:
            for key, event, p, delay in [("trade", trade, chain[:, 5], at), ("held", held, chain[:, 3], at)]:
                call = group & (p >= 0.1)
                ok = call & event
                audit.append(
                    dict(
                        split=split,
                        group=name,
                        event=key,
                        reads=group.sum(),
                        events=(group & event).sum(),
                        forecast=p[group].sum(),
                        calls=call.sum(),
                        correct=ok.sum(),
                        false=(call & ~event).sum(),
                        expected=p[call].sum(),
                        half=(ok & (delay >= 32)).sum(),
                    )
                )
        print(split, rows[-1], flush=True)
    for suffix, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryexchange16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
