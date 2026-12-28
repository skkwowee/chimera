"""Joint reply and casualty forecasts at nonlethal gun injuries. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjuryangles16 import OUT, compare, fit, folds, load_forecasts, panel, responses


def deaths(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    result = []
    for r, t, i, j in zip(z["r"], z["t"], z["i"], z["j"], strict=True):
        lo, hi = np.searchsorted(e[:, 0], [r, r + 1])
        _, stamp, a, b, gun, kind, _ = e[lo:hi].T
        dt = stamp - t
        died = (kind == 1) & (dt > 0) & (dt <= 64)
        victim = dt[died & (b == j)].min(initial=999)
        enemy = dt[died & (b == i)].min(initial=999)
        helper = died & (b == i) & (a >= 0) & (a // 5 == j // 5) & (a != j) & (gun == 1)
        result.append((victim, enemy, helper.any(), (died & (b == j) & (a == i) & (gun == 1)).any()))
    return np.array(result).T


def injury_data(with_counts=False, roster=None):
    z, d, bank, x, after, line, aim, old, earlier, _ = panel()
    if roster is not None:
        roster.update(z=z, x=x, after=after, line=line, aim=aim, old=old, earlier=earlier)
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    team = np.arange(10) // 5 == j[:, None] // 5
    mates = team & (after[:, :, 5] > 0) & (np.arange(10) != j[:, None])
    keep = (after[q, i, 5] > 0) & (after[q, j, 5] > 0) & mates.any(1)
    wait = responses(z) * 64
    vt, at, helper, killer = deaths(z)
    reply = wait > 0
    assert not (keep & reply & (wait > at)).any()
    sign = np.where(j < 5, 1, -1)
    dist = np.linalg.norm(x[:, :, :3] - x[q, j, None, :3], axis=2)
    near = np.exp(-dist / 450) * mates
    support = np.c_[mates.sum(1), near.max(1), near.sum(1), (near * aim[q, :, i]).sum(1)]
    base = bank["current"]
    full = np.c_[base, support, sign[:, None] * support]
    signed = np.c_[full, sign[:, None] * bank["basic"][:, [2, 3, 4, 10, 11, 12, 13, 16, 17, 18, 19]]]
    win = d.win.to_numpy()[r]
    data = d, r, keep, wait, vt, at, helper, killer, sign, base, full, signed, win
    if with_counts:
        return (*data, (after[:, :, 5] > 0).reshape(len(r), 2, 5).sum(2))
    return data


def main():
    d, r, keep, wait, vt, at, helper, killer, sign, base, full, signed, win = injury_data()
    q = np.arange(len(r))
    reply, victim, attacker = wait > 0, vt <= 64, at <= 64
    # Order of factorization is statistical. Actual timing is tabulated separately.
    state = np.indices((2, 2, 2)).reshape(3, -1).T
    rr, vv, aa = state.T
    observed = np.eye(8)[4 * reply + 2 * victim + attacker]
    net = aa - vv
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

        def coef(f, y, weights=w, idx=fold):
            return np.vstack(
                [fit(f, 0.998 * y + 0.001, q, weights[b : b + 5], True, pen=30) for b in range(0, len(weights), 5)]
            )[idx]

        def prob(f, y, model=coef):
            return expit((model(f, y) * f).sum(1))

        def forecast(f, model=coef, predict=prob):
            pr = predict(f, reply)

            def conditional(flags, possible, y):
                co = model(np.c_[f, flags], y)
                return expit((co[:, : f.shape[1]] * f).sum(1)[:, None] + co[:, f.shape[1] :] @ possible.T)

            pv = conditional(reply[:, None], rr[:, None], victim)
            pa = conditional(np.c_[reply, victim, reply & victim], np.c_[rr, vv, rr * vv], attacker)
            return np.where(rr, pr[:, None], 1 - pr[:, None]) * np.where(vv, pv, 1 - pv) * np.where(aa, pa, 1 - pa)

        chain = forecast(full)
        plain = forecast(base)
        margins = chain @ state
        independent = np.prod(np.where(state[None], margins[:, None], 1 - margins[:, None]), axis=2)
        np.testing.assert_allclose(independent @ state, margins, atol=1e-9)

        def errors(p):
            np.testing.assert_allclose(p.sum(1), 1)
            err = p - observed
            return np.c_[
                (err**2).sum(1),
                (err @ state) ** 2,
                (err @ (rr * aa * (1 - vv))) ** 2,
                (err @ (rr * aa * vv)) ** 2,
                (err @ net) ** 2,
            ]

        scores = {key: errors(p) for key, p in [("joint", chain), ("plain", plain), ("independent", independent)]}
        compare(
            rows,
            d,
            r,
            use,
            0,
            "casualty",
            split,
            scores,
            [("joint", "plain"), ("joint", "independent")],
            ["joint", "reply", "victim", "attacker", "standing", "both", "net"],
        )

        def price(flags, model=coef, design=full):
            co = model(np.c_[design, sign[:, None] * (observed @ flags)], win)
            raw = (co[:, : design.shape[1]] * design).sum(1)
            values = expit(raw[:, None] + sign[:, None] * (co[:, design.shape[1] :] @ flags.T))
            return lambda distribution: (values * distribution).sum(1)

        detailed = price(np.c_[state, rr * aa, rr * vv, aa * vv, rr * aa * vv])
        preds = dict(
            direct=prob(full, win),
            reply=price(rr[:, None])(chain),
            net=price(net[:, None])(chain),
            deaths=price(np.c_[aa, vv])(chain),
            joint=detailed(chain),
            independent=detailed(independent),
            plain=detailed(plain),
            signed=prob(signed, win),
            signedNet=price(net[:, None], design=signed)(chain),
            signedJoint=price(np.c_[state, rr * aa, rr * vv, aa * vv, rr * aa * vv], design=signed)(chain),
        )
        compare(
            rows,
            d,
            r,
            use,
            0,
            "price",
            split,
            {k: ((p - win) ** 2)[:, None] for k, p in preds.items()},
            [(k, "direct") for k in preds if k != "direct"]
            + [("signedNet", "signed"), ("signedJoint", "signed")]
            + [("joint", k) for k in ["reply", "deaths", "independent", "plain"]],
            ["winner"],
        )
        for label, flag in [
            ("none", ~reply),
            ("before", reply & (vt < wait)),
            ("same", reply & (vt == wait)),
            ("after", reply & (vt > wait) & victim),
            ("alive", reply & ~victim),
        ]:
            sel = use & flag
            audit.append(
                dict(
                    split=split,
                    order=label,
                    reads=sel.sum(),
                    victim=victim[sel].sum(),
                    attacker=attacker[sel].sum(),
                    helper=helper[sel].sum(),
                    trade=(sel & (helper > 0) & (killer > 0) & (vt < at)).sum(),
                    won=(win[sel] == (sign[sel] > 0)).sum(),
                )
            )
        print(split, use.sum(), flush=True)
    for key, items in [("scores", rows), ("order", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryorder16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
