"""Euclase. Can the active arsenal explain next-death gains in win pricing?

Primary fixed before scoring: strict paired Brier of Reserve vs Timer
on the full preplant Salal impact sample. Both price the same held
Monazite casualty counts with Bayberry. Reserve adds half the change
in conditional log odds from exposing the win model to each side's
actual drawn weapons and their ability to fire. This is an exploratory
spectator correction applied inside each of 36 possible count states,
without changing the death forecast. Unknown guns, switches and
collector outcomes beyond impact are not imputed as known behavior.

On each legal outer training fold, fit a compact roster and objective
logit conditional on actual loss counts by +128, with a regular preplant
clock prior fitted on that same fold. Add tactical variables with a
single penalized Newton update including nuisance coefficients.
No held scores enter fitting. The same construction without casualty
terms tests a direct update on the pre-Timer Integrate forecasts.
Actual deaths and wins are training labels or scoring targets only.

Delay tests opportunity lost while a loaded gun is unavailable. Class
tests weapon family without delay. Reserve includes both, reload, low
ammunition, burst and accuracy, plus how exposed a temporarily unable
player is and whether other live allies have ready long guns. Earlier
ages timers by 16 ticks. Swap rotates weapons among living teammates,
preserving side totals. These ablations are refits. Integrate and Timer
retain their own training and identical Bayberry conversion. First_all
keeps one impact per round, first the earliest active line each round.
Intervals are paired by series on fixed predictions. Panels overlap.
After Reserve failed, a separate mechanical diagnostic (Thin) removes
only the Integrate probability of a kill by a currently loaded shooter
before their attack timer permits a shot. Treat time as uniform in each
bin. The expected count removed per side is distributed proportionally
over all casualties on that side using binomial thinning. No replacement
kills are assumed. Check stale and wrong-side-member timing, and the
incremental effect of removing kills in the first 8 ticks by players
without an identified loaded gun (Draw). This deliberately approximate
accounting omits possible substitutions and delayed follow-ups.
Wait means a loaded gun delayed more than 25 ticks. Exposed additionally
requires incoming or outgoing visual aim above .5 on that player.
Development only, with no claim about individual knowledge or causality.
"""

import numpy as np
import pandas as pd
from allanitenet16 import align, lines
from allanitescore16 import OUT, SPLIT, boot, groups, v
from bastnasitebay16 import path as ledger
from bastnasiteclock16 import path as old
from bastnasitevalue16 import prepare
from monazitenet16 import EDGES, features, path, read
from scipy.special import comb, expit, logit


def data(z):
    t = z["t"]
    live = t["live"]
    n = len(live)
    now, name = read(t)
    fresh, left = features(t, now, name)
    earlier, _ = features(t, now, name, 16)
    slot = np.arange(10)
    other = slot[:, None] // 5 != slot // 5
    pair = live[:, :, None] & live[:, None, :] & other
    incoming = (t["geom"][:, 3, :, :, 6] * pair).max(1)
    targeting = (t["geom"][:, 3, :, :, 6] * pair).max(2)
    contact = np.maximum(incoming, targeting)
    pos = t["pos"][:, :, 3]
    hp = pos[:, :, 5] / 100
    cash = pos[:, :, 7] / 5000
    amount = z["count"].clip(1)

    def total(x):
        return x.reshape(n, 2, 5, -1).sum(2)

    def stack(x):
        u = total(x)
        return u[:, 0] - u[:, 1]

    def arsenal(f):
        loaded = f[:, :, 8]
        delay = 1 - np.exp(f[:, :, 19])
        ready = loaded * (1 - delay)
        rifle = f[:, :, :5].sum(2)
        long_ready = ready * rifle
        cover = total(long_ready).squeeze(-1).repeat(5, 1) - long_ready
        wait = delay * contact
        delay_only = stack(np.stack([delay, wait, delay * incoming, delay * targeting, delay * cash, delay * hp], 2))
        classes = stack(f[:, :, :8])
        quality = np.stack(
            [
                ready,
                long_ready,
                loaded,
                rifle,
                ready * contact,
                long_ready * contact,
                rifle * hp,
                f[:, :, 9],
                f[:, :, 10],
                f[:, :, 14] * contact,
                f[:, :, 15] * targeting,
                wait * (cover < 0.5),
                wait * (cover >= 0.5),
                (cash > 0.6) * (1 - ready) * live * incoming,
            ],
            2,
        )
        return np.c_[delay_only, classes, stack(quality)], delay_only, classes

    full, delay, classes = arsenal(fresh)
    options = dict(
        reserve=full,
        delay=delay,
        classes=classes,
        earlier=arsenal(earlier)[0],
        swap=arsenal(fresh[np.arange(n)[:, None], z["peer"]])[0],
    )
    delayed = (fresh[:, :, 8] > 0) & (left > 25)
    rich = total(cash * live)[:, :, 0] / amount
    guns = total((fresh[:, :, :5].sum(2) > 0) & live)[:, :, 0]
    return (
        options,
        dict(
            wait=delayed.any(1),
            exposed=(delayed & (contact > 0.5)).any(1),
            no_wait=~delayed.any(1),
            unequal=abs(rich[:, 0] - rich[:, 1]) > 0.35,
            thin=amount.min(1) <= 2,
            short_rifles=(guns.min(1) == 0),
        ),
        left,
        name,
        (fresh, earlier),
    )


def step(x, y, prior, u, w, design, ctxgrid):
    # Eliminate base coefficients via the Schur complement; retain the
    # induced base shift. Ridge is identical across all augmented fits.
    x0 = x[u]
    off = prior[u]
    beta = v.fit(x0, y[u], 300, off)
    p = expit(off + x0 @ beta)
    h = p * (1 - p)
    a = (x0.T * h) @ x0 + np.diag(np.r_[0, np.full(len(beta) - 1, 300)])
    inv = np.linalg.inv(a)

    def score(b):
        if ctxgrid is None:
            return x[w] @ b
        k = ctxgrid.shape[2]
        return (x[w, :-k] @ b[:-k])[:, None] + ctxgrid[w] @ b[-k:]

    out = dict()
    for key, f in design.items():
        extra = f[u]
        b = (x0.T * h) @ extra
        effect = inv @ b
        mat = (extra.T * h) @ extra + np.eye(extra.shape[1]) * 300 - b.T @ effect
        coef = np.linalg.solve(mat, extra.T @ (y[u] - p))
        shift = f[w] @ coef
        out[key] = (shift[:, None] if ctxgrid is not None else shift) - score(effect @ coef)
    base = score(beta) + (prior[w, None] if ctxgrid is not None else prior[w])
    return base, out


def prune(z, s, kit, counts, prices):
    with np.load(old(s, "integrate")) as f:
        timing = f["time"].astype(float)
    n = len(counts)
    shooter = (1 - np.arange(10) // 5)[:, None] * 5 + np.arange(5)
    d = np.arange(36)
    size = np.stack([d % 6, d // 6], axis=1)
    count_mean = counts @ size
    fresh, stale = kit
    states = dict(thin=fresh, stale_thin=stale, peer_thin=fresh[np.arange(n)[:, None], z["peer"]], draw=fresh)
    prices_out = {}
    base = counts.reshape(n, 6, 6)

    def kernel(rescue):
        j = np.arange(6)
        a = j[:, None]
        prob = rescue[:, None, None]
        return comb(a, j) * (prob ** (a - j).clip(0)) * (1 - prob) ** j

    for key, f in states.items():
        unavailable = ((f[..., 11, None] * 64 - 1 - EDGES) / np.diff(np.r_[0, EDGES]) + 1).clip(0, 1)
        if key == "draw":
            unavailable[:, :, 0] = np.where(f[:, :, 8] > 0, unavailable[:, :, 0], 1)
        blocked = (unavailable[:, shooter] * timing).sum((2, 3)).reshape(n, 2, 5).sum(2)
        assert (blocked <= count_mean + 1e-5).all()
        rate = (blocked / count_mean.clip(1e-10)).clip(0, 1)
        law = (kernel(rate[:, 1]).transpose(0, 2, 1) @ base @ kernel(rate[:, 0])).reshape(n, 36)
        np.testing.assert_allclose(law.sum(1), 1, atol=1.0e-6)
        np.testing.assert_allclose(law @ size, count_mean - blocked, atol=1.0e-5)
        prices_out[key] = (law * prices).sum(1)
    return prices_out


def evaluate(z, s, features, ctx, state, grid, kit):
    t, d, r, y = z["t"], z["d"], z["r"], z["y"]
    n = len(r)

    def get(file):
        with np.load(file) as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            return f["count"].astype(float)

    law = get(path(s, "timer"))
    prev = get(old(s, "integrate"))
    with np.load(ledger(s)) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        prices = f["cost"]
        assert (law * ~f["active"]).sum(1).max() < 1e-7
        bay = f["bay"]
    timer = (prices * law).sum(1)
    integrate = (prices * prev).sum(1)

    def shifted(prob, delta):
        return expit(logit(prob.clip(1.0e-9, 1 - 1.0e-9)) + 0.5 * delta)

    preds = dict(timer=timer, integrate=integrate, bay=bay)
    preds.update(prune(z, s, kit, prev, prices))
    train, test = v.folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    split, held = v.splits(d, t, s)
    observed = grid[np.arange(n), state]
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, w = tr[r], te[r]
        np.testing.assert_array_equal(split[j], u)
        np.testing.assert_array_equal(held[j], w)
        assert not (u & w).any()
        prior = v.offset(z, tr, False)
        x = v.intercept(v.design(ctx, u))
        ff = {k: 0.5 * v.design(m, u) for k, m in features.items()}
        direct, ds = step(x, y, prior, u, w, ff, None)
        price, cs = step(np.c_[x, observed], y, prior, u, w, ff, grid)

        def assign(key, value, w=w):
            if key not in preds:
                preds[key] = np.full(n, np.nan)
            preds[key][w] = value

        assign("compact_direct", expit(direct))
        assign("direct_guns", expit(direct + ds["reserve"]))
        assign("compact_count", (law[w] * expit(price)).sum(1))
        assign("count_guns", (law[w] * expit(price + cs["reserve"])).sum(1))
        for k in cs:
            assign(k, (law[w] * shifted(prices[w], cs[k])).sum(1))
            if k in ("reserve", "delay", "classes"):
                assign(k + "_direct", shifted(integrate[w], ds[k]))
        assign("no_timer", (prev[w] * shifted(prices[w], cs["reserve"])).sum(1))
        assign("full", (law[w] * expit(logit(prices[w].clip(1e-9, 1 - 1e-9)) + cs["reserve"])).sum(1))
    for p in preds.values():
        assert np.isfinite(p).all()
    return preds


def main():
    z = v.setup()
    z["mask"] = lines(align(z["t"]), "active").astype(bool)
    feats, masks, left, weapon, kit = data(z)
    _, _, ctx, state, grid, _ = prepare(z)
    scope = groups(z)
    scope = {k: scope[k] for k in ("all", "first_all", "first", "active", "empty", "multiple")}
    scope.update({k: np.where(use)[0] for k, use in masks.items()})
    stats = {k: boot(z, i) for k, i in scope.items()}
    tests = [
        ("timer", "reserve"),
        ("integrate", "timer"),
        ("integrate", "delay_direct"),
        ("integrate", "reserve_direct"),
        ("integrate", "classes_direct"),
        ("reserve_direct", "timer"),
        ("no_timer", "reserve"),
        ("compact_direct", "direct_guns"),
        ("compact_count", "count_guns"),
        ("direct_guns", "count_guns"),
        ("timer", "delay"),
        ("timer", "classes"),
        ("swap", "reserve"),
        ("earlier", "reserve"),
        ("timer", "full"),
        ("bay", "reserve"),
        ("integrate", "thin"),
        ("thin", "timer"),
        ("thin", "draw"),
        ("stale_thin", "thin"),
        ("peer_thin", "thin"),
    ]
    rows = []
    y = z["y"]
    for s in SPLIT:
        pred = evaluate(z, s, feats, ctx, state, grid, kit)
        for tag, i in scope.items():
            for ref, key in tests:
                if tag not in ("all", "first_all") and (s != "strict" or (ref, key) not in tests[:7] + tests[-5:]):
                    continue
                p = pred[key][i]
                a = pred[ref][i]
                err = (p - y[i]) ** 2
                base = (a - y[i]) ** 2
                ece = abs(np.bincount(np.minimum((p * 10).astype(int), 9), weights=p - y[i])).sum() / len(i)
                rows.append(
                    dict(
                        split=s,
                        scope=tag,
                        model=key,
                        ref=ref,
                        n=len(i),
                        brier=err.mean(),
                        baseline=base.mean(),
                        mean=p.mean(),
                        observed=y[i].mean(),
                        ece=ece,
                        shift=abs(p - a).mean(),
                        **stats[tag](base - err),
                    )
                )
        print(s, [(key, round(float(np.mean((p - y) ** 2)), 7)) for key, p in pred.items()], flush=True)
        if s == "strict":
            t = z["t"]
            for a, b in [("reserve", "timer"), ("timer", "integrate")]:
                k = np.argmax(abs(pred[a] - pred[b]) * masks["exposed"])
                print(
                    k,
                    z["d"].iloc[z["r"][k]][["series", "demo", "round"]],
                    t["clock"][k],
                    t["i"][k],
                    t["j"][k],
                    z["count"][k],
                    y[k],
                    weapon[k, 1],
                    left[k],
                    t["dt"][k],
                    {
                        n: round(float(pred[n][k]), 4)
                        for n in ["timer", "integrate", "reserve", "delay_direct", "thin", "draw"]
                    },
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "euclasevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
