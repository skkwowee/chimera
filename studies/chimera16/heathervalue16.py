"""Heather. Can Ts finish a fight before reclaiming a dropped C4?

Fixed primary before fitting. Strict T-win Brier of Heather vs Gentian
Combined among the 2605 ongoing preplant gun kills with unheld C4 and
a located release. Exact kill positions only, restricted to development.
All folds refit Access and Combined using only outer training labels.
No held forecasts enter training. Repeated clocks are weighted equally.
Paired series bootstrap intervals condition on fitted forecasts and
omit model-selection uncertainty. Development folds overlap.

Represent the next five seconds by all 36 joint remaining rosters.
Stop counting at the round end or strictly before plant, whichever
comes first. Model T losses by continuation logits and CT losses
conditioned on T losses. Price each possible pair of losses via the
current Access logit and a model of remaining numbers, objective and
tactical pressure. Integrate over the probability of a logged pickup
before round end within five seconds on each branch for located releases.
This is a joint distribution approximation, not a temporal simulation.
A single team wiped before plant forces the other team's victory.
Simultaneous depletions keep the fitted price. No pickups, death times,
plant times or identities after a forecast are legal model features.

Independent removes dependence in the CT hazard. Count omits recovery
from prices. Soft removes the terminal rule. Direct uses the same
pressure and coverage features without a future branch. Half averages
Heather with Combined. The pressure block uses angular and distance pressure on the
hardest-to-reach survivor and the closest duel. The estimates do not
identify actual player perception or intent. Death labels include all
recorded causes. The pickup target is any reported C4 recovery before
round end within five seconds. First uses the earliest preplant kill
and Initial the earliest located clock per round. Ties use source order.

Exploratory after observing better wipe Brier but worse round price.
Stock strengthens the direct wipe controls with indicators of each side's
exact living count. Bound clips Combined into the interval implied by
the joint probability of either side alone being wiped. Replace backs
out an implied nonterminal win value from Combined under Stock (if Stock
probabilities sum above one, use Combined instead), clips to [0,1], then
restores the modeled wipe mass. Terminal instead refits a win model on
training non-wipes alone with the usual Access offset. We also check
whether a simple 50% Terminal update improves Combined. A both-wiped
scenario is classed as ambiguous and retains the nonterminal price.
Scoring by first nominated clock and fixed threshold for each wipe avoids
selecting that clock by the future result. Alarm is first at 50% for T elimination and 20% for
CT elimination. Alarm lag runs to the last death on the chosen side among
correct alerts. Alerts over different sides use different thresholds.
"""

import numpy as np
import pandas as pd
from gentianvalue16 import (
    CACHE,
    FILE,
    ITEM,
    OUT,
    branch,
    branch_features,
    design,
    design_inputs,
    development,
    evaluate,
    first,
    fit,
    folds,
    ground,
    intercept,
    predictors,
    read,
)
from scipy.special import expit


def setup():
    z = read()
    ground(z)
    d, h = development()[:2]
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        rec = f["record"]
        pick = f["wait"] <= 320
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        held = (f["fields"][:, :, 0] & (z["x"][:, 1, :, 5] > 0)).any(1)
    pre = np.flatnonzero(z["open"] & ~z["plant"])
    release = ~held[pre] & (rec[pre, 0] > 0)
    k = pre[release]
    groups = predictors(z, k, rec)
    bundle = branch_features(z, k, groups)
    with np.load(CACHE) as f:
        z["ids"] = f["codes"]
        z["overlap"] = f["overlap"]
    z.update(
        raw=raw,
        d=d,
        pre=pre,
        release=release,
        groups=groups,
        bundle=bundle,
        k=k,
        pick=pick[pre] & release,
        rec=rec[pre],
    )
    return z


def losses(z):
    # Labels only. A plant at t ends preplant play before deaths at t.
    ix = z["pre"]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    with np.load(OUT / "fuseclock-local.npz") as f:
        clock = np.full(len(z["d"]), np.inf)
        clock[f["r"]] = f["tick"]
    death = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    z["last"] = np.zeros((len(ix), 2))
    start, end = np.searchsorted(death[:, 0], [z["r"][ix], z["r"][ix] + 1])
    out = np.zeros((len(ix), 10), bool)
    for q, i in enumerate(ix):
        log = death[start[q] : end[q]]
        lag = log[:, 1] - z["tick"][i]
        good = (lag > 0) & (lag <= 320) & (lag <= z["remaining"][i]) & (log[:, 1] < clock[z["r"][i]])
        out[q, log[good, 3]] = True
        np.maximum.at(z["last"][q], log[good, 3] // 5, lag[good] / 64)
    live = z["x"][ix, 1, :, 5] > 0
    assert not (out & ~live).any()
    qty = live.reshape(len(ix), 2, 5).sum(2)
    left = out.reshape(len(ix), 2, 5).sum(2)
    t, c = (qty == left).T
    y = z["frame"].win.to_numpy(float)[ix]
    print(
        "t,ct,both depleted; discordant",
        t.sum(),
        c.sum(),
        (t & c).sum(),
        (y[t & ~c] > 0).sum(),
        (y[c & ~t] == 0).sum(),
        flush=True,
    )
    return qty, left


def features(z):
    p = z["pre"]
    n = len(p)
    x = z["x"][p, 1].astype(float)
    live = x[:, :, 5] > 0

    def team(v):
        return v.reshape(n, 2, 5)

    def least(v):
        return team(np.where(live, v, 10)).min(2)

    g = z["geom"][p, 1]
    firing = (z["weapon"][p, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    good = enemy & live[:, None, :] & live[:, :, None]
    space = (g[:, :, :, 0] * good).max(1)
    aim = (g[..., 6] + 0.25 * g[..., 3]) * firing[:, :, None] * good
    threat = aim.max(1)
    hunted = team(threat)
    nearest = (g[..., 0] * good).max((1, 2))
    duration = np.maximum(0, 115 - z["seconds"][p])
    safe = least(space)
    # Require the farthest defender to come into range before time expires.
    reach = np.log(safe.clip(1e-8)) * 650 + duration[:, None] * 225 + 700
    hunt = np.c_[
        nearest,
        safe,
        expit(-reach / 400),
        hunted.max(2),
        hunted.sum(2),
        least(space + threat),
        team(firing * live).sum(2),
        team((aim.max(2) > 0) & (threat == 0)).sum(2),
    ]
    info, _, _, _ = z["bundle"]
    all_sites = (z["raw"]["access"] * z["sign"][:, None])[p, -34:-17]
    shared = np.c_[
        info[p, :3], info[p, 4:6], info[p, 8:12], np.exp(-duration / 10), all_sites[:, [0, 2, 4]], z["sign"][p]
    ]
    loc = np.zeros((n, 7))
    add = z["groups"]["reach"]
    # Nearest arrivals and side mass, immediate 5s access and course.
    loc[z["release"]] = add[:, [1, 6, 7, 12, -8, -7, -6]]
    return np.c_[shared, hunt, loc]


STEPS = np.arange(6)
TAKEN = np.array([(i, j) for i in STEPS for j in STEPS])


def hazard(x, qty, loss, u, v, side, linked):
    # Continuation P(loss > h | loss >= h). Only legal training events
    # enter the risk set. At inference score all feasible loss counts.
    count = qty[:, side]
    actual = loss[:, side]
    row, h = np.where(u[:, None] & (count[:, None] > STEPS) & (actual[:, None] >= STEPS))

    def context(level, other, have):
        arr = [level > 0, level, have - level == 1, level >= 2]
        if linked:
            arr.extend([other > 0, other, np.minimum(level, other)])
        return np.stack(np.broadcast_arrays(*arr), -1).astype(float)

    add = context(h, loss[row, 1 - side], count[row])
    w = fit(np.c_[x[row], add], (actual[row] > h).astype(float), 75)
    m = x.shape[1]
    levels = STEPS[None, None, :]
    opponents = STEPS[None, :, None] if linked else np.zeros((1, 1, 1))
    size = count[v, None, None]
    extra = context(levels, opponents, size)
    logit = (x[v] @ w[:m])[:, None, None] + extra @ w[m:]
    cont = expit(logit) * (size > levels)
    return np.cumprod(np.concatenate([np.ones_like(cont[:, :, :1]), cont[:, :, :-1]], 2), axis=2) * (1 - cont)


def marginal(x, qty, loss, u, v):
    t = hazard(x, qty, loss, u, v, 0, False)
    c = hazard(x, qty, loss, u, v, 1, True)
    solo = hazard(x, qty, loss, u, v, 1, False)
    law = (t.transpose(0, 2, 1) * c).reshape(-1, 36)
    independent = (t.transpose(0, 2, 1) * solo).reshape(-1, 36)
    np.testing.assert_allclose(law.sum(1), 1)
    return law, independent


def state(size, taken):
    le = size - taken
    t, c = le[..., 0], le[..., 1]
    a, b = taken[..., 0], taken[..., 1]
    return np.stack(
        np.broadcast_arrays(a, b, a > 0, b > 0, t == 0, c == 0, t == 1, c == 1, np.clip(t - c, -2, 2), np.sign(t - c)),
        axis=-1,
    ).astype(float)


def price(x, qty, loss, u, v, forecast, y, release, pick, law, independent):
    real = state(qty, loss)
    fake = state(qty[v, None, :], TAKEN[None])
    r = u & release
    design0 = np.c_[x, real]
    m = x.shape[1]
    b = fit(design0[r], pick[r].astype(float), 50)
    recovery = expit((x[v] @ b[:m])[:, None] + fake @ b[m:]) * release[v, None]
    ret = {}
    for name, extra in [("count", False), ("heather", True)]:
        design1 = np.c_[design0, pick] if extra else design0
        w = fit(design1[u], y[u], 120, forecast[u])
        start = (forecast[v] + x[v] @ w[:m])[:, None] + fake @ w[m : m + real.shape[1]]
        pay = expit(start)
        if extra:
            pay += (expit(start + w[-1]) - pay) * recovery
            ret["soft"] = (pay * law).sum(1)
            ret["pickup"] = (recovery * law).sum(1)
        dead = qty[v, None, :] == TAKEN
        pay = np.where(dead[:, :, 0] != dead[:, :, 1], dead[:, :, 1].astype(float), pay)
        ret[name] = (pay * law).sum(1)
        if extra:
            ret["independent"] = (pay * independent).sum(1)
    w = fit(x[u], y[u], 120, forecast[u])
    ret["direct"] = expit(forecast[v] + x[v] @ w)
    for j, key in enumerate(["eliminate_t", "eliminate_ct"]):
        ret[key] = (law * dead[:, :, j]).sum(1)
        ret[key + "_direct"] = expit(x[v] @ fit(x[u], (qty[u, j] == loss[u, j]).astype(float), 120))
        controls = np.c_[x, (qty[:, :, None] == STEPS[1:]).reshape(len(x), -1)]
        ret[key + "_stock"] = expit(controls[v] @ fit(controls[u], (qty[u, j] == loss[u, j]).astype(float), 120))
    ret["both"] = (law * dead.all(2)).sum(1)
    not_end = u & ~(qty == loss).any(1)
    ret["continuing"] = expit(forecast[v] + x[v] @ fit(x[not_end], y[not_end], 200, forecast[not_end]))
    return ret


def panel(z, s, features, qty, loss):
    r = z["r"]
    d = z["d"]
    raw = z["raw"]
    p = z["pre"]
    k = z["k"]
    y = d.win.to_numpy(float)
    won = np.where(z["sign"] > 0, y[r], 1 - y[r])
    with np.load(OUT / f"dahliavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        access = f["access"][p]
    bank = dict(access=access, combined=access.copy())
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    ids = z["ids"]
    coverage = np.zeros(len(p))
    for tr, te in zip(train, test, strict=True):
        if s == "clean":
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u = tr[r] & z["open"]
        a = u[p]
        b = te[r[p]]
        if not b.any():
            continue
        coverage[b] += 1
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        reg = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(reg, y[tr], 100)) * z["sign"]
        x = intercept(design(raw["access"], u))
        beta = fit(x[u], won[u], 300, prior[u])
        estimate = (prior + x @ beta) * z["sign"]
        np.testing.assert_allclose(expit(estimate[p[b]]), access[b], atol=1e-8)
        _, hard = branch(z, p, u, te[r], estimate, z["bundle"], raw)
        race = access.copy()
        loc = intercept(design(z["groups"]["race"], u[k]))
        coeff = fit(loc[u[k]], y[r[k[u[k]]]], 180, estimate[k[u[k]]])
        race[z["release"]] = expit(estimate[k] + loc @ coeff)
        bank["combined"][b] = (hard + race[b]) / 2
        x = intercept(design(features, a))
        law, ind = marginal(x, qty, loss, a, b)
        pred = price(x, qty, loss, a, b, estimate[p], y[r[p]], z["release"], z["pick"], law, ind)
        for key, prob in pred.items():
            bank.setdefault(key, np.full(len(p), np.nan))[b] = prob
    np.testing.assert_array_equal(coverage, 1)
    bank["half"] = (bank["heather"] + bank["combined"]) / 2
    pt = bank["eliminate_t"] - bank["both"]
    pc = bank["eliminate_ct"] - bank["both"]
    t, c = bank["eliminate_t_stock"], bank["eliminate_ct_stock"]
    onward = np.where(t + c < 1, (bank["combined"] - c) / (1 - t - c).clip(1e-9), bank["combined"]).clip(0, 1)
    bank["replace"] = pc + (1 - pt - pc) * onward
    bank["bound"] = np.clip(bank["combined"], pc, 1 - pt)
    bank["terminal"] = pc + (1 - pt - pc) * bank["continuing"]
    bank["semi"] = (bank["terminal"] + bank["combined"]) / 2
    assert all(np.isfinite(a).all() for a in bank.values())
    return bank


def main():
    z = setup()
    qty, loss = losses(z)
    f = features(z)
    p = z["pre"]
    frame = z["frame"].iloc[p].reset_index(drop=True)
    y = frame.win.to_numpy(float)
    r = z["r"][p]
    tick = z["tick"][p]
    k = np.flatnonzero(z["release"])
    head = first(r, tick, -p)
    initial = k[first(r[k], tick[k], -p[k])]
    scopes = dict(
        dropped=k,
        pre=np.arange(len(p)),
        first=head,
        initial=initial,
        late=k[z["seconds"][p[k]] >= 90],
        fresh=k[z["rec"][k, 2] == 0],
        stale=k[z["rec"][k, 2] > 0],
    )
    rows = []
    for s in ["strict", "teams", "maps", "clean"]:
        bank = panel(z, s, f, qty, loss)
        np.savez(OUT / f"heathervalue-{s}-local.npz", kills=z["kills"][p], located=z["release"], **bank)
        for name, q in scopes.items():
            if s != "strict" and name not in ["dropped", "pre", "first", "initial"]:
                continue
            tests = [("combined", "heather"), ("access", "heather"), ("combined", "half")]
            if name in ["dropped", "pre"]:
                tests += [("combined", a) for a in ["replace", "bound", "terminal", "semi"]]
                tests += [(a, "heather") for a in ["independent", "count", "soft", "direct"]]
            evaluate(
                rows,
                s,
                "kill",
                name,
                frame.iloc[q].reset_index(drop=True),
                y[q],
                {a: v[q] for a, v in bank.items()},
                tests,
                np.ones(len(q)),
            )
            w = rows[-len(tests)]
            if name in ["pre", "dropped"]:
                print(
                    s,
                    name,
                    len(q),
                    *(round(w[v], 7) for v in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                    flush=True,
                )
                for j, key in enumerate(["eliminate_t", "eliminate_ct"]):
                    evaluate(
                        rows,
                        s,
                        "kill",
                        name,
                        frame.iloc[q].reset_index(drop=True),
                        (qty[q, j] == loss[q, j]).astype(float),
                        {a: v[q] for a, v in bank.items()},
                        [(key + "_direct", key), (key + "_stock", key)],
                        np.ones(len(q)),
                        task=key,
                    )
        for j, key in enumerate(["eliminate_t", "eliminate_ct"]):
            threshold = 0.5 if j == 0 else 0.2
            candidates = np.flatnonzero(bank[key] >= threshold)
            if not len(candidates):
                continue
            q = candidates[first(r[candidates], tick[candidates], bank[key][candidates])]
            evaluate(
                rows,
                s,
                "kill",
                "alarm",
                frame.iloc[q].reset_index(drop=True),
                (qty[q, j] == loss[q, j]).astype(float),
                {a: v[q] for a, v in bank.items()},
                [(key + "_stock", key)],
                np.ones(len(q)),
                task=key,
            )
            hit = qty[q, j] == loss[q, j]
            rows[-1].update(
                threshold=threshold, hits=hit.sum(), lead=np.median(z["last"][q[hit], j]) if hit.any() else np.nan
            )
            if s == "strict":
                for i in q[np.argsort(-bank[key][q])[:2]]:
                    print(
                        "alarm",
                        key,
                        z["kills"][p[i]],
                        frame["map"].iat[i],
                        frame["round"].iat[i],
                        qty[i],
                        loss[i],
                        y[i],
                        bank[key][i],
                        z["last"][i, j],
                    )
        if s == "strict":
            for j in k[np.argsort(-abs(bank["combined"][k] - bank["heather"][k]))[:6]]:
                print(
                    "case",
                    z["kills"][p[j]],
                    frame["map"].iat[j],
                    frame["round"].iat[j],
                    z["seconds"][p[j]],
                    qty[j],
                    loss[j],
                    z["pick"][j],
                    y[j],
                    *(round(bank[v][j], 4) for v in ["combined", "heather", "eliminate_t", "eliminate_ct", "pickup"]),
                )
    pd.DataFrame(rows).to_csv(OUT / "heathervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
