"""Andradite. Who can finish a wounded opponent and how does it affect round forecasts?

Primary is conditional named finisher Brier in strict development when
a recent attacker AND another opposing player remain alive. Predict the
killer given a fatal first contact, using a conditional logit over live
opponents. Compare joint movement, geometry and damage history to the
same model with the prior wound source reassigned to a living opponent.
Identity is evaluated only after the event. Prospectively also integrate
over the event not occurring, and score a finish by a different attacker
and the focal team's victory. No true future identities at prediction.

Use Hiddenite +128 clocks in ongoing rounds and each still-live player who
took more damage during ticks +1..128. Recent means dealt positive gun
damage to this player in that interval, not at or before the initial
injury. Fresh need not mean a new fight. Fatal means death by opposing
gunfire on the tick of first opposing gun damage in the next 192 ticks.
This can include multiple bullets. First selects earliest decision per
round and breaks ties by original row order. No opponent information
restriction for this replay analysis. View estimates include smoke, flash
and map rays and are not actual perception. No causal claims.

Direct uses current material, health, aim, team strength, firing,
live recent attackers and cover summaries. Binary integrates probabilities
of fatal and nonfatal branches. Identity splits the fatal branch by
recent vs fresh killer. Cover instead separates trades (killer dies to
gunfire by a surviving teammate in the following 64 ticks, same round)
using available teammate sightlines toward each candidate and marginalizing
over the candidate probabilities. Retrospective rows show information
value of learning a future branch perfectly, never live predictions.
Calibrate prices by training logistic regressions on realized outcomes
within each legal training fold. No held scores enter fitting.
Secondary after inspecting trade frequency: look for earlier intervention.
Select the highest immediate geometrical threat using aim, sight, range,
recent wounds and ammunition. Predict whether a teammate kills that
opponent with a gun by 192, strictly before the wounded player's next
gun damage, with no fatal first hit to the wounded player in 192 ticks.
Neither involvement nor causation is established. The preempt model
splits the nonfatal branch accordingly and retains Cover for fatalities.
Test the teammate angles rotated to the next living opposing target or
lagged 32 ticks while holding threat selection fixed. The matched
direct refit knows current attack and support angles to that same threat.
The first .40 preemption alert per round selects the largest probability
in a tick tie. No filtering on future contact. Recent attack and assigned
sight may partly encode the same prior exposure. For the identity task,
mean is confidence on the highest-ranked candidate and observed is count.
Series bootstrap holds fits fixed. Exploratory overlapping development
refits, with repeated windows and possible repeated deaths.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from hiddenitevalue16 import OUT, SPLIT, boot, events, geometry, samples, v
from scipy.optimize import minimize
from scipy.special import expit, softmax


def prepare(z):
    x = samples(z)
    t = z["t"]
    a, j, r, who, tick = [x[k] for k in ("a", "j", "r", "who", "tick")]
    n = len(a)
    row = np.arange(n)
    slots = np.arange(10)
    order = t["order"][a]
    ids, ix = np.unique(a, return_inverse=True)
    with np.load(OUT / "refugegrid-local.npz") as archive:
        which = np.searchsorted(archive["off"], [96, 128])
        np.testing.assert_array_equal(archive["off"][which], [96, 128])
        pos = archive["x"][t["e"][ids, None], which]
        pos = np.take_along_axis(pos, t["order"][ids, None, :, None], axis=2)
    geo = geometry(z["d"], pos, z["r"][ids], z["clock"][ids, None] + np.array([1.5, 2]))
    cur = pos[ix, 1]
    live = cur[:, :, 5] > 0
    np.testing.assert_array_equal(cur[row, j, 5] / 100, x["hp"])
    rival = live & (slots // 5 != j[:, None] // 5)
    friend = live & ~rival & (slots != j[:, None])
    ev, fall, killer, gun = events(z["d"], t)
    own = ev[(ev[:, 2] >= 0) & (ev[:, 4] == 1)]
    dmg = own[(own[:, 5] == 0) & (own[:, 3] >= 0) & (own[:, 6] > 0) & (own[:, 2] // 5 != own[:, 3] // 5)]
    fire = own[own[:, 5] == 2]

    def age(tab, hit):
        source = tab[:, 0].astype(np.int64) * 10 + tab[:, 2]
        q = r[:, None] * 10 + order
        if hit:
            source = source * 10 + tab[:, 3]
            q = q * 10 + who[:, None]
        stamp = np.sort(source * 10**8 + tab[:, 1])
        query = q * 10**8 + tick[:, None]
        return np.minimum(9999, query - np.r_[-(10**15), stamp][stamp.searchsorted(query, side="right")])

    recent = age(dmg, True)
    fireage = age(fire, False)
    assert np.array_equal(recent.min(1), x["age"])
    seen = recent < 128
    past = seen & rival
    new = ~seen & rival
    choice = past.any(1) & new.any(1)
    fatal = x["target"]["firstkill"]
    src = killer[r, who]
    actual = (order == src[:, None]) & fatal[:, None]
    assert (actual.sum(1) == fatal).all() and not (actual & ~rival).any()
    fresh = (actual & new).any(1)
    src = src.clip(0)
    back = killer[r, src]
    dt = fall[r, src] - fall[r, who]
    trade = (
        fatal
        & (dt > 0)
        & (dt <= 64)
        & gun[r, src]
        & (back >= 0)
        & (back // 5 == who // 5)
        & (fall[r, back.clip(0)] > fall[r, src])
    )
    assert not (trade & (back == who)).any()
    print("fatal/fresh/trade", fatal.sum(), fresh.sum(), trade.sum(), "mixed", choice.sum(), flush=True)
    for label, ii in {
        "different possible": choice,
        "only recent": ~new.any(1),
        "all recent dead": seen.any(1) & ~past.any(1),
        "no gun": ~seen.any(1),
    }.items():
        print(label, ii.sum(), fatal[ii].sum(), fresh[ii].sum(), trade[ii].sum(), flush=True)

    def shapes(k):
        g = geo[ix, k]
        q = g[row, :, j]
        p = g[row, j]

        def best(col):
            return (g[:, :, :, col] * friend[:, :, None]).max(1)

        ready = (pos[ix, k, :, 8] > 0) & (pos[ix, k, :, 9] == 0)
        return np.stack(
            [
                q[:, :, 0],
                q[:, :, 1],
                q[:, :, 2],
                q[:, :, 3],
                q[:, :, 4],
                q[:, :, 6],
                q[:, :, 7],
                p[:, :, 6],
                ready,
                ready * q[:, :, 6],
                best(0),
                best(3),
                best(6),
                best(7),
            ],
            axis=2,
        ).astype(float)

    here = shapes(1)
    prior = shapes(0)
    np.testing.assert_allclose((here[:, :, 5] * rival).max(1), x["expo"])
    peer = np.where(rival, rotate(rival), slots)
    wrong = recent[row[:, None], peer]
    np.testing.assert_array_equal((wrong < 128).sum(1), seen.sum(1))
    gear = np.stack([cur[:, :, 5] / 100, cur[:, :, 7] / 4500, np.exp(-fireage / 24)], axis=2)

    def actor(geom, age):
        return np.concatenate((geom, gear, np.stack([age < 128, np.exp(-age / 24)], 2)), 2)

    pack = dict(
        full=actor(here, recent),
        wrong=actor(here, wrong),
        lag=actor(prior, recent),
        anon=np.concatenate((here, gear), 2),
    )

    def peak(mask):
        return (here * mask[:, :, None]).max(1)[:, [0, 5, 9, 12]]

    health = x["hp"]
    ownraw = np.c_[
        x["basic"],
        health,
        health <= 0.30,
        (0.30 - health).clip(0),
        x["expo"] * (health <= 0.30),
        past.sum(1),
        new.sum(1),
        peak(past),
        peak(new),
    ]
    # Select the rival only on estimates available at the decision.
    danger = (
        here[:, :, 5] * (1 + here[:, :, 8]) + 0.3 * here[:, :, 0] + 0.15 * here[:, :, 4] + 0.15 * np.exp(-recent / 24)
    )
    top = np.where(rival, danger, -1).argmax(1)
    enemy = order[row, top]
    opp = fall[r, enemy] - tick
    ally = killer[r, enemy]
    assist = (ally >= 0) & (ally != who) & (ally // 5 == who // 5) & (fall[r, ally.clip(0)] > fall[r, enemy])
    preempt = (~fatal) & (opp > 0) & (opp <= 192) & (opp < x["gap"]) & assist & gun[r, enemy]
    can = friend.any(1)
    assert not ((preempt | trade) & ~can).any()
    print("preemptions", preempt.sum(), flush=True)
    primary = np.c_[here[row, top, :10], gear[row, top], past[row, top]]
    support = dict(preempt=here[row, top, 10:], stale=prior[row, top, 10:], rotated=here[row, peer[row, top], 10:])
    x["target"]["preempt"] = preempt
    x.update(support=support, primary=primary, opp=opp, top=enemy, can=can, ally=ally)
    x.update(raw=ownraw, rival=rival, actual=actual, pack=pack, choice=choice, new=new, past=past, seen=seen)
    x["target"].update(fresh=fresh, trade=trade, identity=actual)
    return x


def rank(features, x, u, w):
    f = features[u]
    mask = x["rival"][u]
    target = x["actual"][u]

    def loss(theta):
        p = softmax(np.where(mask, f @ theta, -1e6), axis=1)
        err = -np.log(p[target].clip(1e-30)).sum() + 2 * (theta @ theta)
        grad = np.einsum("ni,nij->j", p - target, f) + 4 * theta
        return err, grad

    opt = minimize(loss, np.zeros(f.shape[2]), method="L-BFGS-B", jac=True)
    assert opt.success
    return softmax(np.where(x["rival"][w], features[w] @ opt.x, -1e6), axis=1)


def predict(z, x, s):
    target = x["target"]
    y = target["win"]
    fatal = target["firstkill"]
    a = x["a"]
    ns = len(y)
    names = list(x["pack"])
    tab = {k: np.zeros((ns, 10)) for k in names}
    win = {
        k: np.zeros(ns)
        for k in ["direct", "binary", "identity", "cover", "observed", "observed_cover", "observed_identity"]
    }
    risk = np.zeros(ns)
    worked = np.zeros(ns, dtype=int)
    trade_p = np.zeros(ns)
    trade_mean = np.zeros(ns)
    protect = {k: np.zeros(ns) for k in ["summary", *x["support"]]}
    win.update(
        {k: np.zeros(ns) for k in ["preempt", "observed_preempt", "observed_cover_plus", "direct_plus", "cover_plus"]}
    )
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        u = tr[a]
        w = te[a]
        worked[w] += 1
        assert not (u & w).any()
        dead = u & fatal
        for k in names:
            tab[k][w] = rank(x["pack"][k], x, dead, w)
        raw = v.intercept(v.design(x["raw"], u))
        win["direct"][w] = expit(raw[w] @ v.fit(raw[u], y[u], 125))
        risk[w] = expit(raw[w] @ v.fit(raw[u], fatal[u].astype(float), 125))
        # Conditional trade model, trained only on realized finisher rows.
        mat = x["pack"]["full"]
        rows = np.where(dead)[0]
        x0 = mat[rows, x["actual"][dead].argmax(1)]
        m = x0.mean(0)
        sd = x0.std(0).clip(0.05)
        beta = v.fit(v.intercept((x0 - m) / sd), target["trade"][dead].astype(float), 60)
        cover = expit(beta[0] + (mat[w] - m) / sd @ beta[1:])
        cond = (cover * tab["full"][w]).sum(1) * x["can"][w]
        trade_mean[w] = risk[w] * target["trade"][dead & x["can"]].mean() * x["can"][w]
        trade_p[w] = risk[w] * cond
        chance = (x["new"][w] * tab["full"][w]).sum(1)
        for k, target_name, q in [("binary", None, None), ("identity", "fresh", chance), ("cover", "trade", cond)]:
            truth = 5 * fatal[:, None]
            if target_name:
                truth = np.c_[truth, 5 * target[target_name]]
            matprice = np.c_[raw[u], truth[u]]
            beta = v.fit(matprice, y[u], 125)
            logit = raw[w] @ beta[: raw.shape[1]]
            first = logit + 5 * beta[raw.shape[1]]
            after = expit(first)
            if target_name:
                after = after * (1 - q) + expit(first + 5 * beta[-1]) * q
            win[k][w] = expit(logit) * (1 - risk[w]) + after * risk[w]
            actual = "observed_" + k if target_name else "observed"
            win[actual][w] = expit(logit + truth[w] @ beta[raw.shape[1] :])
        valid = u & ~fatal & x["can"]
        paired = np.c_[raw, 0.6 * v.design(x["primary"], u)]
        for name in protect:
            feat = paired if name == "summary" else np.c_[paired, 0.6 * v.design(x["support"][name], u)]
            ps = expit(feat[w] @ v.fit(feat[valid], target["preempt"][valid].astype(float), 125))
            protect[name][w] = ps * (1 - risk[w]) * x["can"][w]
        plus = np.c_[paired, 0.6 * v.design(x["support"]["preempt"], u)]
        win["direct_plus"][w] = expit(plus[w] @ v.fit(plus[u], y[u], 125))
        for name in ["preempt", "cover_plus"]:
            truth = np.c_[fatal, target["trade"]].astype(float) * 5
            if name == "preempt":
                truth = np.c_[truth, 5 * target["preempt"]]
            model = v.fit(np.c_[plus[u], truth[u]], y[u], 125)
            prior = plus[w] @ model[: plus.shape[1]]
            coef = 5 * model[plus.shape[1] :]
            weights = protect["preempt"][w] if name == "preempt" else np.zeros(w.sum())
            p = (
                expit(prior) * (1 - risk[w] - weights)
                + expit(prior + coef[0]) * (risk[w] - trade_p[w])
                + expit(prior + coef[0] + coef[1]) * trade_p[w]
            )
            if name == "preempt":
                p += expit(prior + coef[2]) * weights
            win["observed_" + name][w] = expit(prior + truth[w] @ model[plus.shape[1] :])
            win[name][w] = p
    assert (worked == 1).all()
    tab["uniform"] = x["rival"] / x["rival"].sum(1, keepdims=True)
    fresh = {k: risk * (x["new"] * p).sum(1) for k, p in tab.items()}
    return dict(identity=tab, win=win, fresh=fresh, trade=dict(cover=trade_p, rate=trade_mean), preempt=protect)


def main():
    z = v.setup()
    x = prepare(z)
    row = np.arange(len(x["r"]))
    group = dict(
        all=row,
        first=v.first(x["r"], x["tick"], -row),
        mixed=row[x["choice"]],
        forced=row[~x["past"].any(1)],
        dead_source=row[x["seen"].any(1) & ~x["past"].any(1)],
        no_prior=row[~x["seen"].any(1)],
    )
    rows = []
    for s in SPLIT:
        scores = predict(z, x, s)
        for label, g in group.items():
            if s != "strict" and label not in ("all", "mixed", "first"):
                continue
            for task, pred in scores.items():
                ix = g[x["target"]["firstkill"][g]] if task == "identity" else g
                stat = boot(x, ix)
                truth = x["target"][task][ix].astype(float)

                def brier(p, truth=truth):
                    return ((truth - p) ** 2).reshape(len(p), -1).sum(1)

                if task == "win":
                    comparisons = [
                        ("direct", "binary"),
                        ("binary", "identity"),
                        ("binary", "cover"),
                        ("direct", "cover"),
                        ("direct", "observed"),
                        ("observed", "observed_cover"),
                        ("observed", "observed_identity"),
                        ("direct", "direct_plus"),
                        ("direct_plus", "preempt"),
                        ("cover_plus", "preempt"),
                        ("direct_plus", "observed_preempt"),
                        ("observed_cover_plus", "observed_preempt"),
                    ]
                elif task == "trade":
                    comparisons = [("rate", "cover")]
                elif task == "preempt":
                    comparisons = [(k, "preempt") for k in ["summary", "rotated", "stale"]]
                else:
                    comparisons = [(k, "full") for k in ["anon", "lag", "uniform", "wrong"]]
                for ref, k in comparisons:
                    p, q = pred[k][ix], pred[ref][ix]
                    err = brier(p)
                    base = brier(q)
                    item = dict(
                        split=s,
                        scope=label,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(ix),
                        rounds=len(np.unique(x["r"][ix])),
                        observed=truth.sum(),
                        mean=p.mean(),
                        brier=err.mean(),
                        base=base.mean(),
                        **stat(base - err),
                    )
                    if task == "identity":
                        item.update(
                            mean=p.max(1).mean(),
                            correct=(truth.argmax(1) == p.argmax(1)).sum(),
                            novel=x["target"]["fresh"][ix].sum(),
                            trade=x["target"]["trade"][ix].sum(),
                            delayed=(x["gap"][ix] >= 32).sum(),
                        )
                    rows.append(item)
        p = scores["preempt"]["preempt"]
        calls = np.flatnonzero(p >= 0.4)
        ids = calls[v.first(x["r"][calls], x["tick"][calls], p[calls])]
        assert len(ids)
        ok = x["target"]["preempt"][ids]
        lag = x["opp"][ids]
        err = (p[ids] - ok) ** 2
        base = (scores["preempt"]["rotated"][ids] - ok) ** 2
        rows.append(
            dict(
                split=s,
                scope="call40",
                task="preempt",
                model="preempt",
                ref="rotated",
                n=len(ids),
                rounds=len(ids),
                observed=ok.sum(),
                mean=p[ids].mean(),
                brier=err.mean(),
                base=base.mean(),
                delayed=(ok & (lag >= 32)).sum(),
                lead64=(ok & (lag >= 64)).sum(),
                **boot(x, ids)(base - err),
            )
        )
        print(s, "preemptions", len(ids), ok.sum(), p[ids].mean(), "lead32", (ok & (lag >= 32)).sum(), flush=True)
        if s == "strict":
            p = scores["preempt"]["preempt"]
            q = scores["preempt"]["rotated"]
            for i in [ids[(p[ids] * ok * (lag >= 32)).argmax()], ids[(p[ids] * (~ok)).argmax()]]:
                print(
                    "prevent",
                    x["d"].iloc[x["r"][i]][["series", "demo", "round"]].to_dict(),
                    x["tick"][i],
                    x["who"][i],
                    x["hp"][i],
                    x["top"][i],
                    x["ally"][i],
                    x["opp"][i],
                    x["gap"][i],
                    p[i],
                    q[i],
                    x["target"]["preempt"][i],
                    x["target"]["win"][i],
                )
            score = scores["fresh"]["full"]
            alt = scores["fresh"]["wrong"]
            pool = row[(x["target"]["fresh"]) & (x["gap"] >= 32) & x["choice"]]
            for i in [pool[(score - alt)[pool].argmax()], row[(score * x["choice"]).argmax()]]:
                print(
                    "case",
                    x["d"].iloc[x["r"][i]][["series", "demo", "round"]].to_dict(),
                    x["tick"][i],
                    "player",
                    x["who"][i],
                    "HP",
                    x["hp"][i],
                    "next",
                    x["gap"][i],
                    "conditional",
                    scores["identity"]["full"][i].round(2),
                    "prior",
                    x["past"][i],
                    "order",
                    z["t"]["order"][x["a"][i]],
                    "actual",
                    x["actual"][i],
                    "fresh",
                    score[i],
                    "wrong",
                    alt[i],
                    "win",
                    x["target"]["win"][i],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "andraditevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
