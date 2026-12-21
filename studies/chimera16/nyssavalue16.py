"""Nyssa. Does a projected C4 carrier loss connect survival to planting?

Development only. Primary fixed before scoring: strict all-clock T-win
Brier of Rowan Credit adjusted by the change in log odds from Meranti's
independent branch model to Coupled, compared with unadjusted Credit.
No fitted forecast enters any fit. All designs fixed at the pause.
Fit and standardize on training clocks only. Compare strict event,
team and map exclusion with separate team and map refits. The latter
can share a series across maps. Review balances series, round and pause.
Series bootstrap intervals condition on predictions and exclude the
effects of exploratory development search. No reserve use.

Balance is four-way by five seconds (no death, more T deaths, equal
nonzero, more CT deaths). The event of losing the carrier means death
of the T holding C4 at the pause by five seconds, even after a handoff
or plant. This is not the event of dropping C4 before a plant. No
current carrier gives zero risk. Condition on Tree balance probabilities
and reconcile Tree's per-player mortality marginal with those balance
weights. In discretionary branches use training-only log odds of holder
death by balance, shifting by one scalar per pause until they integrate
to the predicted slot probability clipped to feasibility. For example,
a 1vN T deficit forces holder death when this T has C4. A CT deficit
against a sole CT prevents any T death. Never inspect future life at
inference. Compare a cyclic living T and Split Tree when
available.

Condition the probability of any plant by 15s on balance and loss. Fit
the win head on the same eight balance x plant indicators as Meranti
plus additive carrier loss and its interaction with a plant. Estimate
all values inside each fold from realized training labels. Integrate
over all branches at inference. Preserve shifts conditional plant logits
to maintain the original Race plant forecast. Flat assigns all branches
the same plant probability. Independent reproduces Meranti (no holder
in the win head, product of both marginals). Swap remaps only holder
death probabilities, leaving route and C4 position unchanged. Split
uses Split Tree in place of Tree. Only the hindsight diagnostic uses
true branch labels on held games. It is not an available predictor
or a hard statistical upper bound. Labels are partially overlapping
horizons and do not order the events or establish a causal effect.
Secondary diagnostics added after the first results. Joint16 is summed
Brier over all 16 states. Carrier5 scores the named holder's death by
five seconds. Legal reconciles the slot probability with Tree balance.
Solo means precisely one living T and a held C4. Multi requires two
or more. Stall is holder death by five and no plant by 15s. Product
uses unmodified slot probability and no-plant probability. Matched
uses reconciled mortality and the Coupled plant marginal but ignores
association. Flat uses reconciled mortality and Meranti plant. For
each model score the first eligible probability >=.20 for stall and
>=.50 for 15s plant, keeping every miss. Lead is seconds to holder
death for a correct stall or to planting for a correct plant. Timely
requires one second for stall and five seconds for plant. Outside
means no current holder zone flag. No future filter enters an alert.

Positive gains reduce Brier. Sumac Average is a heavily selected
development reference. Secondary transfer is also fixed and uncalibrated.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from gapfresh16 import rotate
from history16 import OUT, development
from jarrahvalue16 import logistic, odds
from merantibank16 import FILE
from merantivalue16 import predictors, prepare
from order16 import weights
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def outcomes(z):
    r = z["r"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        balance = np.array([0, 1, 2, 3, 1, 2, 3])[f["path"]]
        death = f["lag"] <= 320
    assert not (death & ~z["live"]).any()
    nt, nc = z["live"].reshape(len(r), 2, 5).sum(2).T
    holder_loss = (death & z["c"]).any(1)
    b = np.arange(4)[None, :]
    allowed = z["held"][:, None] & (b > 0) & ((b != 3) | (nc[:, None] >= 2))
    forced = z["held"][:, None] & (nt[:, None] == 1) & ((b == 1) | (b == 2))
    assert not (forced & ~allowed).any()
    ix = np.arange(len(r)), balance
    assert (allowed[ix] | ~holder_loss).all() and (holder_loss | ~forced[ix]).all()
    return dict(balance=balance, loss=holder_loss.astype(int), allowed=allowed, forced=forced)


def fit(d, z, y, s, race):
    r = z["r"]
    n = len(r)
    a = y["balance"]
    b = y["loss"]
    hit = z["targets"]["plant15"].astype(int)
    win = z["targets"]["win"]
    # Branch axes: balance, current holder lost, plant.
    ia, ib, ic = [x.flatten() for x in np.indices((4, 2, 2))]
    plain = np.eye(8)[2 * ia + ic, 1:]
    full = np.c_[plain, ib, ib * ic]
    code = 4 * a + 2 * b + hit
    plant = np.c_[np.eye(4)[ia[::2], 1:], ib[::2]]
    base = np.zeros((n, 16))
    price = np.zeros_like(base)
    chance = np.zeros((n, 8))
    priors = np.full((n, 4), np.nan)
    optional = y["allowed"] & ~y["forced"]
    for tr, te in zip(*folds(d, r, s), strict=True):
        u = np.c_[design(z["simple"], tr), design(race, tr)]
        train, test = u[tr], u[te]
        size = train.shape[1] + 1
        for response, terms, labels, head in (
            (win, plain, code, base),
            (win, full, code, price),
            (hit.astype(float), plant, 2 * a + b, chance),
        ):
            coef = logistic(train, terms[labels[tr]], response[tr])
            head[te] = (coef[0] + test @ coef[1:size])[:, None] + terms @ coef[size:]
        for k in range(4):
            sel = tr & (a == k) & optional[:, k]
            priors[te, k] = logit((b[sel].sum() + 0.5) / (sel.sum() + 1))
    assert np.isfinite(priors).all()
    return dict(
        plain=expit(base).reshape(n, 4, 2, 2),
        full=expit(price).reshape(n, 4, 2, 2),
        plant=chance.reshape(n, 4, 2),
        priors=priors,
    )


def shift(logits, weights, target):
    """Binary exponential tilt preserving the row marginal after clipping."""
    lo, hi = np.full(len(logits), -45.0), np.full(len(logits), 45.0)
    for _ in range(32):
        mid = (lo + hi) * 0.5
        p = expit(logits + mid[:, None])
        less = (p * weights).sum(1) < target
        lo = np.where(less, mid, lo)
        hi = np.where(less, hi, mid)
    out = expit(logits + mid[:, None])
    np.testing.assert_allclose((out * weights).sum(1), target, atol=1.0e-7)
    return out


def mass(z, y, f, s, key, swap=False):
    r = z["r"]
    pred = load(f"merantinet-{s}-{key}", r, "pred")[0].astype(float)
    rate = np.c_[pred[:, 0], pred[:, 1:4] + pred[:, 4:7]]
    np.testing.assert_allclose(rate.sum(1), 1.0, atol=1e-6)
    rate /= rate.sum(1)[:, None]
    mortality = pred[:, 21:31]
    if swap:
        mortality = np.take_along_axis(mortality, rotate(z["live"]), axis=1)
    aim = (mortality * z["c"]).sum(1)
    forced = y["forced"]
    optional = y["allowed"] & ~forced
    left = aim - (rate * forced).sum(1)
    w = rate * optional
    target = left.clip(0, w.sum(1))
    risk = forced.astype(float) + optional * shift(f["priors"], w, target)
    assert not (risk[~y["allowed"]] > 0).any()
    weight = rate[:, :, None] * np.stack([1 - risk, risk], axis=2)
    np.testing.assert_allclose(weight.sum((1, 2)), 1.0, atol=1e-7)
    return weight, aim


def alerts(rows, z, y, s, pred, stall):
    r = z["r"]
    group = z["g"]["group"]
    f = z["frame"]
    series = pd.factorize(f.series)[0]
    m = series.max() + 1
    rng = np.random.default_rng(79021)
    reps = rng.multinomial(m, np.full(m, 1 / m), size=5000)
    with np.load(OUT / "merantibank-local.npz") as archive:
        np.testing.assert_array_equal(r, archive["r"])
        lag = np.where(z["c"], archive["lag"], 999).min(1)
    with np.load(OUT / f"merantivalue-{s}-local.npz") as archive:
        np.testing.assert_array_equal(r, archive["r"])
        delay = archive["delay"]
        original = archive["call"]
        zone = archive["zone"]
    np.testing.assert_array_equal(lag <= 320, y["loss"].astype(bool))
    np.testing.assert_array_equal(delay <= 15, z["targets"]["plant15"])

    def first(v):
        ix = np.flatnonzero(v)
        ix = ix[np.unique(group[ix], return_index=True)[1]]
        return np.isin(np.arange(len(r)), ix)

    raw = pred[1]
    np.testing.assert_array_equal(first(raw["meranti"] >= 0.5), original)
    stopped = (lag <= 320) & (delay > 15)

    def report(task, bank, goal, lead, threshold, minlead):
        for key, p in bank.items():
            use = first(p >= threshold)
            ix = use & goal
            aimed = ix & (lead >= minlead)
            mass = reps @ np.bincount(series[use], minlength=m)
            succ = reps @ np.bincount(series[ix], minlength=m)
            prec = succ[mass > 0] / mass[mass > 0]
            rows.append(
                dict(
                    split=s,
                    task=task,
                    policy="first",
                    scope="all",
                    model=key,
                    n=use.sum(),
                    series=len(np.unique(series[use])),
                    rounds=len(np.unique(group)),
                    threshold=threshold,
                    hits=ix.sum(),
                    misses=(use & ~goal).sum(),
                    minlead=minlead,
                    timely=aimed.sum(),
                    outside_timely=(aimed & ~zone).sum(),
                    obs=goal[use].mean() if use.any() else np.nan,
                    mean=p[use].mean() if use.any() else np.nan,
                    lead=np.median(lead[ix]) if ix.any() else np.nan,
                    precision_low=np.quantile(prec, 0.025) if prec.size else np.nan,
                    precision_high=np.quantile(prec, 0.975) if prec.size else np.nan,
                )
            )
            if s == "strict":
                print(task, key, use.sum(), ix.sum(), aimed.sum(), flush=True)

    report("plant_call", raw, delay <= 15, delay, 0.50, 5)
    report("stall_call", stall, stopped, lag / 64, 0.20, 1)
    np.savez(
        OUT / f"nyssavalue-{s}-local.npz",
        r=r,
        plant15=raw["coupled"],
        meranti=raw["meranti"],
        stall=stall["coupled"],
        carrier5=pred[2]["legal"],
        win=pred[0]["coupled"],
        call=first(raw["coupled"] >= 0.5),
        warn=first(stall["coupled"] >= 0.2),
        delay=delay,
        lag=lag,
        stopped=stopped,
        zone=zone,
        holder=np.where(z["held"], z["c"].argmax(1), -1),
        slot=pred[2]["slot"],
    )


def integrate(z, y, f, s):
    r = z["r"]
    n = len(r)
    (p,) = load(f"merantivalue-{s}", r, "plant15")
    tree, aim = mass(z, y, f, s, "tree")
    swap, _ = mass(z, y, f, s, "tree", True)
    static = np.broadcast_to(p[:, None, None], tree.shape)
    plant = expit(f["plant"])
    anchored = shift(f["plant"].reshape(n, 8), tree.reshape(n, 8), p).reshape(n, 4, 2)

    def branches(q, event):
        return q[..., None] * np.stack([1 - event, event], axis=3)

    def mean(v):
        return v.sum((1, 2, 3))

    basis = branches(tree, static)
    probs = {"independent": mean(basis * f["plain"])}
    choice = dict(
        coupled=branches(tree, plant), flat=basis, preserve=branches(tree, anchored), swap=branches(swap, plant)
    )
    if s == "strict":
        split, _ = mass(z, y, f, s, "split_tree")
        choice["split"] = branches(split, plant)
    for k, q in choice.items():
        np.testing.assert_allclose(mean(q), 1.0, atol=1e-7)
        probs[k] = mean(q * f["full"])
    probes = dict(meranti=p, coupled=(plant * tree).sum((1, 2)), swap=(plant * swap).sum((1, 2)))
    selected = tree[:, :, 1].sum(1)
    carrier = dict(slot=aim, legal=selected, wrong=swap[:, :, 1].sum(1))
    # Realized held labels are for diagnostic scores only.
    a, b = y["balance"], y["loss"]
    h = z["targets"]["plant15"].astype(int)
    truth = np.eye(16)[4 * a + 2 * b + h].reshape(n, 4, 2, 2)
    costs = {k: mean((law - truth) ** 2) for k, law in choice.items()}
    witness = dict(coupled=probs["coupled"], hindsight=mean(truth * f["full"]))
    stall = {k: v[:, :, 1, 0].sum(1) for k, v in choice.items()}
    stall["product"] = aim * (1 - p)
    stall["matched"] = selected * (1 - probes["coupled"])
    return probs, probes, carrier, costs, witness, stall


def record(rows, z, y, s, pred):
    probs, plant, carrier, costs, witness, stall = pred
    alerts(rows, z, y, s, pred, stall)
    target = z["targets"]
    for policy in ("clock", "review"):
        bank = probs.copy()
        tests = [(k, "coupled") for k in bank if k != "coupled"]
        if s == "strict":
            for key, source, field in [("credit", "rowan", "credit"), ("sumac", "sumac", "average")]:
                name = key + "_delta"
                p = load(f"{source}blend-{s}-{policy}", z["r"], field)[0]
                bank[key] = p
                bank[name] = expit(odds(p) + odds(probs["coupled"]) - odds(probs["independent"]))
                tests.append((key, name))
        scopes = dict(all=np.arange(len(z["r"])))
        if s == "strict" and policy == "clock":
            scopes.update(first=z["g"]["first"], late=np.flatnonzero(z["left"] <= 25), held=np.flatnonzero(z["held"]))
        if policy == "clock":
            size = z["live"][:, :5].sum(1)
            scopes.update(
                held=np.flatnonzero(z["held"]),
                solo=np.flatnonzero(z["held"] & (size == 1)),
                multi=np.flatnonzero(z["held"] & (size > 1)),
            )
        for scope, idx in scopes.items():
            frame = z["frame"].iloc[idx].reset_index(drop=True)
            w = weights(frame) if policy == "review" else np.ones(len(idx))

            def score(task, truth, values, checks, frame=frame, w=w, idx=idx, scope=scope, policy=policy):
                for v in values.values():
                    assert np.isfinite(v).all()
                evaluate(
                    rows,
                    s,
                    policy,
                    scope,
                    frame,
                    truth[idx],
                    {k: v[idx] for k, v in values.items()},
                    checks,
                    w,
                    task=task,
                )
                for rec in rows[-len(checks) :]:
                    delta = values[rec["model"]][idx] - values[rec["ref"]][idx]
                    rec["rms"] = np.sqrt(np.average(delta**2, weights=w))
                    if policy == "clock" and (scope == "all" or rec["ref"] == "credit"):
                        print(
                            s,
                            scope,
                            task,
                            rec["ref"],
                            rec["model"],
                            *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high")),
                            flush=True,
                        )

            if scope not in ("solo", "multi"):
                score("win", target["win"], bank, tests)
            if policy == "clock" and scope == "all":
                score("plant15", target["plant15"], plant, [("meranti", "coupled"), ("swap", "coupled")])
                score("privileged", target["win"], witness, [("coupled", "hindsight")])
                from rotateroute16 import bootstrap

                ci = bootstrap(development()[0], z["r"])
                for k, v in costs.items():
                    if k == "coupled":
                        continue
                    q = costs["coupled"]
                    rows.append(
                        dict(
                            split=s,
                            policy=policy,
                            task="joint16",
                            scope=scope,
                            ref=k,
                            model="coupled",
                            n=len(idx),
                            base=v.mean(),
                            score=q.mean(),
                            **ci(v - q),
                        )
                    )
            if policy == "clock" and scope in ("held", "solo", "multi"):
                score(
                    "stall",
                    y["loss"] * (1 - target["plant15"]),
                    stall,
                    [(k, "coupled") for k in stall if k != "coupled"],
                )
                score("carrier5", y["loss"].astype(float), carrier, [("slot", "legal"), ("wrong", "legal")])


def main():
    d = development()[0]
    z = prepare(d)
    y = outcomes(z)
    race = predictors(z)["race"]
    rows = []
    for s in SPLITS:
        f = fit(d, z, y, s, race)
        p = integrate(z, y, f, s)
        record(rows, z, y, s, p)
    table = pd.DataFrame(rows)
    for col in (
        "n",
        "rounds",
        "demos",
        "series",
        "changed",
        "changed_rounds",
        "up",
        "demo_up",
        "hits",
        "misses",
        "timely",
        "outside_timely",
    ):
        table[col] = table[col].astype("Int64")
    table.to_csv(OUT / "nyssavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
