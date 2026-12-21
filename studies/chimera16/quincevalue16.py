"""Quince. Does counter-utility near the objective move T round odds?

Primary set before fitting: strict all-clock T-win Brier for Local vs
Sumac Average. Add the difference of two fitted logits, limited to +/-0.1,
and retain the upstream 15s probability bounds. No held prediction
enters training. Independent logistic ridge heads estimate round wins
and plant by 15s, using the same features and splits. Strict excludes
both teams, event and map. Intervals are fixed-prediction, resampling
whole series. These development clocks overlap prior selection.
No reserve, causal or player-perception interpretation.

Base uses Simple roster/economy, Meranti arrival and C4 timing, team
and local counts of utility and rifles, plus both sides' proximity
to the chosen site, CT kits, and recent fire-grenade throws and active
fires. The focus is the closest site by current C4 holder or, for a
loose bomb, the higher T concentration. For each side take the maximum
local readiness of a fire-grenade holder, sigmoid of (1000 minus filtered
site route)/250. Multiply this by one minus opposing local smoke
readiness. These are available item proxies. No inferred throw,
actual extinguishing or action intent. Scale by a C4 arrival gate at
1400 units and an urgency weight exp(-time remaining / 30).
Loose C4 uses last release origin plus approach. Unknown routes zero
the interaction. Include gated smoke and fire main effects in Base.

Local adds both sides' interaction terms jointly. Rotate cycles utility
among living teammates, Earlier uses the same survivors' inventory two
seconds earlier, Other uses the other site. Keep current local and team
controls common to all models. Logistic ridge penalty 100 on the
standardized context, 625 on the two extra variables. The transfer
changes odds even when a term is zero because both regressions refit
the same main effects. Also compare both standalone heads. Lower Brier
gives a positive gain. Review balances series then rounds and pauses.
First is the earliest pause in a round. Late is <=25s remaining.
Pressure requires gate >=.20 and Danger CT interaction >=.10.

After the primary null, diagnose Base's plant forecast (Context).
Spatial retains local proximity sums and timing gate without added
inventory or active-fire data. Team adds team counts, kits and burns.
Shuffled changes local inventory assignments, Stale substitutes the
previous inventory from two seconds earlier, keeping all team fields,
kit handling and current geometry. No_heat excludes recent throws and
burns. Transfer adds Context minus Meranti log odds to Nyssa without
refitting or calibration. The first .50 call in each round scores
success for plant by 15s, including shorter no-plant rounds as misses.
Timely requires five seconds of lead. Outside_timely excludes a positive
zone flag on the current C4 carrier. Lead is median among hits only.
Alert_delta compares total counts by round. Positive change means more
of the specified event, including false alarms for the misses row.
Ranges resample the same number of entire series with replacement.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from birchflow16 import load
from gapfresh16 import rotate
from history16 import OUT, development
from jarrahvalue16 import logistic, odds
from larchearly16 import LINK
from merantivalue16 import predictors, prepare
from order16 import weights
from scipy.special import expit
from sumacbuy16 import evaluate


def feature(z):
    r = z["r"]
    n = len(r)
    live = z["live"]
    hand = z["c"]
    (focus,) = load("oakgrid", r, "focus")
    route = z["path"][:, :, -1]
    near = route[np.arange(n), focus]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r]
    np.testing.assert_array_equal(inv[:, -1, :, 0], hand)
    assert not inv[:, -1][~live].any()
    kits = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1].astype(float)
    burning = np.load(OUT / "burnstate-local.npy", mmap_mode="r")[r]
    heat = (burning[:, :, 1:3] > 0).reshape(n, 2, 5, 2).sum(2).reshape(n, 4)

    def stock(k):
        a = inv[:, k].astype(float)
        return (
            np.stack([a[:, :, 1], a[:, :, 4:6].sum(2), a[:, :, 2], a[:, :, 3], a[:, :, 6:10].sum(2)], 2)
            * live[:, :, None]
        )

    a = stock(-1)
    assert (a[:, :, :2] <= 1).all()
    strength = expit((1000 - near) / 250) * live
    power = a * strength[:, :, None]
    distance = np.where(z["held"], (near * hand).sum(1), z["drop_dist"][np.arange(n), focus])
    gate = z["known"] * expit((1400 - distance) / 300) * np.exp(-z["left"].clip(min=0) / 30)

    def measures(items, cost):
        value = items[:, :, :2] * expit((1000 - cost[:, :, None]) / 250)
        smoke, fire = value.reshape(n, 2, 5, 2).max(2).transpose(2, 0, 1)
        return gate[:, None] * np.c_[smoke, fire], gate[:, None] * fire * (1.0 - smoke[:, ::-1])

    main, interaction = measures(a, near)
    peer = rotate(live)
    swap = a[np.arange(n)[:, None], peer] * live[:, :, None]
    np.testing.assert_array_equal(swap.reshape(n, 2, 5, 5).sum(2), a.reshape(n, 2, 5, 5).sum(2))
    terms = dict(
        local=interaction,
        rotate=measures(swap, near)[1],
        earlier=measures(stock(-5), near)[1],
        other=measures(a, route[np.arange(n), 1 - focus])[1],
    )

    def pair(x):
        return x.reshape(n, 2, 5, -1).sum(2).reshape(n, -1)

    x = np.c_[
        z["simple"],
        predictors(z)["race"],
        pair(a),
        pair(power),
        pair(strength),
        kits.sum(1),
        (kits * strength).sum(1),
        heat,
        gate,
        main,
    ]
    assert np.isfinite(x).all()
    z["context"] = x
    z["terms"] = terms
    z["ready"] = a
    z["near"] = near
    z["gate"] = gate
    z["main"] = main
    spatial = np.c_[z["simple"], predictors(z)["race"], pair(strength), gate]
    team = np.c_[spatial, pair(a), kits.sum(1), heat]

    def local(items):
        return np.c_[team, pair(items * strength[:, :, None]), (kits * strength).sum(1), measures(items, near)[0]]

    z["diagnostic"] = dict(
        spatial=spatial,
        team=team,
        shuffled=local(swap),
        stale=local(stock(-5)),
        no_heat=np.c_[spatial, pair(a), kits.sum(1), pair(power), (kits * strength).sum(1), main],
    )


def fit(d, z):
    r = z["r"]
    y = z["targets"]
    out = {task: {k: np.full(len(r), np.nan) for k in ("base", *z["terms"])} for task in y}
    z["split"] = folds(d, r, "strict")
    for tr, te in zip(*z["split"], strict=True):
        base = design(z["context"], tr)
        for k in out["win"]:
            x = base if k == "base" else np.c_[base, 0.4 * design(z["terms"][k] * 10, tr)]
            a = x[tr]
            b = x[te]
            for task, goal in y.items():
                coefs = logistic(a, a[:, :0], goal[tr])
                out[task][k][te] = coefs[0] + b @ coefs[1:]
    assert all(all(np.isfinite(v).all() for v in bank.values()) for bank in out.values())
    return out


def diagnostic(d, z, p, rows):
    """Compare local with team utility on the 15s target alone."""
    r = z["r"]
    y = z["targets"]["plant15"]
    meranti, delay, zone = load("merantivalue-strict", r, "plant15", "delay", "zone")
    (nyssa,) = load("nyssavalue-strict", r, "plant15")
    q = dict(meranti=meranti, nyssa=nyssa, context=expit(p["plant15"]["base"]))
    for name, x in z["diagnostic"].items():
        pred = np.full(len(r), np.nan)
        for tr, te in zip(*z["split"], strict=True):
            u = design(x, tr)
            a = u[tr]
            b = logistic(a, a[:, :0], y[tr])
            pred[te] = expit(b[0] + u[te] @ b[1:])
        assert np.isfinite(pred).all()
        q[name] = pred
    q["transfer"] = expit(odds(nyssa) + odds(q["context"]) - odds(meranti))
    tests = [(k, "context") for k in q if k not in ("context", "transfer")] + [
        ("nyssa", "transfer"),
        ("context", "transfer"),
        ("spatial", "team"),
    ]
    f = z["frame"]
    evaluate(rows, "strict", "clock", "all", f, y, q, tests, np.ones(len(r)), task="plant_context")
    for rec in rows[-len(tests) :]:
        print(
            rec["ref"], rec["model"], *[round(rec[k], 7) for k in ("base", "score", "gain", "low", "high")], flush=True
        )
    group = z["g"]["group"]
    a = pd.factorize(f.series)[0]
    m = a.max() + 1
    reps = np.random.default_rng(1609).multinomial(m, np.ones(m) / m, size=5000)
    masks = {}
    for name, v in q.items():
        hit = np.flatnonzero(v >= 0.50)
        hit = hit[np.unique(group[hit], return_index=True)[1]]
        success = delay[hit] <= 15
        timely = success & (delay[hit] >= 5)
        mass = reps @ np.bincount(a[hit], minlength=m)
        total = reps @ np.bincount(a[hit], weights=success, minlength=m)
        prec = total[mass > 0] / mass[mass > 0]
        rows.append(
            dict(
                split="strict",
                policy="first50",
                scope="all",
                task="plant_alert",
                model=name,
                n=len(hit),
                series=len(np.unique(a[hit])),
                rounds=len(z["g"]["first"]),
                hits=success.sum(),
                misses=(~success).sum(),
                timely=timely.sum(),
                outside_timely=(timely & ~zone[hit]).sum(),
                mean=v[hit].mean(),
                obs=success.mean(),
                lead=np.median(delay[hit][success]),
                precision_low=np.quantile(prec, 0.025),
                precision_high=np.quantile(prec, 0.975),
            )
        )
        masks[name] = np.isin(np.arange(len(r)), hit)
        print(name, len(hit), success.sum(), timely.sum(), flush=True)
    first = z["g"]["first"]

    def endpoint(name):
        ix = np.flatnonzero(masks[name])
        good = delay[ix] <= 15
        early = good & (delay[ix] >= 5)
        outcome = np.zeros((len(first), 4))
        outcome[group[ix]] = np.c_[good, early, early & ~zone[ix], ~good]
        return outcome

    dif = endpoint("transfer") - endpoint("nyssa")
    for label, v in zip(("hits", "timely", "outside_timely", "misses"), dif.T, strict=True):
        net = reps @ np.bincount(a[first], v, minlength=m)
        rows.append(
            dict(
                split="strict",
                policy="first50",
                scope=label,
                task="alert_delta",
                ref="nyssa",
                model="transfer",
                n=len(v),
                series=m,
                added=(v > 0).sum(),
                removed=(v < 0).sum(),
                net=v.sum(),
                low=np.quantile(net, 0.025),
                high=np.quantile(net, 0.975),
            )
        )
    np.savez(
        OUT / "quincevalue-strict-local.npz",
        r=r,
        plant15=q["context"],
        call=masks["context"],
        transfer=q["transfer"],
        transfer_call=masks["transfer"],
        meranti=meranti,
        nyssa=nyssa,
        zone=zone,
        delay=delay,
        team=q["team"],
        spatial=q["spatial"],
    )


def score(rows, z, p):
    r = z["r"]
    ix = np.arange(len(r))
    pressure = z["gate"] >= 0.20
    scopes = dict(
        all=ix,
        first=z["g"]["first"],
        pressure=ix[pressure],
        late=ix[z["left"] <= 25],
        danger=ix[(z["terms"]["local"][:, 1] >= 0.1)],
    )
    for policy in ("clock", "review"):
        anchor = load(f"sumacblend-strict-{policy}", r, "average")[0]
        flow = load(f"yarnflow-strict-{policy}", r, "relay_none")[0] @ LINK
        bank = {"base": anchor}
        for name, v in p["win"].items():
            shift = (v - p["win"]["base"]).clip(-0.1, 0.1)
            if name != "base":
                bank[name] = expit(odds(anchor) + shift).clip(flow[:, 3], 1 - flow[:, 2])
        direct = {k: expit(v) for k, v in p["win"].items()}
        plant = {k: expit(v) for k, v in p["plant15"].items()}
        for task, probs in [("win", bank), ("standalone", direct), ("plant15", plant)]:
            y = z["targets"]["plant15" if task == "plant15" else "win"]
            tests = [(name, "local") for name in probs if name != "local"]
            for scope, index in scopes.items():
                if policy == "review" and scope != "all":
                    continue
                f = z["frame"].iloc[index].reset_index(drop=True)
                w = weights(f) if policy == "review" else np.ones(len(index))
                evaluate(
                    rows, "strict", policy, scope, f, y[index], {k: v[index] for k, v in probs.items()}, tests, w, task
                )
                for rec in rows[-len(tests) :]:
                    move = probs["local"][index] - probs[rec["ref"]][index]
                    rec["rms"] = np.sqrt(np.average(move**2, weights=w))
                    if policy == "clock" and (scope == "all" or rec["ref"] == "base"):
                        print(
                            task,
                            scope,
                            rec["ref"],
                            len(index),
                            *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high", "rms")),
                            flush=True,
                        )


def main():
    d = development()[0]
    z = prepare(d)
    feature(z)
    p = fit(d, z)
    rows = []
    score(rows, z, p)
    diagnostic(d, z, p, rows)
    table = pd.DataFrame(rows)
    for col in (
        "n",
        "rounds",
        "up",
        "series",
        "changed",
        "changed_rounds",
        "demos",
        "demo_up",
        "hits",
        "misses",
        "timely",
        "outside_timely",
        "added",
        "removed",
        "net",
    ):
        table[col] = table[col].astype("Int64")
    table.to_csv(OUT / "quincevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
