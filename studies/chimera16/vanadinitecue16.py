"""Vanadinite. Can a price learned at many misses value a specific loss?

Exploratory development spectator analysis. Use Pyromorphite's strict
1,584 post-kill misses for every comparison. The shooter has a living
teammate and a projected open line from a priority rival. Predict the
shooter side winning the round. Mimetite Light forecasts four outcomes
through 64 ticks or round end, neither dies, shooter only, rival only or
both. Any cause counts. No future outcomes at inference, except the
explicit hindsight diagnostic.

Transfer fits a direct round logit on 6,936 Petedunnite misses before
fold exclusions, including less exposed players. Inputs are current
Pyromorphite Cover values for relative counts, health, equipment, clock
and map routes from living players to two approximate site footprints.
For each possible death pattern, remove those players, recalculate
inputs, keep everyone else and time frozen, apply that same logit and
average by forecast probability. This is a predictive approximation,
potentially counting danger twice. Neither hypothetical post-loss
positions nor the difference between branches identify a causal effect.
For example, zero live enemies can still leave a bomb to defuse.

Cover is Pyromorphite's local round logit with two realized death flags
in training and predicted probabilities at test. Full and Full_relay
also include the Light combat context, directly and with death flags.
Pooled is Transfer without deletions. Local uses Transfer's procedure
on the smaller sample. Outside excludes that sample from price fitting.
First_train uses only the first broad miss per round for pricing.
Clock, Attack, Air and Old refit with no site inputs, only attacker
proximity, straight distances and previous pose access respectively.
All retain the same survival forecast.

Swap interchanges the death probabilities. Prior uses training
frequencies. Chain models survival directly from Light context without
first-exchange branches. Base omits the added context from survival
prices. Delayed, Other and Cycle refit the Light survival prices with
Mimetite's older activity, other rival and rotated member readings
respectively. These leave first-exchange probabilities fixed. Oracle
substitutes actual deaths, diagnostic only.

Uniform averages all legal identities for each loss on the same side.
Alternative averages over all other living members. Wrong uses the
preceding living slot on each side. Wrong_actor and Wrong_rival cycle
one side. Match substitutes the closest other player in HP/100 and
gear/4500 by L1 distance, Near the closest other by 3D position.
Without a second rival, use that rival. Wrong_route substitutes only
the deleted players' effect on the site features. Wrong_kit substitutes
only their health and equipment. Resource keeps current site access
while updating all other features. Access keeps current resources and
updates only sites. Constant_count keeps team counts fixed but removes
the selected HP and gear amounts, holding site access fixed. Count_only
updates counts but retains current overall HP and gear.

Strict excludes both teams, tournament and map. Teams allows same map.
Maps excludes only map. First uses the earliest eligible forecast per
round. Peer requires an alternative rival, with the same filter applied
after first selection in First_peer. Positive Brier differences favor
the second model. Intervals resample whole series 10,000 times at fixed
forecasts, unadjusted. Pilot development scores informed model choice.
Calibration and alerts report forecast and observed rates. Alerts use
first crossing per round then highest probability. Examples chosen after
scoring. No inference about what any player actually saw or heard.
"""

import numpy as np
import pandas as pd
import pyromorphitecue16 as py
from pyromorphitecue16 import ad, development, e, g, m, mi, p


def remove(sub, a, v, variant="route"):
    """Rows of a or v may use -1 for no loss on that side."""
    mask = sub["active"].copy()
    for slot in (a, v):
        idx = np.flatnonzero(slot >= 0)
        assert mask[idx, slot[idx]].all()
        mask[idx, slot[idx]] = False
    return py.features(sub, mask, variant)


def branches(sub, a, v, variant="route", name="cover"):
    none = np.full_like(a, -1)
    return np.stack([remove(sub, i, j, variant)[name] for i, j in ((none, none), (a, none), (none, v), (a, v))], 1)


def alternatives(sub, b):
    n = len(b["r"])
    ids = np.arange(n)
    active = sub["active"]
    own = b["valid"]
    enemy = active & ~own
    a = b["actor"]
    v = b["priority"]
    who = np.arange(10)[None, :]
    assert own[ids, a].all() and enemy[ids, v].all()
    assert (own.sum(1) >= 2).all()
    np.testing.assert_array_equal(enemy.sum(1) > 1, b["other_available"])

    def other(mask, player):
        available = mask & (who != player[:, None])
        choice = np.where(available.any(1)[:, None], available, mask)
        x = sub["x"]
        kit = np.stack([x[:, :, 5] / 100, x[:, :, 7] / 4500], 2)
        diff = np.abs(kit - kit[ids, player][:, None, :]).sum(2)
        gap = np.linalg.norm(x[:, :, :3] - x[ids, player, None, :3], axis=2)
        return dict(
            wrong=mi.l.rotate(mask)[ids, player],
            match=np.where(choice, diff, np.inf).argmin(1),
            near=np.where(choice, gap, np.inf).argmin(1),
        )

    oa = other(own, a)
    ov = other(enemy, v)
    for key in oa:
        assert np.all(oa[key] != a)
        np.testing.assert_array_equal(ov[key] != v, b["other_available"])
    return {**{k: (oa[k], ov[k]) for k in oa}, "wrong_actor": (oa["wrong"], v), "wrong_rival": (a, ov["wrong"])}


def average_inputs(sub, b):
    # Index 0 is no removal. 1..5 range over the living side, with
    # repeated indices for unused slots and zero weight on those slots.
    n = len(b["r"])
    a = b["actor"]
    v = b["priority"]

    def order(mask, actor):
        ids = np.arange(len(actor))
        slots = np.argsort(~mask, axis=1, kind="stable")[:, :5]
        valid = mask[ids[:, None], slots]
        slots = np.where(valid, slots, actor[:, None])
        other = valid & (slots != actor[:, None])
        assert (valid.sum(1) == mask.sum(1)).all()
        other = np.where(other.any(1)[:, None], other, valid)
        return np.c_[np.full(n, -1), slots], valid / valid.sum(1)[:, None], other / other.sum(1)[:, None]

    aa, au, ax = order(b["valid"], a)
    vv, vu, vx = order(sub["active"] & ~b["valid"], v)
    allpairs = np.stack([remove(sub, i, j)["cover"] for i in aa.T for j in vv.T], 1)
    return allpairs.reshape(n, 6, 6, -1), dict(uniform=(au, vu), alternative=(ax, vx))


def designs(base, b):
    models, sub, roll = py.designs(base, b)
    a = b["actor"]
    v = b["priority"]
    alts = alternatives(sub, b)
    banks = {label: branches(sub, u, w) for label, (u, w) in alts.items()}
    np.testing.assert_array_equal(banks["wrong"][:, :, [1, 5, 7]], roll[:, :, [1, 5, 7]])
    banks["transfer"] = roll
    for name in ("air", "old", "clock", "attack"):
        variant = name if name in ("air", "old") else "route"
        z = name if variant == "route" else "cover"
        banks[name] = branches(sub, a, v, variant, z)
        np.testing.assert_allclose(banks[name][:, 0], models[name][b["ix"]])
    current = np.broadcast_to(roll[:, :1], roll.shape)

    def mixed(front, back):
        return np.concatenate([front[:, :, :9], back[:, :, 9:]], 2)

    banks.update(
        resource=mixed(roll, current),
        access=mixed(current, roll),
        wrong_route=mixed(roll, banks["wrong"]),
        wrong_kit=mixed(banks["wrong"], roll),
    )
    counts = (sub["active"].sum(1)[:, None] - py.FLAGS.sum(1) / 4).clip(1)
    unchanged = current.copy()
    updated = banks["resource"].copy()
    for key in (2, 3):
        unchanged[:, :, key] = roll[:, :, key]
        updated[:, :, key] = current[:, :, key]
    unchanged[:, :, 6] = unchanged[:, :, 2] / counts[:, :1]
    updated[:, :, 6] = updated[:, :, 2] / counts
    banks.update(constant_count=unchanged, count_only=updated)
    for name, val in banks.items():
        assert np.isfinite(val).all()
        if name not in ("air", "old", "clock", "attack"):
            np.testing.assert_allclose(val[:, 0], roll[:, 0])
    return models, sub, banks, average_inputs(sub, b)


def price(raw, train, target):
    x, st = m.transform(raw, train)
    beta = m.logistic(x, target[train], penalty=80)

    def held(profiles):
        w = profiles.reshape(-1, profiles.shape[-1])
        return m.expit(st(w) @ beta).reshape(profiles.shape[:-1])

    return held


def expected(pairs, a, v):
    return np.c_[
        pairs[:, 0, 0],
        (pairs[:, 1:, 0] * a).sum(1),
        (pairs[:, 0, 1:] * v).sum(1),
        (pairs[:, 1:, 1:] * a[:, :, None] * v[:, None, :]).sum((1, 2)),
    ]


def survival_control(b, extra, terms, tr, te, probs, observed):
    """Refit only survival prices under the substituted readings."""
    y = b["outcome"][tr]
    core, st = m.transform(b["core"], tr)
    hold = st(b["core"][te])
    raw, st = m.transform(extra, tr)
    x = np.c_[core, 0.35 * raw[:, 1:], observed]
    u = np.c_[hold, 0.35 * st(extra[te])[:, 1:]]
    shoot = m.logistic(x, y[:, 0], penalty=80)
    rival = m.logistic(np.c_[x, 4 * y[:, 0]], y[:, 1], penalty=80)
    beta = np.c_[shoot, rival[:-1]]
    zero = u @ beta[: u.shape[1]]
    hits = zero[:, None, :] + terms[te] @ beta[u.shape[1] :]
    s, v = np.moveaxis(np.concatenate([hits, zero[:, None, :]], 1), 2, 0)
    return (probs[:, :, None] * mi.survival(m.expit(s), m.expit(v), m.expit(v + 4 * rival[-1]))).sum(1)


def fit(base, b, arms, w, extra, terms, models, banks, pairdata, cv, wide):
    i = b["ix"]
    y = b["outcome"]
    win = y[:, 2]
    truth = (y[:, 0] + 2 * y[:, 1]).astype(int)
    all_y = base["y"][:, 4]
    np.testing.assert_array_equal(all_y[i], win)
    broad = models["cover"]
    sample = np.zeros(len(broad), bool)
    sample[i] = True
    first = np.zeros_like(sample)
    first[e.first(base, np.arange(len(sample)))] = True
    scores = {}
    forecasts = np.full((len(y), 4), np.nan)
    branches = np.full_like(forecasts, np.nan)
    pairs, weights = pairdata
    for train, test in zip(*cv, strict=True):
        tr = train[i]
        te = test[i]
        if not te.any():
            continue
        assert not (train & test).any() and not np.isin(base["r"][train], b["r"][te]).any()
        law, light, raw, check, observed, prob = py.forecast(b, w, arms, extra["light"], terms, tr, te)
        states = law["light"]
        forecasts[te] = states

        def store(name, val, te=te):
            scores.setdefault(name, np.full(len(y), np.nan))[te] = val

        def relay(name, pr, dist=states, store=store):
            store(name, (pr * dist).sum(1))

        store("light", light)
        x, st = m.transform(broad[i], tr)
        u = st(broad[i[te]])
        relay("cover", py.prices(x, u, truth[tr], win[tr]))
        xx = np.c_[x, raw[:, 1:]]
        uu = np.c_[u, check[:, 1:]]
        store("full", m.expit(uu @ m.logistic(xx, win[tr], penalty=80)))
        relay("full_relay", py.prices(xx, uu, truth[tr], win[tr]))
        hold = price(broad, train, all_y)
        for label, profiles in banks.items():
            estimator = price(models[label], train, all_y) if label in ("clock", "attack", "old", "air") else hold
            relay(label, estimator(profiles[te]))
        val = hold(banks["transfer"][te])
        branches[te] = val
        store("pooled", val[:, 0])
        for key, mask in (("outside", ~sample), ("local", sample), ("first_train", first)):
            estimator = price(broad, train & mask, all_y)
            local = estimator(banks["transfer"][te])
            relay(key, local)
            store(key + "_direct", local[:, 0])
        sp = hold(pairs[te])
        for key, (a, v) in weights.items():
            relay(key, expected(sp, a[te], v[te]))
        relay("swap", val, states[:, [0, 2, 1, 3]])
        relay("prior", val, np.eye(4)[truth[tr]].mean(0))
        relay("oracle", val, np.eye(4)[truth[te]])
        for key in ("base", "chain"):
            relay(key, val, law[key])
        for key, design in (("delayed", "delayed"), ("other", "other"), ("cycle", "swap"), ("check", "light")):
            if key == "check" and not wide:
                continue
            z = survival_control(b, extra[design], terms, tr, te, prob, observed)
            if key == "check":
                np.testing.assert_allclose(z, states, atol=1e-8)
            else:
                relay(key, val, z)
    for v in [*scores.values(), forecasts, branches]:
        assert ((v >= 0) & (v <= 1)).all()
    np.testing.assert_allclose(forecasts.sum(1), 1)
    np.testing.assert_allclose(scores["transfer"], (forecasts * branches).sum(1))
    return scores, forecasts, branches


def replay(b, sub, pred, state, price, j, tag):
    row = b["frame"].iloc[j]
    actor = b["actor"][j]
    rival = b["priority"][j]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(sub["elapsed"][j], 3),
        "shooter",
        g.slot(actor),
        "rival",
        g.slot(rival),
        "HP",
        sub["x"][j, [actor, rival], 5],
        "routes",
        np.rint(sub["route"][j, [actor, rival]]),
        "alive",
        sub["active"][j].reshape(2, 5).sum(1),
        "outcome",
        b["outcome"][j],
        "deaths",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "cover pooled full uniform transfer",
        np.round([pred[k][j] for k in ("cover", "pooled", "full", "uniform", "transfer")], 4),
        flush=True,
    )


def report(rows, b, split, sub, pred, state, price):
    y = b["outcome"][:, 2]
    loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(y))
    first = e.first(b, ids)
    peer = b["other_available"]
    scopes = dict(all=ids, first=first, peer=ids[peer], first_peer=first[peer[first]])
    if split == "strict":
        assert abs(loss["cover"].mean() - 0.155935) < 1.0e-6
        assert abs(loss["transfer"].mean() - 0.152706) < 1.0e-6
        assert abs(loss["full"].mean() - 0.156177) < 1.0e-6
        scopes.update(
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            multi=ids[sub["active"].sum(1) >= 7],
            few=ids[sub["active"].sum(1) < 7],
        )
    for scope, idx in scopes.items():
        controls = (
            "cover",
            "full",
            "full_relay",
            "pooled",
            "clock",
            "uniform",
            "alternative",
            "wrong",
            "wrong_rival",
            "wrong_actor",
            "match",
            "wrong_route",
        )
        if scope in ("all", "first"):
            controls = [k for k in pred if k != "transfer"]
        pairs = [(k, "transfer") for k in controls]
        if scope in ("all", "first"):
            pairs += [(k + "_direct", k) for k in ("outside", "local", "first_train")]
            pairs += [("pooled", "uniform"), ("uniform", "wrong"), ("clock", "resource"), ("cover", "local")]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
    print(split, {k: round(float(q.mean()), 6) for k, q in loss.items()}, flush=True)
    if split != "strict":
        return
    for key in ("cover", "pooled", "uniform", "transfer", "full_relay"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], y[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        n=mask.sum(),
                        threshold=lo,
                        one=v[mask].mean(),
                        two=y[mask].mean(),
                    )
                )
        for label, val, target in (("win", v, y), ("loss", 1 - v, 1 - y)):
            idx = e.first_crossing(b, val, 0.8)
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=label,
                    threshold=0.8,
                    n=len(idx),
                    count=target[idx].sum(),
                    rounds=len(first),
                    one=val[idx].mean(),
                    two=target[idx].mean(),
                )
            )
            if key == "transfer":
                for label2, mask in (("hit", target[idx] > 0), ("false", target[idx] == 0)):
                    q = idx[mask]
                    if len(q):
                        delta = v - pred["pooled"]
                        j = q[np.argmax(delta[q] if label == "win" else -delta[q])]
                        replay(b, sub, pred, state, price, j, label + " " + label2)
    observed = (b["outcome"][:, 0] + 2 * b["outcome"][:, 1]).astype(int)
    for j, tag in enumerate(("neither", "shooter", "rival", "both")):
        actual = observed == j
        rows.append(
            dict(
                panel="branch",
                split=split,
                scope="observed",
                endpoint=tag,
                design="transfer",
                n=actual.sum(),
                one=price[actual, j].mean(),
                two=y[actual].mean(),
                mass=state[:, j].mean(),
            )
        )
    for key in ("pooled", "uniform", "cover", "wrong", "wrong_route", "full"):
        delta = pred["transfer"] - pred[key]
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                endpoint="win",
                design=key,
                n=len(y),
                one=np.abs(delta).mean(),
                two=np.abs(delta).max(),
                count=(np.abs(delta) >= 0.05).sum(),
            )
        )
    for tag, sign in (("up", 1), ("down", -1)):
        delta = (pred["transfer"] - pred["uniform"]) * sign
        replay(b, sub, pred, state, price, np.argmax(delta), "identity " + tag)


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, sub, banks, pairdata = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, pairdata, cv, split == "strict")
        report(rows, b, split, sub, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "vanadinitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
