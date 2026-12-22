"""Yarrow. At a quarter second after a gun kill, which ally steps in?

Primary fixed before scoring: strict held development Brier on a teammate
damaging the previously chosen rival first, Turn versus Hold. Retain the
Wavellite top threat at the original kill. At +16 require the round still
running, same current surviving roster, and no new opposing gun HP in
either direction involving that rival yet. Forecast from +16 to the
original +128. Ties across edges, other first contacts involving the rival
and no contact are misses. Do not require future play or future survival.

Forecast unique contact, damage direction, then whether an ally or the
original killer scores. Turn adds actual teammate orientation to current
geometry. Hold keeps allies' orientation at the kill, with the same new
positions, smoke, flash, crouch and scope as Turn. Both use the actual new
rival and killer orientation and recent gun, step and damage evidence.
Swap substitutes another available ally's change of angles. Lag repeats
the ally's preceding change over ticks -16..0. No simulation of actual
vision, hearing, control, deliberate intervention or causal effects.

Explore clean interventions where the rival dies and the ally and killer
both live through the deadline or round end. Any cause, no requirement
that the ally gets the kill. Trade requires the rival to kill the original
killer by gun during the horizon. For supporter assignment, train a
softmax over living nonkiller teammates on training responses only.
Integrate with occurrence, scoring summed Brier over all possible helper
names plus null. Given is a diagnostic restricted to actual responses
with multiple candidate allies. Calls take one earliest threshold
crossing per round, ties to higher name probability. Lead in ticks starts
at the +16 update. Series intervals use fixed predictions. Panels overlap.

Other analyses exploratory. Strike is the rival hitting the killer
first. Safe is an intervention with the killer still alive, Late
additionally requires at least 32 ticks of lead relative to the update
for an intervention but does not require survival. Use terminal live
status when the round ends. Context adds angular change at fixed
positions and approach weighted by distance. Signal additionally
interacts those terms with gunfire and step messages of the rival in
the 32 ticks through the kill. Substitute uses another rival's messages
where possible. Messages are emissions, not receipts. Multi and Pick
require two or more available allies. Signaled restricts Pick to rivals
with either kind of message. Threshold and High select named calls
at 20 and 40 percent. Rise also requires at least 15 points above
the Hold chance for that player at 20 percent. This is a contrast of
models on current evidence, not a measured change from an earlier time.

Direct T-win predictions use Access at the original kill plus the new
state and the same Hold versus Turn ablation. Price adds half the
expected logit difference in intervention, clean intervention, killer
loss, trade and strike between these two event models to Hold. Both
adds it to Turn. This linear approximation uses associations conditional
on Turn fit to training outcomes only. No held forecasts are used in
fitting. Events overlap and their marginal forecasts are not a joint
distribution. First uses the earliest eligible update in each round.
"""

import numpy as np
import pandas as pd
from astercue16 import AGES
from competition16 import degrees
from dahliagrid16 import OFF, grid
from perception16 import frame
from scipy.special import expit
from wavellitevalue16 import (
    OUT,
    assignment_inputs,
    choose,
    design,
    evaluate,
    first,
    fit,
    intercept,
    intervals,
    predictors,
    prepare,
    read,
    rotate,
)


def prepare_update(z, d):
    row = np.arange(len(z["r"]))
    at = z["i"]
    target = d["b"]
    ally = d["mates"]
    before = z["x"][:, 1]
    x = grid(z)[:, np.searchsorted(OFF, 16)]
    with np.load(OUT / "dahliaframe-local.npz") as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        g = f["h"][:, 0]
    fresh = x[:, :, 5] > 0
    available = d["eligible"] & (d["lead"] > 16) & (z["remaining"] > 16)
    eligible = available & ((before[:, :, 5] > 0) == fresh).all(1)
    print("opportunities", d["eligible"].sum(), available.sum(), eligible.sum(), flush=True)
    pulse = z["pulse"][:, AGES.index(16)]
    now = row, target
    gun = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    reverse = g[now]
    dist = g[row, :, target, 0]
    toward = g[row, :, target, 1] * (1 - g[row, :, target, 2])

    def peak(a):
        return np.where(ally, a, 0).max(1)

    def total(a):
        return (a * ally).sum(1)

    delta = x[:, :, :3] - before[:, :, :3]
    old = before[row, target, None, :3] - before[:, :, :3]
    move = (old * delta).sum(2) / np.linalg.norm(old, axis=2).clip(1)
    move = (move / 64).clip(-1, 1)
    distance = g[row, :, at, 0]
    approach = dist * move
    hp = x[:, :, 5] / 100
    time = np.c_[
        x[:, :, 13].max(1),
        total(hp),
        hp[row, at],
        peak(distance),
        peak(dist),
        peak(dist * toward),
        peak(approach),
        peak(-approach),
    ]
    direct = np.c_[
        g[row, target, at],
        g[row, at, target],
        pulse[now][:, [1, 4]],
        pulse[row, at][:, [1, 4, 5, 6]],
        gun[row, at],
        gun[now],
        peak(reverse[:, :, 6]),
        peak(reverse[:, :, 3]),
    ]
    actions = np.c_[
        peak(pulse[:, :, 1] * dist),
        peak(pulse[:, :, 4] * dist),
        total(pulse[:, :, 1]),
        total(pulse[:, :, 4]),
        peak(gun * dist),
        peak(pulse[:, :, 6] * dist),
        peak(pulse[:, :, 5] * dist),
    ]
    raw = np.c_[d["designs"]["cover"], time, direct, actions]
    oldrole = assignment_inputs(z, d)["role"]
    person = np.concatenate(
        [
            oldrole,
            np.stack(
                [
                    dist,
                    distance,
                    approach,
                    gun,
                    hp,
                    reverse[:, :, 3],
                    reverse[:, :, 6],
                    pulse[:, :, 1],
                    pulse[:, :, 4],
                    pulse[:, :, 5],
                    pulse[:, :, 6],
                    toward,
                ],
                axis=2,
            ),
        ],
        axis=2,
    )
    angle = x[:, :, 3:5] - before[:, :, 3:5]
    prior = before[:, :, 3:5] - z["x"][:, 0, :, 3:5]
    wrong = angle[row[:, None], rotate(ally)]

    def update(angle):
        current = x.copy()
        current[:, :, 3:5] = before[:, :, 3:5] + angle
        aim = degrees(current)[row, :, target]
        sight = frame(current, current[:, :, 10] > 0)[1][row, :, target] * toward * (current[:, :, 14] <= 0)
        align = np.exp(-aim / 15)
        precise = np.exp(-aim / 4)
        fire = sight * align
        fields = np.stack(
            [
                align,
                precise,
                sight,
                fire,
                fire * gun,
                align * dist,
                fire * (1 - reverse[:, :, 6]),
                align * pulse[:, :, 1],
                align * pulse[:, :, 4],
            ],
            2,
        )
        features = np.c_[
            peak(align),
            peak(precise),
            peak(sight),
            peak(fire),
            peak(fire * gun),
            peak(align * dist),
            peak(fire * (1 - reverse[:, :, 6])),
            peak(align * pulse[:, :, 1]),
            peak(align * pulse[:, :, 4]),
            total(fire),
        ]
        return features, fields

    actors = {}
    models = {}
    for key, a in dict(hold=np.zeros_like(angle), turn=angle, swap=wrong, lag=prior).items():
        panel, people = update(a)
        actors[key] = np.concatenate([person, people], 2)
        models[key] = np.c_[raw, panel]
        if key == "turn":
            np.testing.assert_allclose(
                people[:, :, 3][ally & eligible[:, None]], g[row, :, target, 6][ally & eligible[:, None]], atol=0.001
            )
    recent = z["pulse"][:, 0]
    cue = recent[now][:, [0, 3]]
    sub = rotate(z["ok"])[now]
    other = recent[row, sub][:, [0, 3]]
    # Freeze both positions when measuring the new orientation.
    still = before.copy()
    still[:, :, 3:5] = x[:, :, 3:5]
    change = np.exp(-degrees(still)[row, :, target] / 15) - z["geom"][row, 1, :, target, 4]
    sight = z["geom"][row, 1, :, target, 3]
    near = z["geom"][row, 1, :, target, 0]
    response = np.stack([np.ones_like(change), change, (1 - sight) * change, move], 2)
    base = response[:, :, :, None] * np.stack([near, near >= np.exp(-1100 / 650)], 2)[:, :, None, :]
    for key, message in [("context", np.zeros_like(cue)), ("signal", cue), ("substitute", other)]:
        fields = np.concatenate([base, base * message[:, None, None, :]], 3).reshape(len(at), 10, -1)
        actors[key] = np.concatenate([actors["turn"], fields], 2)
        models[key] = np.c_[models["turn"], (fields * ally[:, :, None]).max(1), (fields * ally[:, :, None]).min(1)]
    d.update(keep=eligible, models=models, actors=actors, change=change, cue=cue)
    d["clean"] = d["y"] & d["alive"][row, at] & d["alive"][row, d["who"].clip(min=0)] & ~d["alive"][now]
    d["safe"] = d["y"] & d["alive"][row, at]
    d["late"] = d["y"] & (d["lead"] >= 48)
    d["multi"] = ally.sum(1) > 1
    d["killer_loss"] = ~d["alive"][row, at]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    trade = np.zeros(len(at), bool)
    for i in np.flatnonzero(eligible):
        _, tick, src, dst, gun, kind, _ = ev[lo[i] : hi[i]].T
        age = tick - z["tick"][i]
        trade[i] = ((age > 16) & (age <= 128) & (src == target[i]) & (dst == at[i]) & (gun == 1) & (kind == 1)).any()
    assert not (trade & ~d["killer_loss"]).any()
    d["trade"] = trade
    print(
        "states",
        np.bincount(d["state"][eligible]),
        "clean",
        d["clean"][eligible].sum(),
        "trade",
        trade.sum(),
        flush=True,
    )
    return d


def estimate(z, d, s):
    with np.load(OUT / "islegrid-local.npz") as f:
        tests = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    use = d["keep"]
    ix = np.flatnonzero(use & tests.any(0))
    state = d["state"]
    contact = state > 0
    hit = (state == 1) | (state == 2)
    y = d["y"]
    bank = {
        k: {}
        for k in ["intercept", "direct", "safe", "late", "trade", "clean", "killer_loss", "name", "pick", "strike"]
    }
    marked = np.zeros(len(ix))
    for train, test in zip(z["train"][s], tests, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        v = ix[keep]
        u = train & use
        assert not np.intersect1d(z["r"][u], z["r"][v]).size
        marked[keep] += 1
        for key, features in d["models"].items():
            a = intercept(design(features, u))

            def logistic(label, cond, a=a, u=u, v=v):
                w = cond & u
                return expit(a[v] @ fit(a[w], label[w].astype(float), 80))

            active = logistic(contact, u)
            direct = logistic(hit, contact)
            ally = logistic(y, hit)
            early = active * direct * ally
            strike = active * (1 - direct) * logistic(state == 3, contact & ~hit)
            outputs = dict(intercept=early, strike=strike)
            if key in ("turn", "hold"):
                outputs.update(
                    direct=logistic(y, u),
                    safe=early * logistic(d["safe"], y),
                    late=early * logistic(d["late"], y),
                    clean=early * logistic(d["clean"], y),
                    trade=logistic(d["trade"], u),
                    killer_loss=logistic(d["killer_loss"], u),
                )
            for label, val in outputs.items():
                if key not in bank[label]:
                    bank[label][key] = np.zeros(len(ix))
                bank[label][key][keep] = val
            names = choose(d["actors"][key], d["mates"], u & y, v, d["who"])
            for label, vals in [("name", early[:, None] * names), ("pick", names)]:
                if key not in bank[label]:
                    bank[label][key] = np.zeros((len(ix), 10))
                bank[label][key][keep] = vals
    np.testing.assert_array_equal(marked, 1)
    return ix, bank


def results(rows, z, d, s, ix, bank):
    f = z["frame"].iloc[ix].reset_index(drop=True)
    w = np.ones(len(ix))
    y = d["y"][ix]
    checks = [("hold", "turn"), ("swap", "turn"), ("lag", "turn"), ("context", "signal"), ("substitute", "signal")]
    direct = bank["intercept"]
    direct.update(plain=bank["direct"]["turn"])
    groups = dict(
        all=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix), multi=np.flatnonzero(d["multi"][ix])
    )
    for label in ["intercept", "strike", "clean", "trade", "killer_loss", "late", "safe"]:
        truth = {"intercept": d["y"], "strike": d["state"] == 3}.get(label, d.get(label))[ix]
        models = bank[label]
        tests = checks if label in ("intercept", "strike") else checks[:1]
        if label == "intercept":
            tests = checks + [("plain", "turn")]
        for scope, b in groups.items():
            if scope != "all" and label != "intercept":
                continue
            j = len(rows)
            evaluate(
                rows,
                s,
                "update",
                scope,
                f.iloc[b].reset_index(drop=True),
                truth[b].astype(float),
                {k: p[b] for k, p in models.items()},
                tests,
                w[b],
                task=label,
            )
            if scope == "all":
                print(
                    s,
                    label,
                    len(b),
                    *[round(rows[j][key], 8) for key in ["obs", "base", "score", "gain", "low", "high"]],
                    flush=True,
                )
    names = d["who"][ix]
    truth = (np.arange(10) == names[:, None]) & y[:, None]
    for label, valid in [
        ("name", w > 0),
        ("pick", y & d["multi"][ix]),
        ("signaled", y & d["multi"][ix] & d["cue"][ix].any(1)),
    ]:
        if label == "signaled" and s != "strict":
            continue
        vals = bank["name"] if label == "name" else bank["pick"]
        loss = {k: ((p[valid] - truth[valid]) ** 2).sum(1) + (p[valid].sum(1) - y[valid]) ** 2 for k, p in vals.items()}
        change = np.column_stack([loss[k] - loss[q] for k, q in checks])
        ci = intervals(f[valid], w[valid] / valid.sum(), change)
        for m, (base, model) in enumerate(checks):
            rec = dict(
                split=s,
                policy="role",
                task=label,
                scope="all",
                ref=base,
                model=model,
                n=valid.sum(),
                base=loss[base].mean(),
                score=loss[model].mean(),
                gain=change[:, m].mean(),
                low=ci["series_low"][m],
                high=ci["series_high"][m],
                cases=y[valid].sum(),
                hits=(y[valid] & (vals[model][valid].argmax(1) == names[valid])).sum(),
                base_hits=(y[valid] & (vals[base][valid].argmax(1) == names[valid])).sum(),
            )
            rows.append(rec)
            if m == 0 and s == "strict":
                print(rec, flush=True)


def value(rows, z, d, s, ix, bank, control):
    target = z["frame"].win.to_numpy(float)
    sign = z["sign"]
    y = np.where(sign > 0, target, 1 - target)
    with np.load(OUT / "islegrid-local.npz") as f:
        tests = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    out = {k: np.zeros(len(ix)) for k in ["hold", "turn", "price", "both"]}
    events = ["intercept", "clean", "killer_loss", "trade", "strike"]
    states = np.column_stack([d["y"], d["clean"], d["killer_loss"], d["trade"], d["state"] == 3]).astype(float)
    contrast = np.column_stack([bank[k]["turn"] - bank[k]["hold"] for k in events])
    for train, test in zip(z["train"][s], tests, strict=True):
        u = train & d["keep"]
        keep = test[ix]
        if not keep.any():
            continue
        v = ix[keep]
        for key in ["hold", "turn"]:
            a = intercept(design(np.c_[control, d["models"][key]], u))
            out[key][keep] = a[v] @ fit(a[u], y[u], 180)
        # Partial association conditional on direct Turn. No training
        # row receives forecasts and no test row receives outcomes.
        mu = states[u].mean(0)
        sd = states[u].std(0).clip(0.05)
        rate = fit(np.c_[a[u], (states[u] - mu) / sd], y[u], 180)[-len(events) :] / sd
        change = 0.5 * contrast[keep] @ rate
        out["price"][keep] = out["hold"][keep] + change
        out["both"][keep] = out["turn"][keep] + change
    out = {key: expit(sign[ix] * v) for key, v in out.items()}
    for label, sel in [("all", np.arange(len(ix))), ("first", first(z["r"][ix], z["tick"][ix], -ix))]:
        f = z["frame"].iloc[ix[sel]].reset_index(drop=True)
        evaluate(
            rows,
            s,
            "update",
            label,
            f,
            target[ix[sel]],
            {k: a[sel] for k, a in out.items()},
            [("hold", "turn"), ("hold", "price"), ("turn", "both")],
            np.ones(len(sel)),
            task="win",
        )
        if label == "all":
            for record in rows[-3:]:
                print(
                    s,
                    record["model"],
                    *[round(record[k], 8) for k in ["base", "score", "gain", "low", "high"]],
                    flush=True,
                )
    return out


def calls(rows, z, d, ix, bank, prices):
    chances = bank["name"]
    taken = chances["turn"].max(1)
    name = chances["turn"].argmax(1)
    seq = np.arange(len(ix))
    previous = chances["hold"][seq, name]
    for label, mask in [
        ("threshold", taken >= 0.2),
        ("rise", (taken >= 0.2) & (taken - previous >= 0.15)),
        ("high", taken >= 0.4),
    ]:
        subset = np.flatnonzero(mask)
        c = ix[subset]
        loc = subset[first(z["r"][c], z["tick"][c], taken[subset])]
        k = ix[loc]
        live = d["alive"][k, z["i"][k]]
        hit = d["y"][k] & (name[loc] == d["who"][k])
        lag = d["lead"][k] - 16
        won = np.where(z["sign"][k] > 0, z["frame"].win.to_numpy()[k], 1 - z["frame"].win.to_numpy()[k])
        rec = dict(
            split="strict",
            policy="alert",
            task="name",
            scope=label,
            n=len(k),
            hits=hit.sum(),
            mean=taken[loc].mean(),
            base_mean=previous[loc].mean(),
            obs=hit.mean(),
            clean=(hit & d["clean"][k]).sum(),
            cases=d["y"][k].sum(),
            survived=(live & hit).sum(),
            traded=d["trade"][k].sum(),
            won=(won * hit).sum(),
            lead=np.median(lag[hit]) if hit.any() else np.nan,
            half=(hit & (lag >= 32)).sum(),
            second=(hit & (lag >= 64)).sum(),
        )
        print(label, len(k), hit.sum(), rec["clean"], rec["lead"], rec["half"], rec["second"])
        rows.append(rec)
        if label == "rise":
            for good in [True, False]:
                use = np.flatnonzero((hit == good) & ((lag >= 32) if good else True))
                if not len(use):
                    continue
                a = use[taken[loc[use]].argmax()]
                j = k[a]
                slot = name[loc[a]]
                print(
                    "replay",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    d["b"][j],
                    slot,
                    d["who"][j],
                    d["state"][j],
                    d["cue"][j],
                    d["change"][j, slot],
                    previous[loc[a]],
                    taken[loc[a]],
                    lag[a],
                    d["clean"][j],
                    live[a],
                    won[a],
                    prices["turn"][loc[a]],
                    flush=True,
                )


def main():
    z = read()
    raw, x = predictors(z)
    d = prepare_update(z, prepare(z))
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank = estimate(z, d, s)
        results(rows, z, d, s, ix, bank)
        prices = value(rows, z, d, s, ix, bank, x)
        if s == "strict":
            calls(rows, z, d, ix, bank, prices)
    pd.DataFrame(rows).to_csv(OUT / "yarrowvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
