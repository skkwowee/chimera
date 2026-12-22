"""Willowfin. Which outside opponent will wound a possible trader?

Development only. At the end of each of 13,875 preplant Salal impacts,
pick the most likely participant in Viburnum's delayed trade or repeat,
from a softmax trained solely on qualifying training exchanges. Keep all
held clocks even if the original victim survives or the round ends.
The primary endpoint is first opposing firearm damage received by that
helper, +64..192 ticks from impact. Name its source only if it is unique
and different from the original shooter. Any earlier hit, hit from the
original shooter, unresolved tie or no hit is null. Compare strict
eleven-class summed Brier of Route vs Static. Positive gain lowers loss.

Both fit the early competing hit hazard (+1..63) then the delayed outside
probability conditional on no earlier gun injury. Fit all living helpers
in training, including those who never trade. A separate softmax assigns
the outsider among live opponents given a qualifying hit. Static includes
the original injury, speed, equipment, aim, current smoke-adjusted rays
and gun activity through impact. Route adds Ulmus reachable lines from
up to twelve local navigation centers within 400 units, holding the other
player still, and weights aligned with current movement. Forecast only
on the selected helper in the held fold. Geometry is a spectator proxy,
not an observation of attention or proof that a path can be walked.

Other endpoints and controls are exploratory. Early covers the same
attacker question at +1..63. Time changes only occurrence, Source only
assignment. Arrival reverses the hazard order, predicting any outside
first hit by three seconds, then whether that hit is early. This was
added after exploratory overconfidence in the largest late forecasts.
Full scores the sum of early and late predictions on any first outside
hit by +192 ticks. One_second counts correct alerts at least 64 ticks
ahead. For every ref, positive gain favors Route. Flip reverses the
motion terms in assignment. Away swaps
new geometry among other enemies. Counterfactual swaps keep event mass
unchanged. Alerts use the first threshold crossing per round, breaking
clock ties by confidence then slots. Equal-volume thresholds use held
round peaks retrospectively. Lead in seconds is measured on hits only.
After a correct call, preempt means the helper had already damaged this
outsider after the clock, respond means that helper damages this enemy
within the next 128 ticks, rescue means another teammate hits that enemy
within the same window. These overlap and do not establish causality.
Reply tests whether another live teammate (including the original victim)
damages the outsider within two seconds after it hits the helper. Fit
separately within each horizon on actual training outsiders. At impact,
score every eligible attacker. Joint_reply sums those conditional prices
weighted by Route probabilities. Conditional_reply is a diagnostic using
the actual outsider on realized cases. Local uses helper-outsider
information, Static includes other teammates' firing lines, Route adds
their reachable lines. Wrong cycles these among other possible outsiders.
Contact counts helper damage on that outsider at -32..0, returns counts
helper damage on the initial shooter within 128 ticks after outside hit.
Strict excludes teams, event and map. Other panels overlap. Intervals
resample series with forecasts fixed. All raw data stay local.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from quincecue16 import odds
from redbudcue16 import identity
from salalcue16 import OUT, read
from teakcue16 import stats
from ulmuscue16 import outcomes, probe
from viburnumcue16 import design, labels


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        t = f["events"]
    t = t[
        (t[:, 5] == 0)
        & (t[:, 4] == 1)
        & (t[:, 2] >= 0)
        & (t[:, 3] >= 0)
        & (t[:, 2] // 5 != t[:, 3] // 5)
        & (t[:, 6] > 0)
    ]
    n = len(z["r"])
    when = np.full((n, 10), 193)
    who = np.full((n, 10), -1)
    reply = np.zeros((n, 10, 5), bool)
    history = np.zeros((n, 10, 10), bool)
    for q, (r, tick) in enumerate(zip(z["r"], z["tick"], strict=True)):
        a, b = np.searchsorted(t[:, 0], [r, r + 1])
        _, at, i, j, *_ = t[a:b].T
        dt = at - tick
        old = (dt >= -32) & (dt <= 0)
        history[q, i[old], j[old]] = True
        candidate = (dt >= 1) & (dt <= 192) & z["ally"][q, j]
        for slot in np.unique(j[candidate]):
            valid = candidate & (j == slot)
            start = dt[valid].min()
            when[q, slot] = start
            ids = np.unique(i[valid & (dt == start)])
            if len(ids) != 1:
                continue
            enemy = ids.item()
            assert z["live"][q, enemy]
            who[q, slot] = enemy
            prior = (dt > 0) & (dt < start)
            later = (dt > start) & (dt <= start + 128)
            hit = j == enemy
            self_hit = i == slot
            reply[q, slot] = [
                (prior & hit & self_hit).any(),
                (later & hit & self_hit).any(),
                (later & hit & ~self_hit).any(),
                (old & hit & self_hit).any(),
                (later & (j == z["i"][q]) & self_hit).any(),
            ]
    return when, who, reply, history


def setup(z):
    when, who, reply, history = targets(z)
    u, w = np.where(z["ally"])
    shooter = z["i"][u]
    when = when[u, w]
    who = who[u, w]
    row = np.arange(len(u))
    other = z["live"][u] & (np.arange(10) // 5 == shooter[:, None] // 5) & (np.arange(10) != shooter[:, None])
    valid = (who >= 0) & (who != shooter)
    assert other[row[valid], who[valid]].all()
    g = z["geom"]
    x = z["x"][:, -1]
    b = x[u, w]
    a = x[u, shooter]
    launch = g[u, :, w]
    ret = g[u, w]
    prior = z["prior"]
    speed = np.linalg.norm(z["move"], axis=2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    close = np.exp(-np.linalg.norm(x[u, :, :3] - x[u, shooter, None, :3], axis=2) / 500)
    direct = history[u, :, w]
    answer = history[u, w]
    base = np.concatenate(
        [
            x[u][:, :, [5, 7, 8, 9, 14]],
            prior[u],
            launch[:, :, :4],
            ret[:, :, :3],
            np.stack([speed[u], ready[u], close, direct, answer], 2),
        ],
        2,
    )
    loc = np.c_[
        z["died"][u],
        z["dmg"][u],
        shooter < 5,
        z["frame"].seconds.to_numpy()[u],
        other.sum(1),
        z["ally"].sum(1)[u],
        z["close"][u, w],
        a[:, 5],
        b[:, [5, 7, 8, 9, 14]],
        speed[u, w],
        prior[u, w],
        launch[row, shooter, :4],
        ret[row, shooter, :3],
    ]

    def peak(v):
        return (v * other[:, :, None]).max(1)

    static = np.c_[
        loc,
        peak(
            np.concatenate(
                [
                    launch[:, :, :4],
                    ret[:, :, :3],
                    np.stack([direct, answer, launch[:, :, 2] * ready[u], launch[:, :, 2] * prior[u, :, 0]], 2),
                ],
                2,
            )
        ),
    ]

    def route(k):
        return np.concatenate([launch[:, :, [4, 5, 6, k]], ret[:, :, [4, 5, 6, k]]], 2)

    feat = route(7)
    full = np.c_[static, peak(feat), launch[row, shooter, 5], ret[row, shooter, 5]]
    peer = np.tile(np.arange(10), (len(u), 1))
    for m in range(2, 5):
        p, q = np.where(other & (other.sum(1)[:, None] == m))
        peer[p, q] = np.roll(q.reshape(-1, m), 1, axis=1).ravel()
    bank = {
        "static": base,
        "route": np.concatenate([base, feat], 2),
        "flip": np.concatenate([base, route(8)], 2),
        "away": np.concatenate([base, feat[row[:, None], peer]], 2),
    }
    for key in bank:
        bank[key] = bank[key].astype("f")
    print("helpers", len(u), "valid", valid.sum(), "late", (valid & (when >= 64)).sum(), flush=True)
    return dict(
        u=u,
        w=w,
        when=when,
        who=who,
        valid=valid,
        reply=reply[u, w],
        ok=other,
        signals=bank,
        clock={"static": static.astype(float), "route": full.astype(float)},
        clear=launch[:, :, 0] > 0,
    )


def fit(z, select, c, split):
    train, test = z["folds"][split]
    u, w = c["u"], c["w"]
    n = len(u)
    active = np.zeros(n, bool)
    early = c["when"] < 64
    labels = {"late": c["valid"] & ~early, "early": c["valid"] & early}
    mass = {h: {k: np.zeros(n) for k in c["clock"]} for h in labels}
    overall = np.zeros(n)
    prompt = np.zeros(n)
    actor = {h: {k: np.zeros((n, 10)) for k in c["signals"]} for h in labels}
    for a, b in zip(train, test, strict=True):
        if not b.any():
            continue
        chosen = np.full(len(b), -1)
        chosen[b] = identity(select, a, b, z).argmax(1)
        tr = a[u]
        held = chosen[u] == w
        assert held.sum() == b.sum()
        assert not (held & tr).any()
        active |= held
        possible = held & c["ok"].any(1)
        for key, x in c["clock"].items():
            chance = odds(x, tr, possible, early)
            mass["late"][key][possible] = (1 - chance) * odds(x, tr & ~early, possible, labels["late"])
            mass["early"][key][possible] = chance * odds(x, tr & early, possible, labels["early"])
        overall[possible] = odds(c["clock"]["route"], tr, possible, c["valid"])
        prompt[possible] = odds(c["clock"]["route"], tr & c["valid"], possible, early)
        for h, y in labels.items():
            options = dict(ok=c["ok"], outcome=c["who"], yes=y)
            for key, mat in c["signals"].items():
                if key in ("away", "flip") and (split != "strict" or h == "early"):
                    continue
                actor[h][key][possible] = identity(mat, tr, possible, options)
    idx = np.flatnonzero(active)
    assert len(idx) == test.any(0).sum()
    for h in labels:
        a, b = mass[h], actor[h]
        bank = {
            "static": a["static"][idx, None] * b["static"][idx],
            "route": a["route"][idx, None] * b["route"][idx],
            "time": a["route"][idx, None] * b["static"][idx],
            "source": a["static"][idx, None] * b["route"][idx],
        }
        order = prompt if h == "early" else 1 - prompt
        bank["arrival"] = (overall * order)[idx, None] * b["route"][idx]
        if split == "strict" and h == "late":
            bank.update({k: a["route"][idx, None] * b[k][idx] for k in ("away", "flip")})
        yield idx, h, labels[h][idx], bank


def resources(z, c):
    # For each possible helper-outsider pair, exclude that helper,
    # allowing the initially wounded person to return fire if still up.
    row, s = np.where(c["ok"])
    u, w = c["u"][row], c["w"][row]
    table = np.full(c["ok"].shape, -1)
    table[row, s] = np.arange(len(row))
    c["pair"] = table
    t = z["x"][u, -1]
    g = z["geom"]
    allies = (np.arange(10) // 5 == w[:, None] // 5) & (np.arange(10) != w[:, None]) & z["live"][u]
    local = np.c_[
        z["died"][u],
        z["dmg"][u],
        allies.sum(1),
        c["ok"].sum(1)[row],
        z["frame"].seconds.to_numpy()[u],
        c["signals"]["route"][row, s],
    ]
    ready = (t[:, :, 8] > 0) & (t[:, :, 9] == 0) & (t[:, :, 14] <= 0)

    def features(s):
        out = g[u, :, s]
        incoming = g[u, s]
        static = np.concatenate(
            [
                out[:, :, :4],
                incoming[:, :, :3],
                np.stack([out[:, :, 2] * ready, out[:, :, 2] * z["prior"][u, :, 0]], 2),
            ],
            2,
        )
        route = np.concatenate([out[:, :, 4:8], incoming[:, :, 4:8]], 2)
        return [(f * allies[:, :, None]).max(1) for f in (static, route)]

    pose, path = features(s)
    rival = np.arange(len(row))
    for count in range(2, 5):
        sel = c["ok"].sum(1)[row] == count
        rival[sel] = np.roll(rival[sel].reshape(-1, count), 1, axis=1).ravel()
    assert np.all(row == row[rival])
    c["answers"] = {
        "local": local,
        "static": np.c_[local, pose],
        "route": np.c_[local, pose, path],
        "wrong": np.c_[local, pose[rival], path[rival]],
    }


def rescue(z, c, idx, h, y, bank, split, rows):
    # Predict the continuation after each possible outside attacker,
    # then marginalize using only held attack forecasts at impact.
    u = c["u"]
    frame = z["frame"].iloc[u[idx]].reset_index(drop=True)
    actual = c["valid"] & ((c["when"] < 64) == (h == "early"))
    pairs = c["pair"]
    p = bank["route"]
    test, slot = np.where(c["ok"][idx])
    future = c["reply"][:, 2]
    target = y & future[idx]
    answers = {k: np.zeros_like(p) for k in c["answers"] if k != "wrong" or split == "strict"}
    for train, held in zip(*z["folds"][split], strict=True):
        fit = np.flatnonzero(train[u] & actual)
        a = pairs[fit, c["who"][fit]]
        obs = held[u[idx[test]]]
        if not obs.any():
            continue
        b = pairs[idx[test[obs]], slot[obs]]
        assert (a >= 0).all() and (b >= 0).all()
        keep = np.arange(len(a) + len(b)) < len(a)
        label = np.r_[future[fit], np.zeros(len(b), bool)]
        for key, pred in answers.items():
            x = c["answers"][key]
            mat = np.vstack([x[a], x[b]]).astype(float)
            pred[test[obs], slot[obs]] = odds(mat, keep, ~keep, label)
    for task in ("conditional_reply", "joint_reply"):
        m = y if task == "conditional_reply" else np.ones_like(y)
        obs = target[m]
        forecasts = {}
        for name, mat in answers.items():
            pred = mat[np.arange(len(m)), c["who"][idx]] if task == "conditional_reply" else (p * mat).sum(1)
            forecasts[name] = pred[m]
        for name, ref in forecasts.items():
            if name == "route":
                continue
            new = forecasts["route"]
            a = (obs - ref) ** 2
            b = (obs - new) ** 2
            rows.append(
                dict(
                    task=task,
                    scope="all",
                    horizon=h,
                    split=split,
                    ref=name,
                    model="route",
                    n=len(a),
                    events=obs.sum(),
                    base=a.mean(),
                    score=b.mean(),
                    gain=(a - b).mean(),
                    forecast=new.mean(),
                    rate=obs.mean(),
                    **stats(frame.loc[m], a - b),
                )
            )
        if split == "strict":
            pred = forecasts["route"]
            bounds = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]
            for lo, hi in pairwise(bounds):
                a = (pred >= lo) & (pred < hi)
                if a.any():
                    rows.append(
                        dict(
                            task="reply_bins",
                            scope=task,
                            horizon=h,
                            split=split,
                            model="route",
                            threshold=lo,
                            n=a.sum(),
                            events=obs[a].sum(),
                            forecast=pred[a].mean(),
                            rate=obs[a].mean(),
                        )
                    )


def evaluate(z, c, idx, h, y, bank, split, rows):
    u, w = c["u"][idx], c["w"][idx]
    n = len(u)
    frame = z["frame"].iloc[u].reset_index(drop=True)
    group = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    lead = c["when"][idx]
    shooter = z["i"][u]
    victim = z["j"][u]
    who = c["who"][idx]
    delayed = lead >= 64
    rival = c["ok"][idx]
    first = c["clear"][idx] & rival
    reply = c["reply"][idx]
    target = np.eye(11)[np.where(y, who, 10)]
    for q in bank.values():
        assert np.allclose(q * ~rival, 0)
        assert (q >= 0).all() and (q.sum(1) < 1 + 1e-8).all()

    def metrics(p):
        both = np.c_[p, 1 - p.sum(1)]
        cond = p / p.sum(1, keepdims=True).clip(min=1e-12)
        return dict(
            named=((both - target) ** 2).sum(1),
            nll=-(target * np.log(both.clip(min=1e-12))).sum(1),
            occurrence=(both[:, -1] - target[:, -1]) ** 2,
            assignment=((cond - target[:, :10]) ** 2).sum(1),
        )

    model = bank["route"]
    top = model.argmax(1)
    good = (top == who) & y
    alt = (bank["static"].argmax(1) == who) & y
    score = metrics(model)
    for name, p in bank.items():
        if name == "route":
            continue
        ref = metrics(p)
        for scope, m in [
            ("all", np.ones(n, bool)),
            ("hidden", ~first.any(1)),
            ("visible", first.any(1)),
            ("multiple", rival.sum(1) > 1),
            ("fatal", z["died"][u]),
            ("live", ~z["died"][u]),
            ("no_recent", ~z["prior"][u, w, 3]),
        ]:
            if scope != "all" and (name != "static" or split != "strict"):
                continue
            for task in score:
                k = m & y if task == "assignment" else m
                if scope != "all" and task not in ("named", "assignment"):
                    continue
                a, b = ref[task][k], score[task][k]
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        horizon=h,
                        split=split,
                        ref=name,
                        model="route",
                        n=k.sum(),
                        events=y[k].sum(),
                        base=a.mean(),
                        score=b.mean(),
                        gain=(a - b).mean(),
                        accuracy=good[k].sum() / y[k].sum(),
                        ref_accuracy=((p.argmax(1) == who) & y & k).sum() / y[k].sum(),
                        **stats(frame.loc[k], a - b),
                    )
                )
                if scope == "all" and task == "named":
                    print(
                        split,
                        h,
                        name,
                        k.sum(),
                        y.sum(),
                        round(a.mean(), 7),
                        round(b.mean(), 7),
                        round(rows[-1]["series_low"], 7),
                        round(rows[-1]["series_high"], 7),
                        flush=True,
                    )

    def earliest(conf, level):
        k = np.flatnonzero(conf >= level)
        order = k[np.lexsort((victim[k], shooter[k], -conf[k], z["tick"][u[k]], group[k]))]
        return order[np.unique(group[order], return_index=True)[1]]

    for key in ("static", "route", "arrival"):
        p = bank[key]
        q = p.max(1)
        pred = p.argmax(1)
        yes = (pred == who) & y

        def alert(scope, k, level, yes=yes, key=key, q=q, pred=pred):
            if not len(k):
                return
            a = k[yes[k]]
            other = k[~yes[k]]
            preempt, respond, rescue, contact, returns = reply[a].sum(0)
            rows.append(
                dict(
                    task="alert",
                    scope=scope,
                    horizon=h,
                    split=split,
                    model=key,
                    threshold=level,
                    n=len(k),
                    events=len(a),
                    forecast=q[k].mean(),
                    rate=yes[k].mean(),
                    role_miss=y[other].sum(),
                    one_second=delayed[a].sum(),
                    early=((~delayed[other]) & ~y[other] & (h == "late")).sum(),
                    late=((delayed[other]) & (lead[other] <= 192) & (h == "early")).sum(),
                    absent=(lead[other] > 192).sum(),
                    original=(
                        (who[other] == shooter[other]) & ((h == "full") | (delayed[other] == (h == "late")))
                    ).sum(),
                    lead=np.median(lead[a]) / 64 if len(a) else np.nan,
                    preempt=preempt,
                    respond=respond,
                    rescue=rescue,
                    contact=contact,
                    returns=returns,
                    hidden=(~first[a, pred[a]]).sum(),
                )
            )

        levels = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6] if split == "strict" else [0.05, 0.1, 0.2]
        for level in levels:
            alert("first", earliest(q, level), level)
            if split == "strict":
                shared = np.maximum(model.max(1), bank["static"].max(1))
                alert("same", earliest(shared, level), level)
        if split != "strict":
            continue
        peak = np.zeros(group.max() + 1)
        np.maximum.at(peak, group, q)
        for vol in (100, 250, 500):
            level = np.sort(peak)[-vol]
            k = earliest(q, level)
            alert("volume" + str(vol), k, level)
            if key == "route" and vol == 100:
                for row in np.r_[
                    k[np.argsort(-q[k])[:2]], k[yes[k]][np.argsort(-q[k][yes[k]])[:3]], k[yes[k] & reply[k, 2]][:2]
                ]:
                    v = u[row]
                    print(
                        "call",
                        h,
                        z["r"][v],
                        z["tick"][v],
                        shooter[row],
                        victim[row],
                        w[row],
                        pred[row],
                        round(q[row], 5),
                        who[row],
                        lead[row],
                        reply[row].astype(int),
                        flush=True,
                    )
        bins = [0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01]
        for a, b in pairwise(bins):
            m = (q >= a) & (q < b)
            if m.any():
                rows.append(
                    dict(
                        task="calibration",
                        scope="all",
                        horizon=h,
                        split=split,
                        model=key,
                        threshold=a,
                        n=m.sum(),
                        events=yes[m].sum(),
                        forecast=q[m].mean(),
                        rate=yes[m].mean(),
                    )
                )
    if split == "strict":
        for scope, m in [
            ("all", y),
            ("hidden", y & ~first.any(1)),
            ("right", good),
            ("wrong", ~good & y),
            ("missed_by_static", good & ~alt),
        ]:
            preempt, respond, rescue, contact, returns = reply[m].sum(0)
            rows.append(
                dict(
                    task="response",
                    scope=scope,
                    horizon=h,
                    split=split,
                    model="route",
                    n=m.sum(),
                    events=good[m].sum(),
                    preempt=preempt,
                    respond=respond,
                    rescue=rescue,
                    contact=contact,
                    returns=returns,
                    lead=np.median(lead[m]) / 64,
                )
            )


def main():
    z = read()
    outcomes(z)
    labels(z)
    probe(z)
    _, mat = design(z)
    c = setup(z)
    resources(z, c)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        full = {}
        for idx, h, y, bank in fit(z, mat["coupled"], c, split):
            for key in ("static", "route", "arrival"):
                full[key] = full.get(key, 0) + bank[key]
            rescue(z, c, idx, h, y, bank, split, rows)
            evaluate(z, c, idx, h, y, bank, split, rows)
        evaluate(z, c, idx, "full", c["valid"][idx], full, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "willowfincue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
