"""Who rescues or trades after a nonfatal injury? Development, sampled preplant.

Freeze at end of damage tick. Windows stop at round end or 192 ticks.
Include every eligible clock. Only opposing firearm kills by someone alive
through the kill tick count as direct edges. Death by any cause still stops
survival. Labels are descriptive and overlap, especially across repeated
injuries. Intervene means a teammate of the injured player kills the
original shooter. A save also requires the victim to last through horizon.
Before_loss means the helper wins first but the victim still falls.
A trade requires the shooter to kill the victim and a helper to kill that
shooter strictly later, within 128 ticks and the same three-second window.
A refund requires the shooter to kill the victim. Another teammate then
kills a different opponent within 128 ticks and no direct trade occurs. A double
means the shooter kills the victim then a different player. Outgoing means
a shooter kills a bystander even if the victim lives. These labels do not
identify intent or establish that an action prevented a death.

Local uses roster, health, weapons, spacing, prior action and the focal
pair's geometry. Angle adds current bystander aim, clear lines, readiness,
competing threats and pressure. Stale uses half-second-old geometry.
Wrong rotates nonfocal teammates' headings. Full adds motion and history.
Reverse projects the opposite displacement. Prior flags any living ally's
firearm damage exchange with the shooter from -32 through 0. Silent also
rules out shots by living allies in that window. First-call names always
use the fixed static aim, readiness and range rule, including local calls.

All inputs are known through the hit. Rays, smoke, flash and aim are
replay proxies. Strict refits exclude both teams, event and map together.
Brier gives every injury equal weight. Intervals resample entire series
and events with fitted predictions fixed. Alerts use the first qualifying
clock per round. Reported lead is to the defining kill, not necessarily
the time at which all parts of the outcome become knowable.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from breachdrop16 import predict
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from pressmatch16 import compare
from rippleaway16 import changed, prepare
from ripplegrid16 import read
from ripplejoint16 import fetch


def timeline(t):
    events = np.load(OUT / "popfire-local.npz")["events"]
    e = events[
        (events[:, 5] == 1)
        & (events[:, 4] == 1)
        & (events[:, 2] >= 0)
        & (events[:, 3] >= 0)
        & (events[:, 2] // 5 != events[:, 3] // 5)
    ]
    r = np.arange(len(t["r"]))
    i, j = t["i"], t["j"]
    lag = t["lag"]
    gun = np.zeros_like(lag, bool)
    for q, (row, now) in enumerate(zip(t["r"], t["tick"])):
        a, b = np.searchsorted(e[:, 0], [row, row + 1])
        _, tick, src, dst, *_ = e[a:b].T
        use = (tick > now) & (tick <= now + 192)
        gun[q, dst[use]] = True
        np.testing.assert_array_equal(lag[q, dst[use]], tick[use] - now)
        np.testing.assert_array_equal(t["killer"][q, dst[use]], src[use])
    k = t["killer"]
    live = t["now"][:, :, 5] > 0
    gun &= live[r[:, None], k] & (lag[r[:, None], k] > lag)
    victim, shooter = lag[r, j], lag[r, i]
    other = np.arange(10) != j[:, None]
    fired = k[r, i]
    intervention = gun[r, i] & (fired != j)
    finish = gun[r, j] & (k[r, j] == i)
    save = intervention & (victim > 192)
    trade = intervention & finish & (shooter > victim) & (shooter <= victim + 128)
    before = intervention & (victim <= 192) & (shooter < victim)
    selfkill = gun[r, i] & (fired == j)
    # Strictly after the casualty, no simultaneous collateral kills.
    refund = gun & (k != j[:, None]) & ((k // 5) == (j[:, None] // 5)) & (np.arange(10) != i[:, None])
    refund &= (lag > victim[:, None]) & (lag <= victim[:, None] + 128) & finish[:, None] & ~trade[:, None]
    outgoing = gun & (k == i[:, None]) & other
    double = outgoing & (lag > victim[:, None]) & finish[:, None]
    reverse = gun & (k == j[:, None]) & (np.arange(10) != i[:, None])
    ally_finish = gun[r, j] & (k[r, j] != i)
    no = np.full(len(r), 999)

    def time(mask):
        return np.where(mask, lag, 999).min(1)

    times = dict(
        intervene=np.where(intervention, shooter, no),
        save=np.where(save, shooter, no),
        before_loss=np.where(before, shooter, no),
        trade=np.where(trade, shooter, no),
        refund=time(refund),
        finish=np.where(finish, victim, no),
        self_kill=np.where(selfkill, shooter, no),
        outgoing=time(outgoing),
        double=time(double),
        reverse=time(reverse),
        ally_finish=np.where(ally_finish, victim, no),
    )
    return times


def descriptive(rows, t, times, ref):
    for name, u in times.items():
        ids = u <= 192
        k = np.flatnonzero(ids)
        keys = np.c_[t["r"][k], t["tick"][k] + u[k]]
        n = len(k)
        print(
            name,
            n,
            len(np.unique(keys, axis=0)),
            np.median(u[k]),
            round(t["win"][k].mean(), 4),
            round(ref[k].mean(), 4),
        )
        rows.append(
            dict(
                test="observed",
                task=name,
                n=n,
                rounds=len(np.unique(t["r"][k])),
                clocks=len(np.unique(keys, axis=0)),
                early_end=(t["remaining"][k] < 192).sum(),
                wins=t["win"][k].sum(),
                expected=ref[k].sum(),
                median_ticks=np.median(u[k]),
                half=(u[k] >= 32).sum(),
                second=(u[k] >= 64).sum(),
            )
        )


def historical(t):
    # Focal to bystander injury and shot links known through impact.
    e = np.load(OUT / "popfire-local.npz")["events"]
    e = e[(e[:, 4] == 1) & (e[:, 2] >= 0)]
    result = np.zeros((len(t["r"]), 10, 4), bool)
    for n, (r, time, i, j) in enumerate(zip(t["r"], t["tick"], t["i"], t["j"])):
        a, b = np.searchsorted(e[:, 0], [r, r + 1])
        _, tick, src, dst, _, kind, amount = e[a:b].T
        recent = (tick >= time - 32) & (tick <= time)
        hit = recent & (kind == 0) & (dst >= 0) & (amount > 0) & (dst // 5 != src // 5)
        result[n, src[hit & ((dst == i) | (dst == j))], 0] = True
        result[n, dst[hit & ((src == i) | (src == j))], 1] = True
        result[n, src[recent & (kind == 2)], 2] = True
        result[n, dst[hit], 3] = True
    return result


def links(t, z):
    from gapfresh16 import rotate

    n = len(t["r"])
    q = np.arange(n)
    rid = q[:, None]
    slot = np.arange(10)[None]
    i, j = t["i"], t["j"]
    target = np.where(t["own"], i[:, None], j[:, None])
    friend = np.where(t["own"], j[:, None], i[:, None])
    other = z["away"]
    group = [other & t["own"], other & ~t["own"]]
    active = z["live"]
    assert (active == (t["now"][:, :, 5] > 0)).all()
    past = historical(t)
    x = z["x"]

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    def best(v):
        return np.c_[(v * group[0]).max(1), (v * group[1]).max(1)]

    def total(v):
        return np.c_[(v * group[0]).sum(1), (v * group[1]).sum(1)]

    close = norm(x[:, -1, :, :3] - x[rid, -1, friend, :3])
    gap = norm(x[:, -1, :, :3] - x[rid, -1, target, :3])
    nearby = np.exp(-gap / 750)
    spacing = np.exp(-close / 500)
    hands = x[:, -1, :, 8] > 0
    recent = changed(x, 5)
    k = np.load(OUT / "ripplekit-local.npz")
    np.testing.assert_array_equal(k["r"], t["r"])
    np.testing.assert_array_equal(k["tick"], t["tick"])
    gun = k["kit"][:, :, 12]
    hp = x[:, -1, :, 5]
    loaded = hands & (x[:, -1, :, 9] == 0) & (gun >= 4)
    ready = 0.2 + 0.8 * loaded * (~recent)
    # Roster and point of contact, excluding views or movement by others.
    local = np.c_[
        t["state"],
        t["local"],
        t["action"][:, :-2],
        t["utility"],
        best(nearby),
        best(spacing),
        best(nearby * ready),
        total(loaded),
        total(past[:, :, 2]),
        total(past[:, :, 0]),
        total(past[:, :, 1]),
    ]
    who = np.where(other, rotate(other), slot)

    def geometry(h, swap):
        state = x[:, h].copy()
        if swap:
            state[:, :, 3:5] = state[rid, who, 3:5]
        ang = degrees(state)
        valid = z["wall"][:, int(h == 5)] & ~z["screen"][:, int(h == 5)]
        attack = valid[rid, slot, target]
        defense = valid[rid, target, slot]
        narrow = np.exp(-ang[rid, slot, target] / 10)
        danger = np.exp(-ang[rid, target, slot] / 10)
        proximity = np.exp(-norm(state[:, :, :3] - state[rid, target, :3]) / 750)
        # The alternative player may be committed to someone else.
        competitors = (slot[:, :, None] // 5 != slot[:, None, :] // 5) & (slot[:, None, :] != target[:, :, None])
        competing = (np.exp(-ang / 15) * competitors * valid).max(2)
        pressure = (0.18 + 0.82 * narrow) * attack * ready
        threat = (0.18 + 0.82 * danger) * defense
        components = np.c_[
            best(narrow),
            best(danger),
            best(pressure),
            best(threat),
            best(pressure * (1 - competing)),
            best(threat * (1 - hp / 120)),
            total(attack),
            best(pressure * (1 - threat)),
        ]
        return components, pressure, threat, narrow, proximity

    def dynamics(swap=False, reverse=False):
        u, press, risk, align, _ = geometry(5, swap)
        _, prev, _, old, _ = geometry(1, swap)
        step = x[:, -1, :, :3] - x[:, 1, :, :3]
        if swap:
            step = step[rid, who]
        if reverse:
            step = -step
        predicted = x[:, -1, :, :3] + step / np.maximum(1, norm(step)[:, :, None] / 125)
        projected = np.exp(-norm(predicted - predicted[rid, target]) / 750)
        support = np.exp(-norm(predicted - predicted[rid, friend]) / 500)
        more = np.c_[
            best(projected),
            best(projected * align),
            best(support * align),
            best(projected * support),
            best((align - old).clip(0) * nearby),
            best((press - prev).clip(0)),
            best(press * past[:, :, 2]),
        ]
        return np.c_[local, u, more], press, risk, align, projected

    full, press, risk, align, projected = dynamics()
    wrong = np.c_[local, geometry(5, True)[0]]
    reverse = dynamics(False, True)[0]
    angle = geometry(5, False)[0]
    old = geometry(1, False)[0]
    form = dict(
        local=local, angle=np.c_[local, angle], stale=np.c_[local, old], full=full, wrong=wrong, reverse=reverse
    )
    # Pick a named supporter from the living teammates, no event conditioning.
    score = dict(
        near=nearby,
        static=press + 0.15 * align + 0.15 * nearby,
        mobile=press + 0.15 * align + 0.15 * projected + 0.25 * past[:, :, 0],
    )
    helper = {k: np.where(group[0].any(1), np.where(group[0], v, -1).argmax(1), -1) for k, v in score.items()}
    return form, helper, past


def forecast(d, t, features, times):
    r = t["r"]
    n = len(load_forecasts()[0])
    groups = list(partners(d, r, n, "both", True))
    tasks = ["intervene", "save", "trade", "double", "outgoing", "reverse", "refund"]
    y = np.c_[np.column_stack([times[k] <= 192 for k in tasks]), t["win"]].astype(float)
    tasks.append("win")
    # Drop impossible responses and do not condition on any future casualty.
    allowed = t["count"] > 1

    def fit(key):
        print("fitting", key, flush=True)
        x = features[key].astype(float)
        pred = predict(x, y, groups)
        pred[:, :5] *= allowed[:, 0, None]
        pred[:, 5] *= allowed[:, 1]
        pred[:, 6] *= allowed.all(1)
        return key, dict(zip(tasks, pred.T))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f = dict(pool.map(fit, features))
    return f


def rates(rows, frame, t, helper, past, times, pred):
    from startcover16 import bootstrap

    q = np.arange(len(frame))
    ally = t["own"] & (np.arange(10) != t["j"][:, None]) & (t["now"][:, :, 5] > 0)
    prior = ((past[:, :, :2].any(2)) & ally).any(1)
    silent = ~(ally & past[:, :, 2]).any(1)
    who = t["killer"][q, t["i"]]
    for name in ["intervene", "save", "trade", "double", "refund"]:
        y = times[name] <= 192
        for model in ("local", "angle"):
            p = pred[model][name]
            for lo, hi in zip([0, 0.05, 0.10, 0.20, 0.40, 0.60], [0.05, 0.10, 0.20, 0.40, 0.60, 1.1]):
                m = (p >= lo) & (p < hi)
                if not m.any():
                    continue
                rows.append(
                    dict(
                        test="calibration",
                        task=name,
                        model=model,
                        threshold=lo,
                        n=m.sum(),
                        expected=p[m].sum(),
                        hits=y[m].sum(),
                    )
                )
            cuts = [0.25, 0.4, 0.6] if name == "intervene" else [0.10, 0.20, 0.30]
            for cutoff in cuts:
                m = np.flatnonzero(p >= cutoff)
                if not len(m):
                    continue
                ix = m[~pd.Series(t["r"][m]).duplicated().to_numpy()]
                hits = ix[y[ix]]
                intervals = {}
                if frame.series.to_numpy()[ix].size > 1:
                    intervals = bootstrap(frame.series.to_numpy()[ix])(y[ix].astype(float))
                rows.append(
                    dict(
                        test="first_call",
                        task=name,
                        model=model,
                        threshold=cutoff,
                        n=len(ix),
                        expected=p[ix].sum(),
                        hits=len(hits),
                        half=(times[name][hits] >= 32).sum(),
                        second=(times[name][hits] >= 64).sum(),
                        precision_low=intervals.get("low"),
                        precision_high=intervals.get("high"),
                        named=(helper["static"][hits] == who[hits]).sum()
                        if name not in ("double", "refund")
                        else np.nan,
                        already=prior[hits].sum(),
                    )
                )
        if name in ("double", "refund"):
            continue
        for stage, mask in dict(
            all=y, multiple=y & (t["count"][:, 0] >= 3), untouched=y & ~prior, silent=y & silent & ~prior
        ).items():
            if not mask.any():
                continue
            u = who[mask]
            for k, ref in [("static", "near"), ("mobile", "static")]:
                top = helper[k][mask] == u
                ctrl = helper[ref][mask] == u
                delta = top.astype(float) - ctrl
                score = bootstrap(frame.series.to_numpy()[mask])(delta)
                rows.append(
                    dict(
                        test="name_given_kill",
                        task=name,
                        model=k,
                        control=ref,
                        stage=stage,
                        n=mask.sum(),
                        hits=top.sum(),
                        baseline=ctrl.sum(),
                        **score,
                    )
                )
    p = pred["angle"]["intervene"]
    hits = (p > 0.40) & (times["intervene"] >= 64) & (times["intervene"] <= 192) & ~prior & silent
    if hits.any():
        r = np.argmax(p * hits)
        print(
            "example",
            frame.iloc[r][["series", "demo", "round"]].tolist(),
            t["tick"][r] - t["start"][r],
            t["i"][r],
            t["j"][r],
            who[r],
            times["intervene"][r],
            p[r],
            helper["static"][r],
            t["win"][r],
            flush=True,
        )
    return prior, silent


def value(reference, pred):
    # The held mesh values one opposing or friendly off-pair death relative
    # to no such event. Decrease no-kill mass by the predicted crossing
    # probabilities and allow at most one extra bystander death. This is a
    # sensitivity test: conditional independence can overcount combat risk.
    pair = reference["pair"]
    w = np.einsum("np,npq->nq", pair, reference["grid"])
    base = reference["both"]
    safe = reference["away"][:, 0]
    result = dict(joint=base)
    for name in ("local", "angle", "wrong", "full"):
        enemy = pred[name]["reverse"]
        own = pred[name]["outgoing"]
        effect = safe * (enemy * (w[:, 1] - w[:, 0]) + own * (w[:, 2] - w[:, 0])) / np.maximum(1, enemy + own)
        result[name] = np.clip(base + effect, 0, 1)
    delta = result["angle"] - result["local"]
    result["increment"] = np.clip(base + delta, 0, 1)
    result["flip"] = np.clip(base - delta, 0, 1)
    return result


def evaluation(d, t, pred, times, past, helpers, reference):
    rows = []
    descriptive(rows, t, times, reference["both"])
    f = d.iloc[t["r"]].reset_index(drop=True)
    prior, silent = rates(rows, f, t, helpers, past, times, pred)
    values = value(reference, pred)
    n = len(load_forecasts()[0])
    r = t["r"]
    first = ~pd.Series(r).duplicated().to_numpy()
    stages = dict(all=r >= 0, core=r < n, extra=r >= n, first=first, untouched=~prior, silent=~prior & silent)
    for stage, mask in stages.items():

        def save(task, model, control, y, p, q, stage=stage, mask=mask):
            w = np.full(mask.sum(), 1 / mask.sum())
            effect = compare(f[mask], y[mask], p[mask], q[mask], w)
            rows.append(dict(test="strict", task=task, stage=stage, model=model, control=control, **effect))
            if stage == "all" and control in ("local", "joint"):
                print(
                    task,
                    model,
                    control,
                    np.round([effect[k] for k in ("base", "brier", "gain", "series_low", "series_high")], 6),
                )

        cases = [("local", "angle")]
        if stage == "all":
            cases.extend([("stale", "angle"), ("wrong", "angle"), ("angle", "full"), ("reverse", "full")])
        for task in pred["angle"]:
            y = t["win"] if task == "win" else times[task] <= 192
            for ref, key in cases:
                save(task, key, ref, y, pred[ref][task], pred[key][task])
        if stage in ("all", "core", "extra", "first"):
            tests = [("joint", "angle"), ("joint", "increment")]
            if stage == "all":
                tests.extend(
                    [
                        ("joint", "local"),
                        ("local", "angle"),
                        ("joint", "full"),
                        ("wrong", "angle"),
                        ("flip", "increment"),
                    ]
                )
            for ref, key in tests:
                save("mesh_win", key, ref, t["win"], values[ref], values[key])
    return pd.DataFrame(rows)


def main():
    d = development()[0]
    z = prepare(d)
    t = read()
    for key in ("r", "tick", "i", "j"):
        np.testing.assert_array_equal(t[key], z[key])
    reference = fetch("strict", t)
    assert reference["use"].all()
    times = timeline(t)
    form, helpers, past = links(t, z)
    pred = forecast(d, t, form, times)
    out = evaluation(d, t, pred, times, past, helpers, reference)
    out.to_csv(OUT / "weavetrade.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
