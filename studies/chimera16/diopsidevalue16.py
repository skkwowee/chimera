"""Diopside. Does allied damage precede a teammate's death?

Augite development-only injuries scored at impact. H is the first future
teammate firearm damage on the original attacker. D is any death of the
injured victim. Before requires H < D. After requires D < H, regardless of
who killed the victim. Ties are separate. Alive requires no death through
128 ticks. Late requires 32 <= H <= 128. Earlier events count against late.

Compare direct heads with integration over two marginal time distributions
under independence, plus controls for time reversal and incorrect identities.
This is a descriptive spectator study. Lines and weapon timing are proxies.
Damage after a death need not be a trade and early damage does not establish
that a player was saved. Fixed-forecast series intervals exclude selection
and refitting uncertainty. Clocks within a round can overlap.

Trace uses the Augite moving line model. Risk adds injury severity,
opponent exposure, motion and attack timing. Train Gate on untied H
episodes to separate before and after as a function of the H time bin
and the 49 risk features. Fit a second head on Before for survival
through the deadline. At test, integrate over eight bins using only
Trace's predicted hit CDF, monotonized by cumulative maximum up to
the two-second probability. Estimate the tie fraction per bin on
training only, shrinking toward .01 by 25 pseudo-observations. Gate_risk
uses Risk's CDF instead. No_time removes time from the order head only.
Other_delay supplies the delay of another opponent. The motion and
source substitutions in static_gate, wrong_gate, reverse_gate, donor_gate
and past_gate change only the projected helper line features of Gate.
Risk_past shifts helper motion, Past shifts the victim pair's aim.

The compact live logistic win model uses equipment, strength, clock and
side. Add victim and attacker death states, allied damage and its order
as training descriptors. Integrate the fitted prices over ten forecast
cells only. Ties merge with Before for pricing. Deaths, Hit and Order
use the same joint law. Order_gate reallocates the predicted help
timing within each victim death group, keeping both death marginals
and their overlap. Compare to a direct ridge win forecast. Earlier
contacts are not excluded for alert thresholds, which use the first
crossing per eligible round. Lead is to H among correct calls.
"""

import time

import arfvedsonitevalue16 as ar
import augitevalue16 as u
import crocidolitevalue16 as c
import numpy as np
import pandas as pd
from competition16 import degrees
from scipy.special import expit

FILE = c.OUT / "diopsidevalue.csv"
BINS = np.array([7, 15, 23, 31, 47, 63, 95, 128])
MID = np.array([4, 11, 19, 27, 39, 55, 79, 112])


def threat(z, roles, series, info, args, f):
    r, v, j, _, extra, _ = roles
    body = z["x"][:, 0]
    pose = body[:, :, :3]
    last = f["last"][:, :, :3]
    yaw = degrees(body)
    rival = args["wrong"]
    nxt = c.rotate(z["live"])[r, v]
    loaded = info["loaded"]
    lag = series["wait"]
    bones = f["lines"]

    def hazard(m):
        i = nxt if m == "substitute" else v
        a = rival if m == "stranger" else j
        eye = pose[r, a] - pose[r, i]
        size = c.norm(eye)
        direction = c.unit(eye)
        speed = (pose - last)[r, i] / 27.5
        escape = -(speed * direction).sum(1)
        drift = (pose - last)[r, a] / 27.5
        depth = ((drift - speed) * direction).sum(1)
        side = c.norm(np.cross(speed - drift, direction))
        facing = degrees(z["x"][:, 1]) if m == "past" else yaw
        locked = np.exp(-facing[r, a, i] / 7)
        reverse = np.exp(-facing[r, i, a] / 10)
        angle = np.exp(-facing[r, a, i] / 2)
        visible = z["seen"][r, 0, a, i].astype(float)
        k = 2 if m == "reverse" else 0
        first = bones[r, k, a, i]
        second = bones[r, k + 1, a, i]
        if m == "fixed":
            first = second = visible
        hp = body[r, i, 5]
        allowed = loaded[r, a]
        wait = lag[r, rival] if m == "clock" else lag[r, a]
        ready = allowed * np.exp(-wait / 16)
        fire = loaded[r, i] * np.exp(-lag[r, i] / 16)
        dmg = extra[:, 0] * 100
        burst = np.exp(-hp / 32)
        shots = hp / dmg.clip(5)
        dry = body[r, a, 8] <= 2
        near = np.exp(-size / 650.0)
        harm = locked * ready * burst
        return np.column_stack(
            [
                visible,
                first,
                second,
                first * second,
                first * locked,
                second * locked,
                first * harm,
                second * harm,
                first * burst,
                second * burst,
                first * near,
                second * near,
                escape,
                side,
                depth,
                escape * harm,
                side * harm,
                near,
                near * locked,
                near * burst,
                ready,
                fire,
                fire * reverse,
                locked,
                reverse,
                angle,
                harm,
                locked * ready,
                locked * burst,
                ready * burst,
                locked * reverse,
                locked * fire,
                reverse * ready,
                burst,
                burst * angle,
                hp <= dmg,
                hp <= 2 * dmg,
                shots.clip(0, 5),
                np.exp(-shots / 2),
                dry,
                dry * locked,
                dry * burst,
                allowed,
                allowed * locked,
                angle * ready,
                (wait <= 8) * allowed,
                locked * (wait <= 8) * allowed,
                locked * allowed * first,
                locked * allowed * second,
            ]
        )

    bank = {k: hazard(k) for k in ("risk", "stranger", "substitute", "reverse", "fixed", "clock", "past")}
    assert all(w.shape[1] == 49 for w in bank.values())
    return bank


def fetch():
    d, z, frame, roles, panel, info, series, items, parts, masks, args, targets, outcome, f = u.sample()
    rich, _, _ = u.geometry(z, roles, info, series, args, f)
    lines = u.trajectories(z, frame, roles, args, info, series, f)
    additions, flags = u.new_paths(z, roles, args, info, series, lines)
    take = ("trace", "static", "wrong", "reverse_path", "donor", "past")
    x, cols = u.design(panel, roles, parts, rich, {k: additions[k] for k in take})
    offset = x.shape[1]
    cols["lag_motion"] = cols["past"]
    danger = threat(z, roles, series, info, args, f)
    for k, y in danger.items():
        added = offset + np.arange(y.shape[1])
        cols[k] = np.r_[cols["trace"], added]
        if k == "risk":
            for name in ("static", "wrong", "reverse_path", "donor", "past", "select"):
                cols["risk_" + name] = np.r_[cols[name], added]
        offset += y.shape[1]
    names = (
        "trace",
        "lag_motion",
        "static",
        "wrong",
        "reverse_path",
        "donor",
        "risk",
        "select",
        "stranger",
        "substitute",
        "reverse",
        "fixed",
        "clock",
        "past",
        "risk_static",
        "risk_wrong",
        "risk_reverse_path",
        "risk_donor",
        "risk_past",
        "risk_select",
    )
    cols = {k: cols[k] for k in names}
    x = np.column_stack([x, *danger.values()])
    masks["noray"] = ~flags["ray"]
    masks["latepath"] = flags["second"] & ~flags["soon"]
    masks["multiple"] = args["friends"].sum(1) > 1
    r, v, j, _, _, _ = roles
    masks["equal"] = args["friends"].sum(1) * 2 + 2 == z["live"].sum(1)
    masks["weak"] = z["x"][r, 0, v, 5] <= 35
    return d, z, frame, roles, x, cols, masks, targets, outcome, f, flags


def goals(targets, o, f):
    h = o["helper"]
    t = o["victim"]
    has = h <= 128
    died = t <= 128
    before = has & (h < t)
    after = has & (t < h)
    tied = has & (t == h)
    assert (before.astype(int) + after + tied == has).all()
    late = has & (h >= 32)
    ret = dict(
        before=before,
        after=after,
        alive=has & ~died,
        then=before & died,
        live_late=late & before,
        lost_late=late & after,
        any=has,
        timely=late,
        death=died,
        source=f["dead"] <= 128,
        trade=targets["trade"],
        win=targets["win"],
    )
    # For pricing, ties share the "hit on or before death" cell.
    state = np.select(
        [~died & ~has, ~died & has, died & ~has, died & (before | tied), after], [0, 1, 2, 3, 4], default=-1
    )
    assert state.min() >= 0
    idx = state * 2 + ret["source"]
    y = np.column_stack([*ret.values(), h[:, None] <= BINS, t[:, None] <= MID, np.eye(10)[idx]])
    return ret, y, idx


def compose(bank, y):
    n = len(y)
    raw = {key: {k: w[:, i] for k, w in bank.items()} for i, key in enumerate(y)}
    for model in (
        "risk",
        "trace",
        "risk_wrong",
        "risk_static",
        "risk_reverse_path",
        "risk_select",
        "risk_donor",
        "stranger",
        "substitute",
        "risk_past",
    ):
        p = bank[model]
        b = raw["any"][model]
        d = raw["death"][model]
        h = np.maximum.accumulate(np.minimum(b[:, None], p[:, n : n + 8]), 1)
        hit = np.diff(h, axis=1, prepend=0)
        death = np.maximum.accumulate(np.minimum(d[:, None], p[:, n + 8 : n + 16]), 1)
        assert np.allclose(hit.sum(1), b)
        for key, v in [
            ("race_" + model, death),
            ("flip", death[:, ::-1]),
            ("flat", np.broadcast_to(death.mean(1)[:, None], death.shape)),
        ]:
            if model != "risk" and key in ("flip", "flat"):
                continue
            h_late = hit[:, 4:]
            estimates = dict(
                before=(hit * (1 - v)).sum(1),
                after=(hit * v).sum(1),
                alive=b * (1 - d),
                then=(hit * (d[:, None] - v)).sum(1),
                live_late=(h_late * (1 - v[:, 4:])).sum(1),
                lost_late=(h_late * v[:, 4:]).sum(1),
            )
            for task, value in estimates.items():
                raw[task][key] = value
    return raw


def timing(t):
    return np.column_stack([np.log(1 + t), t / 64, t <= 7, t <= 15, t < 32, t < 64])


def branches(cv, x, cols, bank, y, outcome, raw):
    # Training knows the realized H time bin. Integrate the held model over
    # predicted hit times. No held time, existence or survival enters fitting.
    cut = len(y)
    observed = outcome["helper"]
    bins = np.searchsorted(BINS, observed).clip(0, 7)
    ticks = timing(MID)
    actual = ticks[bins]
    n = len(x)
    where = y["any"]
    truth = y["before"]
    tied = y["any"] & ~y["before"] & ~y["after"]
    assert not (truth & tied).any()
    controls = ("risk", "reverse", "fixed", "stranger", "substitute", "clock", "past")
    known = {k: np.zeros((n, 8)) for k in (*controls, "still", "alive", "ties")}
    for train, test in zip(*cv, strict=True):
        if not test.any():
            continue
        use = where & train
        known["ties"][test] = (np.bincount(bins[use], weights=tied[use], minlength=8) + 0.25) / (
            np.bincount(bins[use], minlength=8) + 25
        )
        for key in (*controls, "still", "alive"):
            f = key if key in controls else "risk"
            on = use & truth if key == "alive" else use & ~tied
            response = y["alive"] if key == "alive" else truth
            design = x[:, cols[f][-49:]]
            ts = actual * 0 if key == "still" else actual
            a = np.column_stack([design[on], ts[on]])
            center = a.mean(0)
            scale = a.std(0).clip(0.2)
            xy = np.c_[np.ones(on.sum()), (a - center) / scale]
            p = logistic(xy, response[on].astype(float), 64)
            beta = p[1:] / scale
            logit = p[0] - center @ beta + design[test] @ beta[:-6]
            tick = (ticks @ beta[-6:]) if key != "still" else np.zeros(8)
            known[key][test] = expit(logit[:, None] + tick)
    for key, model in [
        ("gate", "trace"),
        ("gate_risk", "risk"),
        ("static_gate", "static"),
        ("wrong_gate", "wrong"),
        ("reverse_gate", "reverse_path"),
        ("donor_gate", "donor"),
        ("past_gate", "lag_motion"),
        ("select_gate", "select"),
        ("no_time", "trace"),
        ("backwards", "trace"),
        ("still_victim", "trace"),
        ("other_victim", "trace"),
        ("other_source", "trace"),
        ("lag_face", "trace"),
        ("other_delay", "trace"),
        ("reverse_victim", "trace"),
    ]:
        name = {
            "no_time": "still",
            "other_victim": "substitute",
            "still_victim": "fixed",
            "other_source": "stranger",
            "other_delay": "clock",
            "lag_face": "past",
            "reverse_victim": "reverse",
        }.get(key, "risk")
        p = bank[model]
        cdf = np.maximum.accumulate(np.minimum(raw["any"][model][:, None], p[:, cut : cut + 8]), 1)
        mass = np.diff(cdf, axis=1, prepend=0)
        prob = known[name]
        if key == "backwards":
            prob = prob[:, ::-1]
        before = mass * prob * (1 - known["ties"])
        after = mass * (1 - prob) * (1 - known["ties"])
        vals = dict(
            before=before,
            after=after,
            alive=before * known["alive"],
            then=before * (1 - known["alive"]),
            live_late=before[:, 4:],
            lost_late=after[:, 4:],
        )
        for task, value in vals.items():
            raw[task][key] = value.sum(1)
    assert np.allclose(raw["before"]["gate"], raw["then"]["gate"] + raw["alive"]["gate"])


def context(z, roles):
    r, v, j, _, extra, _ = roles
    body = z["x"][:, 0]
    ours = v // 5
    team = np.arange(10)[None, :] // 5 == ours[:, None]
    live = z["live"]
    hp = body[:, :, 5] / 100

    def split(w):
        x = (live * team * w).sum(1)
        y = (live * ~team * w).sum(1)
        return x, y

    a, b = split(1)
    diff = a - b
    h, k = split(hp)
    equip, other = split(body[:, :, 7] / 4500)
    t = z["sec"] / 100
    x = np.column_stack(
        [
            a,
            b,
            ours,
            h - a,
            k - b,
            hp[r, v],
            hp[r, j],
            diff * np.abs(diff),
            diff * ours,
            equip,
            other,
            extra[:, 0],
            t,
            t * ours,
            body[r, v, 7] / 4500,
            body[r, j, 7] / 4500,
        ]
    )
    return x


def price_inputs(n):
    ids = np.tile(np.arange(10), n)
    a = ids % 2
    status = ids // 2
    d = status >= 2
    h = np.isin(status, [1, 3, 4])
    return np.column_stack([d, a, d * a, h, h * d, h * a, status == 4, (status == 4) * a]).astype(float)


def logistic(x, y, penalty=32):
    vector = np.zeros(x.shape[1])
    eye = np.diag(np.r_[0, np.full(len(vector) - 1, penalty)])
    for _ in range(12):
        p = expit(x @ vector)
        hess = x.T @ ((p * (1 - p))[:, None] * x) + eye
        step = np.linalg.solve(hess, x.T @ (y - p) - eye @ vector)
        vector += step
        if np.abs(step).max() < 1e-8:
            break
    return vector


def joint(bank, raw, key, linked):
    # Reconcile binary death marginals and class estimates. Allocate each
    # victim and attacker cell to mutually exclusive hit positions.
    a = raw["source"][key]
    d = raw["death"][key]
    p = bank[key][:, -10:].reshape(-1, 5, 2)
    both = p[:, 2:, 1].sum(1).clip(np.maximum(0, d + a - 1), np.minimum(d, a)) if linked else d * a
    live_a = np.column_stack([1 - d - a + both, a - both])
    dead_a = np.column_stack([d - both, both])
    w = p.copy()
    for take, mass in [(slice(None, 2), live_a), (slice(2, None), dead_a)]:
        q = w[:, take]
        q *= mass[:, None, :] / q.sum(1, keepdims=True)
    assert np.allclose(w.sum((1, 2)), 1) and w.min() > -1e-7
    return w.reshape(-1, 10)


def align(weights, raw, key, model):
    # Hold victim and attacker death cell probabilities fixed, and change
    # only the allocation of allied hits within each victim death group.
    w = weights.reshape(-1, 5, 2).copy()
    for take in [slice(0, 2), slice(2, 5)]:
        old = w[:, take]
        pair = old.sum(1)
        mass = pair.sum(1)
        if take.start == 0:
            alive = np.minimum(mass, raw["alive"][key])
            target = np.column_stack([mass - alive, alive])
        else:
            late = raw["after"][key]
            first = np.maximum(0, raw["any"][model] - late - raw["alive"][key])
            factor = np.minimum(1, mass / np.maximum(first + late, 1e-9))
            target = np.column_stack([mass - (first + late) * factor, first * factor, late * factor])
        prob = old[:, :, 1] / old.sum(2).clip(1e-12)
        new = target * prob
        proposed = new.sum(1)
        delta = pair[:, 1] - proposed
        remain = np.where(delta[:, None] >= 0, target - new, new)
        revised = new + delta[:, None] * remain / remain.sum(1, keepdims=True).clip(1e-12)
        old[:, :, 0] = target - revised
        old[:, :, 1] = revised
        assert old.min() > -1e-7
        np.testing.assert_allclose(old.sum(1), pair, atol=1e-8)
    return w.reshape(-1, 10)


def prices(cv, z, roles, y, idx, raw, bank):
    base = context(z, roles)
    status = price_inputs(1)
    cases = status[idx]
    win = y["win"].astype(float)
    n = len(win)
    variants = {
        "risk": joint(bank, raw, "risk", True),
        "trace": joint(bank, raw, "trace", True),
        "static": joint(bank, raw, "risk_static", True),
        "wrong": joint(bank, raw, "risk_wrong", True),
        "independent": joint(bank, raw, "risk", False),
    }
    for tag, base_name in (("gate", "trace"), ("no_time", "trace"), ("wrong_gate", "wrong"), ("gate_risk", "risk")):
        variants[tag] = align(variants["risk"], raw, tag, base_name)
    models = {}
    for train, test in zip(*cv, strict=True):
        if not test.any():
            continue
        for tag, k in [("live", 0), ("victim", 1), ("deaths", 3), ("hit", 6), ("order", 8)]:
            block = np.column_stack([base, cases[:, :k]])
            mu = block[train].mean(0)
            std = block[train].std(0).clip(0.2)
            train_x = np.column_stack([np.ones(train.sum()), (block[train] - mu) / std])
            coeff = logistic(train_x, win[train])
            beta = coeff[1:] / std
            score = coeff[0] - mu @ beta + base[test] @ beta[: base.shape[1]]
            conditional = expit(score[:, None] + (status[:, :k] @ beta[base.shape[1] :])[None])
            for key, w in variants.items():
                if tag == "deaths" and key in ("gate", "no_time", "wrong_gate", "gate_risk"):
                    continue
                if tag not in ("order", "deaths") and key != "risk":
                    continue
                name = tag if key == "risk" else tag + "_" + key
                if name not in models:
                    models[name] = np.zeros(n)
                models[name][test] = (conditional * w[test]).sum(1)
    for w in models.values():
        assert (w > 0).all()
    return models


def observations(rows, z, frame, y, o, masks):
    h = o["helper"]
    d = o["victim"]
    for tag, m in [
        ("all", masks["all"]),
        ("first", np.isin(np.arange(len(h)), np.unique(z["r"], return_index=True)[1])),
        ("freshpath", masks["latepath"]),
        ("active", masks["active"]),
        ("equal", masks["equal"]),
    ]:
        tie = (h == d) & y["any"]
        for stage, s in [("all", m), ("early", m & (h < 32)), ("late", m & y["timely"])]:
            for task, w in [
                ("any", y["any"]),
                ("before", y["before"]),
                ("after", y["after"]),
                ("tie", tie),
                ("alive", y["alive"]),
                ("then", y["then"]),
                ("quiet_alive", ~y["any"] & ~y["death"]),
                ("quiet_lost", ~y["any"] & y["death"]),
            ]:
                a = s & w
                if not a.any():
                    continue
                n = a.sum()
                vals = [y["win"], y["death"], y["source"], y["trade"], o["finish"] <= 128]
                q = np.column_stack(vals)[a]
                ci = c.intervals(frame.iloc[a], np.ones(n), q[:, :1]) if n > 20 else None
                rows.append(
                    dict(
                        split="observed",
                        scope=tag,
                        task=task,
                        model=stage,
                        n=n,
                        rounds=len(np.unique(z["r"][a])),
                        win=q[:, 0].mean(),
                        death=q[:, 1].mean(),
                        dead_attacker=q[:, 2].mean(),
                        trade=q[:, 3].mean(),
                        finish=q[:, 4].mean(),
                        hit_tick=np.median(h[a]) if w[y["any"]].any() else None,
                        gap=np.median(np.abs(h[a] - d[a])) if (d[a] <= 128).all() and (h[a] <= 128).all() else None,
                        series_low=ci["series_low"][0] if ci else None,
                        series_high=ci["series_high"][0] if ci else None,
                    )
                )


def calls(rows, z, frame, y, o, raw):
    first = np.unique(z["r"], return_index=True)[1]
    h = o["helper"]
    for task in ("before", "after", "live_late", "lost_late", "alive", "any"):
        for key in ("trace", "risk", "gate") if task != "any" else ("trace",):
            p = raw[task][key]
            for cut in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.6, 0.7):
                take = np.flatnonzero(p >= cut)
                ix = take[np.unique(z["r"][take], return_index=True)[1]]
                if len(ix) < 20:
                    continue
                hit = y[task][ix]
                positive = ix[hit]
                early = h[positive]
                band = c.intervals(frame.iloc[ix], np.ones(len(ix)), hit[:, None])
                rows.append(
                    dict(
                        split="strict",
                        scope="alert",
                        task=task,
                        model=key,
                        cut=cut,
                        n=len(ix),
                        rounds=len(first),
                        positive=len(positive),
                        miss=(~hit).sum(),
                        before=y["before"][ix].sum(),
                        after=y["after"][ix].sum(),
                        alive=y["alive"][ix].sum(),
                        any_hit=y["any"][ix].sum(),
                        silent=(~y["any"][ix]).sum(),
                        observed=hit.mean(),
                        forecast=p[ix].mean(),
                        lead=np.median(early) / 64 if len(early) else None,
                        q25=np.quantile(early, 0.25) / 64 if len(early) else None,
                        series_low=band["series_low"][0],
                        series_high=band["series_high"][0],
                        series_n=band["series_n"][0],
                    )
                )
            for b in range(6):
                m = np.digitize(p, [0.05, 0.1, 0.2, 0.3, 0.5]) == b
                if m.sum() < 10:
                    continue
                rows.append(
                    dict(
                        split="strict",
                        scope="calibration",
                        task=task,
                        model=key,
                        cut=b,
                        n=m.sum(),
                        forecast=p[m].mean(),
                        observed=y[task][m].mean(),
                        positive=y[task][m].sum(),
                    )
                )


def replay(z, frame, roles, y, o, raw, mask):
    r, v, j, _, _, _ = roles
    for name, signal in (
        ("before", "alive"),
        ("after", "after"),
        ("before", "then"),
        ("after", "before"),
        ("before", "quiet"),
    ):
        for key in ("all", "latepath"):
            p = raw[name]["gate"]
            take = mask[key] & (y[signal] if signal != "quiet" else ~y["any"])
            if not take.any():
                continue
            i = np.flatnonzero(take)[p[take].argmax()]
            row = frame.iloc[i]
            print(
                "case",
                key,
                name,
                signal,
                row.pair,
                row["map"],
                row["round"],
                z["tick"][i],
                "source",
                j[i],
                "victim",
                v[i],
                "helper",
                o["h"][i].argmin() if y["any"][i] else -1,
                "before/after",
                round(raw["before"]["gate"][i], 4),
                round(raw["after"]["gate"][i], 4),
                "delay",
                o["helper"][i],
                "death",
                o["victim"][i],
                "finish",
                o["finish"][i],
                "win",
                round(raw["win"]["order"][i], 4),
                y["win"][i],
            )


def score(rows, s, z, frame, y, raw, mask):
    for task, response in y.items():
        model = raw[task]
        if "gate" in model:
            c.assess(rows, z, frame, s, task, response, model, ["gate"])
        elif task == "win":
            c.assess(rows, z, frame, s, task, response, model, ["order_gate", "deaths", "order"])
        else:
            c.assess(rows, z, frame, s, task, response, model, ["risk"])
    small = (
        "gate",
        "trace",
        "risk",
        "select",
        "wrong_gate",
        "static_gate",
        "no_time",
        "other_victim",
        "other_delay",
        "other_source",
    )
    order = np.column_stack([y["before"], y["after"], ~(y["before"] | y["after"])])
    pred = {}
    for k in small:
        x = np.column_stack([raw["before"][k], raw["after"][k]])
        x /= np.maximum(1, x.sum(1, keepdims=True))
        pred[k] = np.column_stack([x, 1 - x.sum(1)])
    c.assess(rows, z, frame, s, "order", order, pred, ["gate"])
    for name in ("active", "weak", "equal", "noray", "latepath", "multiple"):
        if s != "strict":
            continue
        m = mask[name]
        for task in ("before", "after", "alive", "win"):
            models = small if task != "win" else ("order_gate", "deaths", "live", "order", "victim", "risk")
            local = {k: raw[task][k][m] for k in models}
            c.assess(rows, dict(r=z["r"][m]), frame.iloc[m], s, task + "_" + name, y[task][m], local, [models[0]])


def main(full=False):
    start = time.monotonic()
    d, z, frame, roles, x, cols, mask, targets, outcome, f, flags = fetch()
    y, mat, idx = goals(targets, outcome, f)
    print("events", {k: int(a.sum()) for k, a in y.items()})
    print("inputs", x.shape, round(time.monotonic() - start, 1))
    rows = []
    observations(rows, z, frame, y, outcome, mask)
    for s, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        bank = ar.fit(x, cols, mat, cv, roles[0])
        raw = compose(bank, y)
        branches(cv, x, cols, bank, y, outcome, raw)
        raw["win"].update(prices(cv, z, roles, y, idx, raw, bank))
        print(s, round(time.monotonic() - start, 1))
        score(rows, s, z, frame, y, raw, mask)
        if s == "strict":
            calls(rows, z, frame, y, outcome, raw)
            replay(z, frame, roles, y, outcome, raw, mask)
            for task, t in y.items():
                print(task, {k: round(float(np.mean((p - t) ** 2)), 6) for k, p in raw[task].items()})
        if not full:
            break
    if rows:
        pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    main(True)
