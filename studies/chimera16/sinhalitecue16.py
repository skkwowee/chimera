"""Sinhalite. At an inventory-confirmed C4 death can one T trade and another retrieve to plant?

Only development demos and only live gun killers after a preplant carrier
death with another T alive, with no simultaneous pickup. Tick zero includes
all events that tick. Predict prompt trade against that gun killer (1..128
ticks), first verified T pickup (1..320 ticks), and that pickup followed by
the same player's plant within 15 s of the drop. No ordering imposed between a trade
and a pickup. No future position, pickup or round duration in the features.
Multiple drops allowed. The secondary team plant target allows any planter.

A distinct +128 landmark includes only unfinished preplant rounds with
both sides still alive. Compare on that same active risk set. Roster uses
two seconds of accumulated HP damage and deaths. Status adds whether the
first recovery or the carrier trade has happened by +128, including their
interaction. Updated names use only the first disclosed pickup, giving
zero delivery mass to someone already dead. That gain includes observation
of one part of the trajectory. The no-pickup subset guards against this.
All secondary comparisons are exploratory, based on overlapping refits.

Lines augments counts, health, gun readiness, route and clock with aim and
estimated open lines. Roles links specific T players to the carrier's killer.
Still removes motion, stale shifts yaw and closing to an earlier half second
retaining current distance and lines, enemy rotates the killer among living
CTs and peer rotates T trading stance among eligible Ts. Reversing closing
speed is a weak control as a fitted linear term can change sign. Models are
ridge logistic or a single Newton extension and conditional name logits,
scored per death with a 10,000-draw whole-series bootstrap on fixed held
predictions. Strict holds out map, event and both teams. A positive gain is
reference Brier minus candidate Brier. Names use a six-class sum including
no occurrence. Row indices refer to the first sampled pause of the round,
not direct poses. Replay examples are descriptive and selected by outcome.

The alert time precedes the plant, not necessarily the first pickup.
For named delivery calls pending counts undisclosed first pickups at the
forecast clock, pending_hits the successes among these, and advance the
subset with at least a full second to both pickup and eventual plant.

The tactical question is whether the T rushing the drop has an ally able to
answer the killer. Compare against raw roster, health, timing and distance,
then a current geometry and locomotion control, reassign roles, shift time,
and compare dedicated vs shared assignments. These are spectator estimates.
Turning or trading effects are associations subject to opportunity bias.
"""

import numpy as np
import pandas as pd
from danburitecue16 import choice, normalize, rotate
from history16 import DEST, OUT, development, load_forecasts
from islegrid16 import SPLITS
from sugilitecue16 import forecast
from tidetail16 import intervals
from volleyfirst16 import folds


def sample():
    d = development()[0]
    with np.load(OUT / "recovergrid-local.npz") as f:
        z = {k: f[k] for k in ("r", "tick", "clock", "who", "wait", "picker", "x", "confirmed", "remaining")}
    with np.load(OUT / "recoverfield-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update({k: f[k] for k in ("live", "line", "route", "wall", "smoke", "angle", "site", "poses", "marker")})
    r = z["r"]
    m = len(r)
    log = np.load(OUT / "popfire-local.npz")["events"]
    assert np.all(np.diff(log[:, 0]) >= 0)
    killer = np.full(m, -1)
    trader = np.full(m, -1)
    trade_at = np.full(m, -1)
    firing = np.zeros((m, 10))
    alive = np.repeat(z["live"][:, None, :], 2, axis=1)
    hp = np.repeat(z["x"][:, 3, None, :, 5], 2, axis=1)
    for k, (a, b) in enumerate(zip(*np.searchsorted(log[:, 0], [r, r + 1]), strict=True)):
        _, stamp, i, j, gun, kind, _ = log[a:b].T
        lag = stamp - z["tick"][k]
        kill = (gun == 1) & (kind == 1)
        dead = kill & (i >= 5) & (j == z["who"][k]) & (lag == 0)
        if dead.sum() != 1:
            continue
        for u, clock in enumerate((32, 128)):
            seen = (lag > 0) & (lag <= clock) & (j >= 0)
            down = seen & (kind == 1)
            hurt = seen & (kind == 0)
            alive[k, u, j[down]] = False
            np.subtract.at(hp[k, u], j[hurt], log[a:b, 6][hurt])
            hp[k, u] = np.maximum(0, hp[k, u]) * alive[k, u]
        killer[k] = i[dead][0]
        hit = kill & (j == killer[k]) & (i >= 0) & (i < 5) & (lag > 0) & (lag <= 128)
        if hit.any():
            assert hit.sum() == 1
            trader[k] = i[hit][0]
            trade_at[k] = lag[hit][0]
        shot = (kind == 2) & (gun == 1) & (lag <= 0) & (lag > -32)
        np.maximum.at(firing[k], i[shot], np.exp(lag[shot] / 16))
    f = d.iloc[r]
    plant = np.full(m, np.inf)
    for (series, demo), ix in f.groupby(["series", "demo"]).indices.items():
        times = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        plant[ix] = times[f["round"].to_numpy()[ix] - 1, 0] - 64 * z["clock"][ix]
    assert (plant[np.isfinite(plant)] > 0).all()
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    representative = np.full(g.max() + 1, len(d))
    np.minimum.at(representative, g, np.arange(len(d)))
    np.testing.assert_array_equal(representative[g[r]], r)
    obj = np.load(OUT / "objective-labels-local.npy")[:, :, 0]
    rr, slot = np.where(obj > 0)
    planter = np.full(g.max() + 1, -1)
    planter[g[rr]] = slot
    when = np.full(g.max() + 1, np.nan)
    when[g[rr]] = 64 * d.seconds.to_numpy()[rr] + obj[rr, slot]
    expected = when[g[r]] - 64 * z["clock"]
    good = np.isfinite(expected)
    np.testing.assert_array_equal(plant[good], expected[good])
    plant[~np.isfinite(plant)] = np.inf
    # Mark only the prior supported clocks from Danburite. Their outcomes
    # are never used to select candidates or construct forecasts.
    with np.load(OUT / "oakgrid-local.npz") as q:
        close = q["live"] & (q["near"] <= 650)
        carrier = q["carrier"]
        subset = (carrier & close).any(1) & (close[:, :5].sum(1) >= 2) & q["live"][:, 5:].any(1)
        prior = q["r"][subset]
        hand = carrier[subset].argmax(1)
    with np.load(OUT / "estuarygrid-local.npz") as q:
        np.testing.assert_array_equal(q["row"][subset], prior)
        stamp = q["tick"][subset]
    scope = np.zeros(m, bool)
    for k in range(m):
        lag = z["tick"][k] - stamp
        scope[k] = ((g[prior] == g[r[k]]) & (hand == z["who"][k]) & (lag > 0) & (lag <= 320)).any()
    z.update(
        alive=alive,
        hp=hp,
        killer=killer,
        trade_at=trade_at,
        trader=trader,
        plant=plant,
        planter=planter[g[r]],
        supported=scope,
        firing=firing,
    )
    use = (killer >= 5) & z["live"][np.arange(m), killer]
    z = {k: v[use] for k, v in z.items()}
    return d, z


def targets(d, z):
    got = (z["wait"] > 0) & (z["wait"] <= 320)
    trade = z["trade_at"] > 0
    plant = z["plant"] <= 960
    assert z["confirmed"][got].all() and (z["wait"][got] < z["plant"][got]).all()
    assert (z["planter"][plant] >= 0).all()
    finish = got & plant & (z["planter"] == z["picker"])
    return dict(
        trade=trade,
        recover=got,
        deliver=finish,
        both=got & trade,
        convert=trade & finish,
        plant=plant,
        win=d.win.to_numpy()[z["r"]].astype(bool),
    )


def stack(*a):
    return np.stack(np.broadcast_arrays(*a), -1).astype(float)


def features(z):
    x = z["x"]
    n = len(x)
    live = z["live"]
    row = np.arange(n)
    t = live[:, :5]
    ct = live[:, 5:]
    cur = x[:, -1]
    hp = cur[:, :, 5] / 100
    gear = cur[:, :, 7] / 5000
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0)
    carrier = z["who"]
    killer = z["killer"]
    d = z["line"][:, -1]
    route = z["route"][:, -1]
    near = np.exp(-route / 375)
    shot = z["firing"]
    clear = z["wall"] & ~z["smoke"]
    to_drop = clear[row, :, carrier]
    angle = z["angle"]
    drop_aim = np.exp(-angle[row, :, carrier] / 18)
    site = z["site"]
    seconds = 115 - z["clock"]

    def both(v):
        return (v * live).reshape(n, 2, 5).sum(2)

    tdist = np.where(t, route[:, :5], np.inf).min(1)
    cdist = np.where(ct, route[:, 5:], np.inf).min(1)
    raw = np.c_[
        seconds,
        seconds.clip(0, 24),
        both(live),
        both(hp),
        both(gear),
        both(ready),
        site.clip(max=1350),
        np.exp(-site / 400),
        np.minimum(13, (tdist + site) / 210 + 3.2),
        np.clip(seconds - (tdist + site) / 210 - 3.2, -5, 10),
        tdist.clip(max=1400),
        cdist.clip(max=1400),
        np.exp(-tdist / 180),
        np.exp(-cdist / 240),
        both(near),
        both(route <= 400),
        np.clip((cdist - tdist) / 200, -3, 3),
        hp[row, killer],
        gear[row, killer],
        ready[row, killer],
        near[row, killer],
    ]
    # Current geometry estimates do not identify the assailant to teammates.
    seen = clear[:, :5, 5:] & ct[:, None, :]
    answer = seen * np.exp(-angle[:, :5, 5:] / 15) * ready[:, :5, None]
    danger = (
        clear[:, 5:, :5].transpose(0, 2, 1)
        * np.exp(-angle[:, 5:, :5].transpose(0, 2, 1) / 15)
        * (ct & ready[:, 5:])[:, None, :]
    )
    exposure = danger.max(2)
    response = answer.max(2)
    lines = np.c_[
        both(shot),
        both(to_drop),
        both(to_drop * drop_aim),
        both(near * drop_aim),
        (exposure * t).max(1),
        (response * t).max(1),
        (exposure * t).sum(1),
        (response * t).sum(1),
        (exposure * t * near[:, :5]).max(1),
        (response * t * near[:, :5]).max(1),
    ]
    simple = stack(
        np.log1p(route[:, :5] / 80),
        near[:, :5],
        np.exp(-d[:, :5] / 100),
        hp[:, :5],
        ready[:, :5],
        gear[:, :5],
        to_drop[:, :5],
        drop_aim[:, :5],
        response,
        exposure,
        shot[:, :5],
    )

    # Independently shift kinematics by half a second, retaining current
    # health, LOS and distances, or assign another live role's action.
    def link(mode):
        k = killer if mode != "enemy" else rotate(ct)[row, killer - 5] + 5
        curid, oldid = (1, 0) if mode == "stale" else (3, 1)
        speed = ((z["line"][:, oldid] - z["line"][:, curid]) / 105).clip(-1, 1)
        gap = z["poses"][row, :, k, None] - z["poses"]
        length = np.linalg.norm(gap, axis=-1)
        close = ((length[:, oldid] - length[:, curid]) / 105).clip(-1, 1)
        yaw = np.deg2rad(x[:, curid, :, 3])
        facing = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
        to_enemy = gap[:, curid, :5, :2]
        aligned = np.sum(facing[:, :5] * to_enemy, axis=2) / np.maximum(1, np.linalg.norm(to_enemy, axis=2))
        potential = np.exp(7 * (aligned - 1))
        open_ = clear[row, :5, k]
        forced = clear[row, k, :5] * np.exp(-angle[row, k, :5] / 15) * ready[row, k, None]
        access = np.exp(-length[:, 3, :5] / 800)
        # Only use motion measured since -32 in the primary. No future rally.
        if mode == "reverse":
            speed = -speed
            close = -close
        elif mode == "still":
            speed = np.zeros_like(speed)
            close = np.zeros_like(close)
        advance = speed[:, :5]
        run = near[:, :5] * np.exp(advance / 3) * t
        threat = open_ * potential * ready[:, :5]
        reply = (threat + 0.25 * access * potential) * t
        key = stack(open_, potential, threat, forced, access, close[:, :5], shot[:, :5] * threat, reply)
        if mode == "peer":
            key = key[row[:, None], rotate(t)]
        op, aim, threat, forced, access, closing, firing, reply = key.transpose(2, 0, 1)
        # Maximum reachable reply by another live T, explicitly excluding
        # the runner. Its competitor uses that same T for both actions.
        assist = np.max(np.where(np.eye(5, dtype=bool), 0, reply[:, None, :] * t[:, None, :]), axis=2)
        self_cover = run * reply
        ally_cover = run * assist
        named = np.concatenate(
            [simple, key, stack(advance, run, self_cover, ally_cover, assist, advance * near[:, :5])], axis=2
        )
        design = np.c_[
            lines,
            (advance * near[:, :5] * t).sum(1),
            run.max(1),
            both(speed * to_drop),
            (threat * t).max(1),
            (threat * t).sum(1),
            (aim * t).max(1),
            (op * t).sum(1),
            (forced * t).max(1),
            (access * t).max(1),
            (closing * access * t).sum(1),
            (firing * t).max(1),
            self_cover.max(1),
            ally_cover.max(1),
            (run * forced).max(1),
            (run * (1 - exposure)).max(1),
        ]
        return design, named

    forms = {"lines": lines}
    pair = {"lines": simple}
    for key in ("still", "stale", "reverse", "peer", "enemy", "roles"):
        design, pair[key] = link(key)
        forms[key] = (
            np.delete(design, np.r_[lines.shape[1], lines.shape[1] + 2, lines.shape[1] + 3, lines.shape[1] + 10], 1)
            if key == "still"
            else design
        )
    return raw, forms, pair


def naming(pair, z, which, event, cv):
    live = z["live"][:, :5]
    idx = np.where(live)
    obs = idx[0]
    answer = ((idx[1] == z[which][obs]) & event[obs]).astype(float)
    starts = np.flatnonzero(np.r_[True, np.diff(obs) != 0])
    np.testing.assert_array_equal(np.add.reduceat(answer, starts), event)
    out = {}
    for key, v in pair.items():
        flat = v[idx]
        score = np.zeros(len(flat))
        for tr, te in zip(*cv, strict=True):
            a = (event & tr)[obs]
            beta = choice(flat[a], answer[a], obs[a])
            score[te[obs]] = flat[te[obs]] @ beta
        prob = np.zeros_like(live, dtype=float)
        prob[idx] = normalize(score, starts)[0]
        out[key] = prob
    return out


def chain(base, forms, cv, y, p):
    # At inference integrate all unknown trade branches. Shared controls
    # for trade/no trade learn their own intercepts but common slopes.
    cases = y["trade"]

    def branch(response, condition):
        v = np.c_[base, forms["roles"]]
        x = np.c_[v, cases]
        a, b = cv
        # Duplicate each held clock once for each possible trade. No
        # training case, or inferred outcome, duplicated into a test fold.
        n = len(x)
        from scipy.special import expit
        from sugilitecue16 import logistic

        result = np.full((n, 2), np.nan)
        for train, test in zip(a, b, strict=True):
            ix = train & condition
            tr = x[ix]
            mean, sd = tr.mean(0), tr.std(0).clip(min=0.025)

            def matrix(u, mean=mean, sd=sd):
                return np.c_[np.ones(len(u)), np.clip((u - mean) / sd, -5, 5)]

            fit = logistic(matrix(tr), response[ix].astype(float), penalty=100.0)
            for flag in (0, 1):
                tmp = x[test].copy()
                tmp[:, -1] = flag
                result[test, flag] = expit(matrix(tmp) @ fit)
        return result

    pt = p["trade"]["roles"]
    pick = branch(y["recover"], np.ones(len(pt), bool))
    plant = branch(y["deliver"], y["recover"])
    joint = plant * pick
    weight = np.c_[1 - pt, pt]
    p["both"]["independent"] = p["recover"]["roles"] * pt
    p["both"]["chain"] = pick[:, 1] * pt
    p["convert"]["independent"] = p["deliver"]["roles"] * pt
    p["convert"]["chain"] = joint[:, 1] * pt
    p["recover"]["chain"] = (weight * pick).sum(1)
    p["deliver"]["chain"] = (weight * joint).sum(1)
    # Training-only pickup conditional, without the intermediate trade.
    _, q = forecast(base, {"roles": forms["roles"]}, {"deliver": y["deliver"]}, (cv[0] & y["recover"], cv[1]))
    p["deliver"]["via_pickup"] = p["recover"]["roles"] * q["deliver"]["roles"]


def fit(d, z, split, n, y, prep):
    base, forms, pair = prep
    mask, groups = folds(d, z["r"], n, split)
    cv = tuple(np.stack(q) for q in zip(*groups, strict=True))
    seen, p = forecast(base, forms, y, cv)
    np.testing.assert_array_equal(mask, seen)
    chain(base, forms, cv, y, p)
    named = {}
    for who, label in (("trader", "trade"), ("picker", "recover")):
        rank = naming(pair, z, who, y[label], cv)
        named[label] = {key: p[label][key][:, None] * v for key, v in rank.items()}
        if who == "picker":
            named["deliver"] = {key: p["deliver"][key][:, None] * v for key, v in rank.items()}
            named["deliver"]["chain"] = p["deliver"]["chain"][:, None] * rank["roles"]
    return mask, p, named


def update(z, base, forms, y, cv):
    # Second landmark at +128. Fit and compare every variant only within
    # this landmark's risk set. This is not a forecast at the initial death.
    n = len(base)
    row = np.arange(n)
    fresh = z["alive"][:, 1]
    active = (z["remaining"] > 128) & (z["plant"] > 128) & fresh[:, :5].any(1) & fresh[:, 5:].any(1)
    controls = np.c_[base, forms["roles"]]

    def counts(x):
        return x.reshape(n, 2, 5).sum(2)

    def info(j):
        a = z["alive"][:, j]
        gone = z["live"] & ~a
        old = z["x"][:, 3, :, 5]
        loss = (old - z["hp"][:, j]) / 100
        pressure = np.exp(-z["route"][:, -1] / 300)
        return np.c_[
            counts(gone),
            counts(loss),
            counts(gone * pressure),
            counts(a * pressure),
            (pressure[:, :5] * a[:, :5]).max(1),
            (pressure[:, 5:] * a[:, 5:]).max(1),
        ]

    def stage(clock):
        pick = (z["wait"] > 0) & (z["wait"] <= clock)
        answer = (z["trade_at"] > 0) & (z["trade_at"] <= clock)
        return np.c_[pick, answer, pick * answer]

    def role(wrong):
        ok = np.c_[z["wait"], z["trade_at"]]
        known = (ok > 0) & (ok <= 128)
        target = np.c_[z["picker"], z["trader"]].clip(min=0)
        if wrong:
            target = rotate(z["live"][:, :5])[row[:, None], target]
        present = fresh[row[:, None], target]
        hp = z["hp"][row[:, None], 1, target] / 100
        gap = np.exp(-z["route"][row[:, None], -1, target] / 300)
        return np.c_[known * present, known * hp, known * gap, known.all(1) & (target[:, 0] == target[:, 1])]

    early = info(0)
    later = info(1)
    status = stage(128)
    cut = np.c_[later, status]
    cues = {
        "early": np.c_[early, stage(32)],
        "roster": later,
        "kill": np.c_[later, status[:, 1]],
        "picked": np.c_[later, status[:, 0]],
        "old": np.c_[later, stage(32)],
        "status": cut,
        "peer": np.c_[cut, role(True)],
        "actual": np.c_[cut, role(False)],
    }
    return forecast(controls, cues, {k: y[k] for k in ["plant", "deliver", "win"]}, (cv[0] & active, cv[1] & active))


def summarize(rows, s, scope, frame, mask, label, actual, probs, comparisons):
    target = actual[mask]

    def error(v):
        p = v[mask]
        if p.ndim == 1:
            return (p - target) ** 2
        # Five candidate slots and explicit no-event, unhalved Brier.
        return ((p - target) ** 2).sum(1) + (p.sum(1) - target.sum(1)) ** 2

    err = {k: error(v) for k, v in probs.items()}
    change = np.column_stack([err[base] - err[name] for base, name in comparisons])
    size = mask.sum()
    ci = intervals(frame.iloc[mask], np.ones(size) / size, change)
    for j, (base, name) in enumerate(comparisons):
        q = probs[name][mask]
        top = np.nan
        if q.ndim == 2:
            top = int(target[np.arange(len(q)), q.argmax(1)].sum())
        rows.append(
            dict(
                split=s,
                scope=scope,
                target=label,
                base=base,
                model=name,
                n=size,
                count=int(target.sum()),
                rate=target.sum() / size,
                p=q.sum() / size,
                top=top,
                brier=err[name].mean(),
                reference=err[base].mean(),
                gain=change[:, j].mean(),
                series=ci["series_n"][j],
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
                omit=ci["series_omit_min"][j],
            )
        )


def breakdown(rows, z, y):
    # Retrospective only. The same role can trade then pick, or pick then trade.
    trade = y["trade"]
    both = y["both"]
    got = y["recover"]
    same = both & (z["picker"] == z["trader"])
    before = both & (z["trade_at"] < z["wait"])
    for scope, use in [("total", trade | ~trade), ("support", z["supported"])]:
        for target, m in [
            ("all", use),
            ("trade", trade),
            ("untraded", ~trade),
            ("recover", got),
            ("trade_recover", both),
            ("untraded_recover", got & ~trade),
            ("trader_picks", same),
            ("other_picks", both & ~same),
            ("trade_first", before),
            ("pickup_first", both & (z["trade_at"] > z["wait"])),
            ("tied", both & (z["trade_at"] == z["wait"])),
            ("trade_first_same", before & same),
        ]:
            k = m & use
            if not k.any():
                continue
            counts = {name: int(value[k].sum()) for name, value in y.items()}
            rows.append(dict(split="all", scope=scope, target=target, n=k.sum(), **counts))


def revise_names(rows, s, frame, mask, z, y, named, p2):
    # Keep the original pickup role probabilities until identification.
    # All conditioning uses only status at the second landmark.
    prior = named["deliver"]["roles"]

    def norm(v):
        return v / np.maximum(v.sum(1, keepdims=True), 1e-12)

    alive = z["alive"][:, 1, :5]
    rank = norm(prior * alive)
    known = (z["wait"] > 0) & (z["wait"] <= 128)
    early = known & (z["wait"] <= 32)
    actual = np.arange(5) == z["picker"][:, None]
    truth = y["deliver"][:, None] & actual
    role = np.where(known[:, None], actual & alive, rank)
    assert not (truth[mask] & ~alive[mask]).any()
    value = p2["deliver"]
    q = dict(
        refit=value["raw"][:, None] * norm(prior),
        roster=value["roster"][:, None] * rank,
        status=value["status"][:, None] * rank,
        partial=value["status"][:, None] * np.where(early[:, None], actual & alive, rank),
        observed=value["status"][:, None] * role,
        links=value["actual"][:, None] * role,
    )
    pairs = [
        ("refit", "observed"),
        ("roster", "observed"),
        ("status", "observed"),
        ("partial", "observed"),
        ("observed", "links"),
    ]
    summarize(rows, s, "revised", frame, mask, "deliver", truth, q, pairs)
    for scope, flag in (("no_pickup", ~known), ("known_pickup", known)):
        summarize(
            rows, s, scope, frame, mask & flag, "deliver", truth, q, [("roster", "observed"), ("observed", "links")]
        )
    if s == "strict":
        # Check whether any gains extend to the upcoming plant itself.
        for scope, flag in (("unclaimed", ~known), ("claimed", known)):
            summarize(
                rows,
                s,
                scope,
                frame,
                mask & flag,
                "plant",
                y["plant"],
                p2["plant"],
                [("roster", "status"), ("kill", "status")],
            )
    return q["observed"]


def alert(rows, frame, z, y, p, named, update_mask, p2, revised):
    def show(k, key, q):
        a = frame.iloc[k]
        print(
            key,
            a["demo"],
            "round",
            a["round"],
            "row",
            z["r"][k],
            "tick",
            z["tick"][k],
            "T",
            z["who"][k] + 1,
            "CT",
            z["killer"][k] - 4,
            "forecast",
            round(q[k], 3),
            "call",
            1 + named["trade"]["roles"][k].argmax(),
            1 + named["deliver"]["chain"][k].argmax(),
            "trade",
            z["trader"][k] + 1,
            z["trade_at"][k],
            "pickup",
            z["picker"][k] + 1,
            z["wait"][k],
            "plant",
            z["planter"][k] + 1,
            z["plant"][k],
            "T win",
            a["win"],
            "supported",
            z["supported"][k],
            "post",
            1 + revised[k].argmax(),
            round(revised[k].max(), 3),
        )

    # Only the earliest qualifying death per round, independent for each
    # rule. No future lead-time requirement to issue a call.
    labelsets = [
        ("pickup", "recover", "roles", 0.4),
        ("avenger", "trade", "roles", 0.35),
        ("carrier", "deliver", "chain", 0.15),
        ("delivery", "deliver", "chain", 0.20),
        ("plant", "plant", "roles", 0.25),
        ("updated", "plant", "status", 0.25),
        ("revised", "deliver", "observed", 0.2),
    ]
    for name, label, source, cut in labelsets:
        if name in ("pickup", "avenger", "carrier", "revised"):
            prob = revised if name == "revised" else named[label][source]
            q = prob.max(1)
            chosen = prob.argmax(1)
            actor = z["trader"] if label == "trade" else z["picker"]
            target = y[label] & (actor == chosen)
        else:
            q = (p2 if name == "updated" else p)[label][source]
            target = y[label]
        age = 128 if name in ("updated", "revised") else 0
        ix = np.flatnonzero((q >= cut) & (update_mask if age else True))
        ix = ix[np.lexsort((z["tick"][ix], z["r"][ix]))]
        ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
        if not len(ix):
            continue
        success = ix[target[ix]]
        lag = (z["trade_at"] if label == "trade" else z["wait"] if label == "recover" else z["plant"]) - age
        clocks = {}
        if name in ("carrier", "revised"):
            pending = (z["wait"] < 0) | (z["wait"] > age)
            advance = z["wait"][success] - age
            clocks = dict(
                pending=int(pending[ix].sum()),
                pending_hits=int(pending[success].sum()),
                advance=int((advance >= 64).sum()),
            )
        rows.append(
            dict(
                split="strict",
                scope="alert",
                target=name,
                model=source,
                n=len(ix),
                **clocks,
                p=q[ix].mean(),
                cut=cut,
                count=len(success),
                rate=len(success) / len(ix),
                miss=len(ix) - len(success),
                late=(lag[success] >= 64).sum(),
                lead=np.median(lag[success]) / 64 if len(success) else np.nan,
            )
        )
        if name in ("carrier", "avenger", "updated", "revised"):
            for hit in [True, False]:
                select = ix[target[ix] == hit]
                if len(select):
                    order = np.argsort(
                        q[select] + z["supported"][select] + y["trade"][select] * 2 + y["recover"][select]
                    )
                    for k in select[order[-2:]]:
                        show(k, name, q)


def main():
    d, z = sample()
    y = targets(d, z)
    prep = features(z)
    n = len(load_forecasts()[0])
    frame = d.iloc[z["r"]].reset_index(drop=True)
    rows = []
    breakdown(rows, z, y)
    for s in SPLITS:
        mask, p, named = fit(d, z, s, n, y, prep)
        for label, probs in p.items():
            comp = [("raw", "roles"), ("lines", "roles"), ("still", "roles"), ("enemy", "roles")]
            if s == "strict":
                comp.extend([("stale", "roles"), ("peer", "roles"), ("reverse", "roles"), ("lines", "still")])
            if "chain" in probs:
                comp.append(("roles", "chain"))
                if "independent" in probs:
                    comp.append(("independent", "chain"))
                if "via_pickup" in probs:
                    comp.append(("via_pickup", "chain"))
            summarize(rows, s, "drop", frame, mask, label, y[label], probs, comp)
            if s == "strict":
                summarize(
                    rows,
                    s,
                    "supported",
                    frame,
                    mask & z["supported"],
                    label,
                    y[label],
                    probs,
                    [("raw", "roles"), ("lines", "roles")],
                )
        for label, probs in named.items():
            who = z["trader"] if label == "trade" else z["picker"]
            truth = y[label][:, None] & (who[:, None] == np.arange(5))
            comp = [("lines", "roles"), ("still", "roles"), ("enemy", "roles")]
            if s == "strict":
                comp.extend([("stale", "roles"), ("reverse", "roles"), ("peer", "roles"), ("lines", "still")])
                if "chain" in probs:
                    comp.append(("lines", "chain"))
            summarize(rows, s, "named", frame, mask, label, truth, probs, comp)
        _, groups = folds(d, z["r"], n, s)
        cv = tuple(np.stack(q) for q in zip(*groups, strict=True))
        mask2, p2 = update(z, prep[0], prep[1], y, cv)
        for label, probs in p2.items():
            comp = [
                ("raw", "status"),
                ("roster", "status"),
                ("picked", "status"),
                ("status", "actual"),
                ("peer", "actual"),
            ]
            if s == "strict":
                comp.extend(
                    [
                        ("early", "status"),
                        ("old", "status"),
                        ("kill", "status"),
                        ("roster", "kill"),
                        ("roster", "picked"),
                    ]
                )
            summarize(rows, s, "active_2s", frame, mask2, label, y[label], probs, comp)
        revised = revise_names(rows, s, frame, mask2, z, y, named, p2)
        if s == "strict":
            alert(rows, frame, z, y, p, named, mask2, p2, revised)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "sinhalitecue.csv", index=False, float_format="%.9g")
    print(out.query("scope == 'alert'")[["target", "n", "count", "rate", "p", "late", "lead"]].to_string(index=False))
    focus = (out.split == "strict") & (
        ((out.base == "lines") & (out.model == "roles")) | ((out.model == "status") & (out.base == "roster"))
    )
    print(
        out[focus][["scope", "target", "base", "model", "n", "count", "brier", "gain", "low", "high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
