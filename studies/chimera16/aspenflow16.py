"""Aspen. Attacker possession and delivery on development preplant pauses.

Hold Oak's focus fixed for the next five seconds. This is the carrier's
nearer site by radar route, else the stronger current T concentration.
At requires a living C4 holder within 650 of the focus, still preplant.
Escort adds another T within the radius. Ahead requires more Ts than CTs
there. Handoff requires a holder at the checkpoint different from the
original, including acquisition when no T held it at the cutoff. On those
initially loose pauses call this regained. Neither a pickup followed by a
second drop nor a plant counts as possession. Secured includes plants,
delivered includes plants or At. Targets measure snapshots, not events
or intent. Four continuing pauses lack future locations. Exclude from
training and endpoint scoring but keep all 24,968 pauses in winner tests.

For the 5,199 currently unheld pauses, take the last unresolved release
position and time through the cutoff. These are spectator proxies for
access, not the resting position of the item. For 5,001 use route lengths
from the current and one-second-old poses to that point. Before-freeze
supplements use straight distance with progress set to zero. Select the
living T nearest that marker by current route as a proxy. No actual pickup
or future C4 coordinates enter the inputs.

Static includes inventory, clock, gear, current positions, team pressure
and distance to the holder or release. Ground adds access and approach
to the marker. Without removes just this extra block. Fixed zeroes approach,
shift substitutes another player's approach and line uses direct distance
while preserving the assigned proxy. Run adds site motion by the carrier
or proxy. Stale uses the previous second and peer another living T. Team
adds both teams' site progress and projections. Other uses the opposite
site, wrong cyclically reassigns movement, and past uses older movement.
Full adds projected opposing danger and alignment. Ally swaps that block.
Ridge coefficients and standardisation are fit in outer training folds
only. Estimates for different targets need not be mutually consistent.

Travel starts at Cedarblend both and applies three additive adjustments.
First subtract 0.30 times the direct full minus static T-win estimates.
When held add 0.24 p (a - p), where p estimates At via full and a is
max exp(-smoothed route / 850) for a different living T at the focus.
When unheld add 0.30 times p minus Wake's held At probability, including
the factor on both forecasts. Clip to the incumbent's fifteen-second
resolution bounds. This is an exploratory predictive adjustment. A
negative full-minus-static coefficient does not establish a harmful
effect of advancing. Travel_direct controls change the direct win shift,
Travel_role the At estimates and Drop just the unheld estimates.
Travel_wrong excludes a rotated living teammate instead of the carrier
when estimating escort access. Travel_away reverses only its site.

Clock weights each observation equally. Review balances series, rounds
and clocks. Strict excludes event, both teams and map. The refits overlap.
Positive gain favors the second listed forecast. Ten-bin ECE and paired
series bootstrap intervals apply to fixed forecasts and omit uncertainty
from fitting and searching over 500 adjustments on these development
data. No independent test or inference about what players perceived."""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from islegrid16 import SPLITS
from larchearly16 import LINK, WIN
from order16 import weights
from tarnearly16 import compare
from zephyrflow16 import calibrate


def inputs():
    z = read()
    r = z["r"]
    n = len(r)
    row = np.arange(n)
    focus = z["focus"]
    carry = z["carrier"]
    with np.load(OUT / "oakgrid-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        site = f["site"]
    with np.load(OUT / "pressgrid-local.npz") as f:
        nxt = f["carrier"][np.minimum(r + 1, len(f["carrier"]) - 1)] & (site < 4)[:, None] & z["known"][:, None]
    near = z["near"][row, focus]
    at = (nxt & near).any(1)
    np.testing.assert_array_equal(at, np.isin(site, [2, 3]))
    loose = (site < 4) & ~nxt.any(1)
    plant = site == 4
    margin = site == 3
    escorted = at & (near[:, :5].sum(1) >= 2)
    live = z["live"]
    held = carry.any(1)
    same = (nxt & carry).any(1)
    moved = nxt.any(1) & ~same
    dropped = (z["dead"] & carry).any(1)
    assert np.all((~nxt) | z["live"])
    assert not (nxt[:, 5:]).any()
    targets = dict(
        at=at,
        ahead=margin,
        escort=escorted,
        plant=plant,
        delivered=plant | at,
        supported=escorted | plant,
        loose=loose,
        dead=dropped,
        handoff=moved,
        same=same,
        secured=nxt.any(1) | plant,
        stalled=loose | (site == 5),
        round=z["frame"].win.to_numpy(),
    )
    # Unheld pauses include releases before the round freeze ended.
    ground = pd.read_pickle(OUT / "groundclock-local.pkl")
    cols = ["row", "age", "death", "x", "y", "z"]
    with np.load(OUT / "leanbomb-freeze-local.npz") as f:
        freeze = pd.DataFrame({k: f[k] for k in cols})
    with np.load(OUT / "groundguard-local.npz") as f:
        np.testing.assert_array_equal(ground.row, f["ix"])
        route = f["route"]
    all_ = pd.concat([ground[cols], freeze], ignore_index=True)
    loc = np.searchsorted(r, all_.row)
    np.testing.assert_array_equal(r[loc], all_.row)
    np.testing.assert_array_equal(np.sort(loc), np.flatnonzero(~held))
    age = np.zeros(n)
    loss = np.zeros(n)
    age[loc] = all_.age
    loss[loc] = all_.death
    now = z["x"][:, :, :3]
    slot = carry.argmax(1)
    bomb = now[row, slot].copy()
    bomb[loc] = all_[["x", "y", "z"]].to_numpy()
    gap = np.linalg.norm(now - bomb[:, None], axis=2)
    line = gap.copy()
    gap[loc[: len(ground)]] = route[:, -1]
    slot = np.where(held, slot, np.where(live[:, :5], gap[:, :5], np.inf).argmin(1))
    assert live[row, slot].all()
    approach = np.zeros_like(gap)
    approach[loc[: len(ground)]] = ((route[:, 0] - route[:, 1]) / 240).clip(-1, 1)
    z.update(targets=targets, age=age, loss=loss, gap=gap, line=line, slot=slot, approach=approach, held=held)
    return z


def matrix(z):
    r = z["r"]
    n = len(r)
    row = np.arange(n)
    live, held, focus, slot, peer = (z[k] for k in ("live", "held", "focus", "slot", "peer"))
    x = z["x"]
    line = z["line"]
    close = np.exp(-line / 600) * live
    raw = z["raw"][row, focus]
    away = z["raw"][row, 1 - focus]
    home = (raw <= 650) & live
    dist = np.exp(-raw / 850) * live
    alt = np.exp(-away / 850) * live
    route = z["route"][row, focus]
    rate = np.exp(-route / 850) * live[:, None]
    other = np.exp(-z["route"][row, 1 - focus] / 850) * live[:, None]
    project, speed = load("wakeroute", r, "project", "speed")
    (state,) = load("quaygrid", r, "x")
    outside = state[row, slot, 9] == 0
    (danger,) = load("cedargrid", r, "main")
    incoming = danger[:, :, 16]
    aiming = danger[:, :, 17]
    a = rate[:, -1]
    b = other[:, -1]
    time = z["frame"].seconds.to_numpy() / 100
    me = np.arange(10) == slot[:, None]
    tst = np.arange(10) < 5
    allies = tst & live & ~me
    defense = (~tst) & live

    def get(v):
        return v[row, slot]

    def best(v, mask=allies):
        return np.where(mask, v, 0).max(1)

    def total(v, mask=allies):
        return (v * mask).sum(1)

    def swap(v):
        return v[row[:, None], peer] * live

    me_a = get(a)
    location = get(dist)
    partner = best(a)
    block = {}
    block["A"] = np.column_stack(
        [
            time,
            time**2,
            held,
            z["loss"],
            np.log1p(z["age"]),
            ~outside,
            state[row, slot, 0],
            state[row, slot, 3],
            state[row, slot, 4],
            location,
            location**2,
            me_a,
            me_a**2,
            get(alt),
            get(home),
            get(x[:, :, 5]) / 100,
            get(x[:, :, 7]) / 5000,
        ]
    )
    block["B"] = np.column_stack(
        [
            w
            for side in (allies, defense)
            for w in (
                total(live, side),
                total(home, side),
                total(x[:, :, 5] / 100, side),
                total(x[:, :, 7] / 5000, side),
                total(a, side),
                best(a, side),
                total(b, side),
                best(b, side),
                best(a, side) * me_a,
                best(close, side),
                total(close, side),
                best(close * a, side),
            )
        ]
    )
    block["Z"] = np.column_stack([me_a * held, location * held, get(home) * held, partner * held])

    def ground(radius, shift):
        gap = np.exp(-radius / 500) * live
        v = shift * gap
        return np.column_stack(
            [
                get(gap),
                get(gap) ** 2,
                get(gap) * me_a,
                get(gap) * z["loss"],
                total(gap),
                best(gap),
                best(gap, defense),
                get(shift),
                get(v),
                best(v),
                total(v),
                best(v, defense),
            ]
        ) * (~held[:, None])

    block["G"] = ground(z["gap"], z["approach"])
    block["D"] = ground(z["gap"], np.zeros_like(z["gap"]))
    block["V"] = ground(z["gap"], swap(z["approach"]))
    block["N"] = ground(z["line"], z["approach"])

    def role(v):
        return np.column_stack([v, abs(v), v * me_a, v * partner, v * get(home), v * held])

    u = ((route[:, -1] - project[row, focus]) / 120).clip(-1.5, 1.5)
    prev = speed[row, focus, -3] / 120
    current = speed[row, focus, -1] / 120

    def drives(v, t, forward):
        return np.column_stack([role(get(v)), role(get(t)), role(get(forward))])

    step = a - rate[:, -3]
    old = rate[:, -3] - rate[:, 0]
    block["H"] = drives(step, current, u)
    block["L"] = drives(old, prev, (prev + speed[row, focus, -4] / 120) / 2)
    block["P"] = drives(swap(step), swap(current), swap(u))

    def group(v, f):
        return np.column_stack(
            [
                q
                for mask in (allies, defense)
                for q in (
                    total(v, mask),
                    total(v * a, mask),
                    total(f * a, mask),
                    best(v, mask),
                    best(-v, mask),
                    best(f * a, mask),
                    total(v * close, mask),
                    total(v * a, mask) * get(step),
                    best(v, mask) * me_a,
                    total(f * close, mask) * me_a,
                )
            ]
        )

    block["T"] = group(step, u)
    block["O"] = group(old, prev)
    block["W"] = group(swap(step), swap(u))
    block["R"] = group(b - other[:, -3], speed[row, 1 - focus, -1] / 120)

    def threat(hit, fire):
        return np.column_stack(
            [
                get(hit),
                get(fire),
                get(hit) * me_a,
                get(hit) * get(step),
                get(hit) * get(home),
                best(hit),
                best(fire),
                best(fire * close),
                best(hit * a),
                best(hit * b),
                best(hit * a, defense),
                best(fire * close, defense),
                best(hit * close, defense),
                best(hit * a) * me_a,
                best(hit) * get(hit),
            ]
        )

    block["F"] = threat(incoming, aiming)
    block["E"] = threat(swap(incoming), swap(aiming))
    specs = dict(
        static="ABZ",
        loc="ABZD",
        ground="ABZG",
        run="ABZGH",
        stale="ABZGL",
        peer="ABZGP",
        team="ABZGHT",
        past="ABZGHO",
        wrong="ABZGHW",
        other="ABZGHR",
        full="ABZGHTF",
        ally="ABZGHTE",
        without="ABZHTF",
        fixed="ABZDHTF",
        shift="ABZVHTF",
        line="ABZNHTF",
    )
    matrix = np.column_stack(list(block.values())).astype(float)
    assert np.isfinite(matrix).all()
    keys = dict(
        zip(
            block,
            np.split(np.arange(matrix.shape[1]), np.cumsum([x.shape[1] for x in block.values()])[:-1]),
            strict=True,
        )
    )
    scopes = {k: np.concatenate([keys[l] for l in v]) for k, v in specs.items()}
    return matrix, scopes


def fits(z, s):
    x, scopes = z["matrix"]
    targets = z["targets"]
    y = np.column_stack(list(targets.values())).astype(float)
    known = z["known"]
    bank = {k: np.full(y.shape, np.nan) for k in scopes}
    tr, te = z["flags"][s]
    assert not np.any(tr & te) and te.sum(0).max() == 1
    for a, b in zip(tr, te, strict=True):
        a = a & known
        avg = x[a].mean(0)
        center = y[a].mean(0)
        u = x[a] - avg
        scale = u.std(0).clip(0.025)
        u /= scale
        v = (x[b] - avg) / scale
        gram = u.T @ u + 100 * np.eye(u.shape[1])
        rhs = u.T @ (y[a] - center)
        for name, k in scopes.items():
            beta = np.linalg.solve(gram[np.ix_(k, k)], rhs[k])
            bank[name][b] = (center + v[:, k] @ beta).clip(0, 1)
    ix = np.flatnonzero(te.any(0))
    return ix, {k: dict(zip(targets, v[ix].T, strict=True)) for k, v in bank.items()}


def changes(z, s, ix, bank):
    r = z["r"][ix]
    n = len(r)
    row = np.arange(n)
    slot = z["slot"][ix]
    held = z["held"][ix]
    (risk,) = load(f"birchflow-{s}-factors", r, "risk")
    fate, site = load(f"wakesite-{s}-readout", r, "fate", "site")
    graph, base = load(f"cedarroute-{s}", r, "graph", "base")
    front = z["focus"][ix]
    a = np.exp(-z["route"][ix][row, front, -1] / 850) * z["live"][ix]
    curr = a[row, slot]
    ally = np.maximum.reduce(np.where(np.arange(5) == slot[:, None], 0, a[:, :5]), axis=1)
    wake = dict(
        at=site[:, 2:4].sum(1),
        ahead=site[:, 3],
        plant=site[:, 4],
        delivered=site[:, 2:5].sum(1),
        dead=fate[row, slot, 0] * held,
    )
    value = bank["full"]

    delta = {}
    wake_at = wake["at"]
    at = value["at"]
    body = bank["static"]["round"]
    full = value["round"]
    down = 0.2 * (body - full)
    extra = 0.16 * at * (ally - at)
    no_c4 = ~held
    for name, v in dict(
        cool=down,
        carry=extra,
        alt=0.16 * wake_at * (ally - wake_at),
        both_half=0.5 * (extra + down),
        pair=down + extra,
        recovery=(at - wake_at) * no_c4 * 0.2,
        only=extra * held,
        lost=extra * no_c4,
        contested=extra * risk[:, :5].sum(1) * 4,
        quiet=extra * (1 - risk[:, :5].sum(1)),
        margin=0.16 * value["ahead"] * (ally - value["ahead"]),
        patch=0.16 * value["escort"] * (ally - value["escort"]),
        flat=0.16 * at * (curr - at),
    ).items():
        delta[name] = v
    for key in ("ground", "run", "team", "wrong", "other", "stale", "static", "fixed", "peer", "without", "ally"):
        v = bank[key]["round"]
        delta[key + "_all"] = 0.2 * (body - v)
        delta[key + "_rest"] = 0.2 * (v - full)
        p = bank[key]["at"]
        delta[key + "_carry"] = 0.16 * p * (ally - p)
    for key, v in (("now", down), ("team", extra), ("stack", down + extra)):
        for scale in (0.5, 1.5, 2, 3):
            delta[f"{key}_{scale}"] = v * scale
    approach_all = z["route"][ix]

    def escort(t, site, who):
        position = np.exp(-approach_all[row, site, t, :5] / 850) * z["live"][ix, :5]
        return np.where(np.arange(5) == who[:, None], 0, position).max(1)

    swapped = z["peer"][ix][row, slot]
    near = escort(-1, front, slot)
    np.testing.assert_allclose(near, ally)
    count = z["live"][ix, :5].sum(1)
    later = graph[row, slot]

    def exclude(v):
        return np.where(np.arange(5) == slot[:, None], 0, v[:, :5]).max(1)

    risk_peer = exclude(risk)
    for key, x in dict(
        older=escort(0, front, slot),
        wrong=escort(-1, front, swapped),
        away=escort(-1, 1 - front, slot),
        current=a[:, :5].max(1),
        carrier=curr,
        recent=escort(-3, front, slot),
        graph=exclude(graph),
        wake=exclude(fate[:, :, 3]),
        base=exclude(base),
        mean=(a[:, :5].sum(1) - curr) / np.maximum(count - 1, 1),
        flat=0.45,
        predicted=exclude(graph) - exclude(base) + near,
        first=near * (1 - risk_peer),
        ready=exclude(a * (1 - risk)),
        lead=near + (near - curr).clip(0),
    ).items():
        delta["escort_" + key] = 1.5 * (down + 0.16 * at * (x - at))
    for key, p in dict(
        wake=wake_at,
        average=(wake_at + at) / 2,
        pressure=bank["ally"]["at"],
        static=bank["static"]["at"],
        wrong=bank["wrong"]["at"],
        role=bank["peer"]["at"],
        lag=bank["stale"]["at"],
        route=bank["other"]["at"],
        ground=bank["ground"]["at"],
        raw=curr,
        graph=later,
        ahead=value["ahead"],
        escort=value["escort"],
        delivered=value["delivered"],
    ).items():
        delta["price_" + key] = 1.5 * (down + 0.16 * p * (near - p))
    for key in ("static", "other", "peer", "stale", "wrong", "fixed", "without", "ground", "team", "ally", "run"):
        delta["tune_" + key] = 1.5 * (delta[key + "_all"] + extra)
    watch = (~held) * (at - wake_at)
    delta["collect"] = 1.5 * (down + extra + 0.2 * watch)
    delta["travel"] = 1.5 * (down + extra * held + 0.2 * watch)
    delta["mixed"] = 1.5 * (down + 0.16 * (at * held + wake_at * ~held) * (near - (at * held + wake_at * ~held)))
    delta["reverse_direct"] = 1.5 * (extra - down)
    delta["wrong_sign"] = 1.5 * (down - extra)
    # Hold the other two pieces of Travel fixed for every control.
    for key in (
        "wrong",
        "carrier",
        "current",
        "older",
        "recent",
        "away",
        "predicted",
        "first",
        "ready",
        "flat",
        "graph",
        "mean",
    ):
        delta["travel_" + key] = delta["travel"] + held * (delta["escort_" + key] - delta["stack_1.5"])
    for key in ("static", "other", "peer", "stale", "wrong", "fixed", "ground", "team", "ally", "without"):
        delta["travel_direct_" + key] = delta["travel"] + delta["tune_" + key] - delta["stack_1.5"]
    for key in ("static", "peer", "stale", "other", "wrong", "ally", "without", "line", "fixed", "shift"):
        p = bank[key]["at"]
        delta["travel_role_" + key] = 1.5 * (down + 0.16 * p * (ally - p) * held + 0.2 * (p - wake_at) * (~held))
        delta["drop_" + key] = delta["travel"] + 0.3 * (p - at) * (~held)
    for scale in (0.5, 0.75, 1.25, 1.5, 2):
        delta[f"travel_x{scale}"] = scale * delta["travel"]
    delta["trim"] = 1.5 * (down + extra * held)
    delta["drop_only"] = 0.3 * watch
    delta["move_only"] = 1.5 * down
    delta["no_cool"] = delta["travel"] - 1.5 * down
    delta["no_support"] = delta["travel"] - 1.5 * extra * held
    delta["speed"] = 1.5 * (extra * held - down + 0.2 * watch)
    delta["early"] = delta["travel"] * (z["frame"].seconds.to_numpy()[ix] == 10)
    np.savez(
        OUT / f"aspenflow-{s}-factors-local.npz",
        r=r,
        static=body,
        full=full,
        at=at,
        wake=wake_at,
        ally=ally,
        slot=slot,
        held=held,
        focus=front,
        access=curr,
        loose=value["loose"],
        handoff=value["handoff"],
        escort=value["escort"],
    )
    return (
        delta,
        wake,
        dict(
            held=held,
            unheld=~held,
            risk=(risk[row, slot] >= 0.15) & held,
            over=(at > ally) & held,
            late=z["frame"].seconds.to_numpy()[ix] > 10,
            early=z["frame"].seconds.to_numpy()[ix] == 10,
            floor=z["frame"]["map"].to_numpy()[ix] == "nuke",
            death=(~held) & (z["loss"][ix] == 1),
        ),
    )


def scores(z, s, rows):
    ix, bank = fits(z, s)
    r = z["r"][ix]
    h = z["frame"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    delta, wake, flags = changes(z, s, ix, bank)
    assess(rows, s, z, ix, h, bank, wake, flags)
    for policy in ("clock", "review"):
        (start,) = load(f"cedarblend-{s}-{policy}", r, "both")
        (prior,) = load(f"yarnflow-{s}-{policy}", r, "relay_none")
        outcomes = prior @ LINK

        def clip(v, outcomes=outcomes):
            return v.clip(outcomes[:, 3], 1 - outcomes[:, 2])

        p = {k: clip(start + v) for k, v in delta.items()}
        p["both"] = start
        for k in ("full", "static", "ground"):
            p["blend_" + k] = clip(0.8 * start + 0.2 * bank[k]["round"])
        assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in p.values())
        np.savez(OUT / f"aspenflow-{s}-{policy}-local.npz", r=r, **p)
        w = weights(h) if policy == "review" else np.full(len(r), 1 / len(r))
        sq = {k: dict(win=(v - y) ** 2) for k, v in p.items()}
        core = (
            "carry",
            "cool",
            "recovery",
            "pair",
            "stack_1.5",
            "travel",
            "collect",
            "trim",
            "move_only",
            "no_cool",
            "no_support",
            "drop_only",
            "speed",
            "blend_full",
            "blend_static",
        )
        report = list(core) + [k for k in p if k.startswith("travel_x")]
        tests = [("both", k) for k in report] + [
            (k, "travel")
            for k in p
            if k.startswith(("travel_", "drop_")) or k in ("stack_1.5", "trim", "move_only", "no_cool", "no_support")
        ]
        startrow = len(rows)
        compare(rows, s, policy, "all", h, sq, tests, r >= 0)
        stats = {k: calibrate(y, p[k], w) for k in set(v for a in tests for v in a)}
        for line in rows[startrow:]:
            line.update({"ref_" + key: v for key, v in stats[line["ref"]].items()})
            line.update(stats[line["model"]])
        for label, mask in flags.items():
            if h.series[mask].nunique() < 2:
                continue
            compare(rows, s, policy, label, h, sq, [("both", "travel"), ("both", "carry"), ("both", "cool")], mask)
        # Transport the same correction to distinct earlier incumbents.
        for model, key in (
            ("oakmix", "blend"),
            ("quayearly", "phase_full"),
            ("umberjoint", "blend"),
            ("zephyrblend", "double"),
            ("birchblend", "both"),
        ):
            (old,) = load(f"{model}-{s}-{policy}", r, key)
            if old.ndim == 2:
                mass = old @ LINK
                prob = old @ WIN
            else:
                mass = outcomes
                prob = old
            bank0 = {"before": dict(win=(prob - y) ** 2)}
            for k in ("travel", "move_only", "no_cool"):
                v = (prob + delta[k]).clip(mass[:, 3], 1 - mass[:, 2])
                bank0[k] = dict(win=(v - y) ** 2)
            compare(
                rows, s, policy, model, h, bank0, [("before", k) for k in ("travel", "move_only", "no_cool")], r >= 0
            )
        if s == "strict":
            for name in sorted(h["map"].unique()):
                keep = h["map"].to_numpy() == name
                if h.series[keep].nunique() > 1:
                    compare(rows, s, policy, name, h, sq, [("both", "travel")], keep)
                else:
                    sub = h.iloc[keep]
                    sw = weights(sub) if policy == "review" else np.full(len(sub), 1 / len(sub))
                    ref = sw @ sq["both"]["win"][keep]
                    mod = sw @ sq["travel"]["win"][keep]
                    rows.append(
                        dict(
                            split=s,
                            policy=policy,
                            scope=name,
                            task="win",
                            model="travel",
                            ref="both",
                            n=len(sub),
                            series_n=1,
                            base=ref,
                            score=mod,
                            gain=ref - mod,
                        )
                    )


def assess(rows, s, z, ix, h, bank, wake, flags):
    truth = {k: v[ix] for k, v in z["targets"].items()}
    ok = z["known"][ix]
    loss = {m: {k: (p - truth[k]) ** 2 for k, p in table.items()} for m, table in bank.items()}
    groups = [
        (
            "focus",
            ("at", "ahead", "escort", "round"),
            ok,
            [
                ("static", "full"),
                ("ground", "run"),
                ("peer", "run"),
                ("stale", "run"),
                ("run", "team"),
                ("other", "team"),
                ("wrong", "team"),
                ("past", "team"),
                ("team", "full"),
                ("ally", "full"),
            ],
        ),
        (
            "pickup",
            ("at", "secured", "loose", "handoff", "round"),
            ok & flags["unheld"],
            [("without", "full"), ("line", "full"), ("fixed", "full"), ("shift", "full")],
        ),
        (
            "carrier",
            ("at", "escort", "handoff", "dead"),
            ok & flags["held"],
            [("static", "full"), ("peer", "run"), ("stale", "run"), ("team", "full")],
        ),
    ]
    for label, keys, mask, tests in groups:
        comparison = {m: {k: tab[k] for k in keys} for m, tab in loss.items()}
        compare(rows, s, "clock", label, h, comparison, tests, mask)
    base = {m: {k: (p[k] - truth[k]) ** 2 for k in wake} for m, p in dict(wake=wake, full=bank["full"]).items()}
    for scope, mask in (("wake", ok), ("held_wake", flags["held"] & ok), ("drop_wake", flags["unheld"] & ok)):
        compare(rows, s, "clock", scope, h, base, [("wake", "full")], mask)
    for k in ("at", "escort", "regained", "handoff"):
        key = "handoff" if k == "regained" else k
        valid = ok & (flags["unheld"] if k == "regained" else flags["held"])
        p = bank["full"][key]
        for label, m in (("base", valid), ("calls30", valid & (p >= 0.3)), ("calls50", valid & (p >= 0.5))):
            if not m.any():
                continue
            y = truth[key][m]
            rows.append(
                dict(
                    split=s,
                    policy="clock",
                    scope=label,
                    task=k,
                    model="full",
                    n=m.sum(),
                    hits=y.sum(),
                    score=np.mean((y - p[m]) ** 2),
                    **calibrate(y, p[m], np.full(len(y), 1 / len(y))),
                )
            )


if __name__ == "__main__":
    z = inputs()
    z["matrix"] = matrix(z)
    rows = []
    for s in SPLITS:
        scores(z, s, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "aspenflow.csv", index=False, float_format="%.10f")
    print(
        f[(f.scope == "all") & (f.ref == "both") & (f.model == "travel")][
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )
