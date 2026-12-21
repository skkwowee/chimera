"""Rowan. C4 and roster strength in preplant spectator forecasts.

Two questions use the current preplant clock in development only.
First, is there evidence that Aspenflow Travel misses sparse-roster
state? Credit_context multiplies the adjustments below by 4 p (1-p)
for incumbent T win p, adds to p and clips to its 15s outcome limits.
All team differences are T minus CT.
- Add .055 times living count difference if either team has at most two.
- Subtract .08 times mean gear difference if either has at most three.
  Gear is equipment value divided by 5000, capped at 1.5.
- Add .20 times healthiest-player HP difference / 100 on even rosters
  and whenever at most two Ts remain.
- With at least two Ts and at most three CTs, credit .055 times the best
  other T's proximity exp(-distance / 650) to C4 times held five-second
  survival. Guard credits whenever either roster is at most three. Use
  straight distance from the carrier or Aspen's marker and nominee for
  current loose C4. A marker is the prior release origin. Ctx_wrong
  excludes a different T, letting the carrier score as backup. Ctx_peer
  rotates survival. Ctx_fixed replaces proximity times survival with .4.
  These calibrations do not imply tactical or causal effects.

Second, will the current carrier still have C4 and both they and a named
teammate be inside 650 radar-route units of the current focus five seconds
later? A plant or end before the checkpoint scores zero. The task covers
all living teammates at held clocks. Exclude the unknown outcomes of four
continuing frames only for endpoint training and scoring. Static uses
positions and equipment. Motion fits additional recent approach and
navigation projections via ridge using outer training rows. Stale uses
the preceding second, wrong rotates the teammate's features among living
noncarriers, peer allows the carrier, danger adds exposure proxies.
Fixed controls use held Wake probabilities. Alone multiplies p(occupied
by C4) by p(teammate present). Curve takes its geometric mean with their
minimum. Paired caps the former probability by holder marginal presence,
multiplying that by teammate presence conditional on continuation.
Match averages Curve and Paired. These approximate the joint outcome.
Calls select just one highest-scoring teammate per clock, earliest slot
wins ties. Advance keeps these names only if one or both are outside at
the pause. Nominate and Choice require at least two eligible teammates.

Strict excludes event, both teams and map. Review balances series then
round then clock within each scope. Clock weights every eligible row
equally. Positive gain favors the second model. Development panels overlap.
Over 1,500 adjustment and group comparisons were explored on these data.
Pointwise series bootstrap intervals omit selection and refitting. Nothing
measures an actual escort assignment, intention or player awareness."""

import numpy as np
import pandas as pd
from aspenflow16 import inputs
from birchflow16 import load
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from tarnearly16 import compare
from zephyrflow16 import calibrate


def data():
    z = inputs()
    z["past"] = development()[1][z["r"], -5]
    z["design"] = objective(z)
    return z


def panel(z, s):
    ix = np.flatnonzero(z["flags"][s][1].any(0))
    frame = z["frame"].iloc[ix].reset_index(drop=True)
    r = z["r"][ix]
    row = np.arange(len(r))
    slot = z["slot"][ix]
    held = z["held"][ix]
    (risk,) = load(f"birchflow-{s}-factors", r, "risk")
    fate, site = load(f"wakesite-{s}-readout", r, "fate", "site")
    graph, base = load(f"cedarroute-{s}", r, "graph", "base")
    at, wake, ally, hand, loose = load(f"aspenflow-{s}-factors", r, "at", "wake", "ally", "handoff", "loose")
    live = z["live"][ix]
    loc = z["x"][ix]
    f = z["focus"][ix]
    arc = z["route"][ix][row, f]
    home = np.exp(-arc / 850) * live[:, None]
    near = np.exp(-z["gap"][ix] / 650) * live
    hp = loc[:, :, 5] * live / 100
    gear = (loc[:, :, 7] / 5000).clip(0, 1.5) * live
    age = z["age"][ix]
    left = 115 - frame.seconds.to_numpy()
    dead = fate[:, :, 0]
    roster = live.reshape(len(r), 2, 5).sum(2)
    peer = z["peer"][ix]
    past = z["past"][ix]
    gap = np.linalg.norm(past[:, :, :3] - past[row, slot, None, :3], axis=2)
    older = np.where(held[:, None], np.exp(-gap / 650) * live, near)
    return dict(
        ix=ix,
        past=past,
        older=older,
        h=frame,
        r=r,
        slot=slot,
        held=held,
        risk=risk,
        fate=fate,
        site=site,
        graph=graph,
        base=base,
        at=at,
        wake=wake,
        ally=ally,
        hand=hand,
        loose=loose,
        live=live,
        home=home,
        near=near,
        hp=hp,
        gear=gear,
        age=age,
        left=left,
        dead=dead,
        roster=roster,
        peer=peer,
    )


def examine(data):
    n = len(data["r"])
    row = np.arange(n)
    live, m, slot, held, q, first, home, near, hp, gear, left, ally, at, loose, hand = (
        data[k]
        for k in (
            "live",
            "roster",
            "slot",
            "held",
            "dead",
            "risk",
            "home",
            "near",
            "hp",
            "gear",
            "left",
            "ally",
            "at",
            "loose",
            "hand",
        )
    )

    def side(x):
        return x.reshape(n, 2, 5).sum(2)

    def diff(x):
        return x[:, 0] - x[:, 1]

    def max2(x):
        return x.reshape(n, 2, 5).max(2)

    def item(x):
        return x[row, slot]

    def escort(x):
        return np.where(np.arange(5) == slot[:, None], 0, x[:, :5]).max(1)

    t, c = m.T
    size = np.minimum(t, c)

    need = np.exp(-left / 24)
    donor = near * (1 - q)
    access = home[:, -1]

    sparse = size <= 3
    short = size <= 2
    out = {}

    base = live.astype(float)

    def make(label, dc=base, health=hp, price=gear, support=donor):
        health = health * live
        g = 0.055 * short * diff(side(dc))
        x = -0.08 * sparse * diff(side(price) / m)
        j = 0.20 * ((t <= 2) | (t == c)) * diff(max2(health))
        b = 0.055 * sparse * escort(support)
        out[label] = g + x + j + b
        return dict(numbers=g, bill=x, peak=j, ally=b)

    parts = make("guard")
    for key, v in parts.items():
        out["only_" + key] = v
        out["omit_" + key] = out["guard"] - v
    make("velocity", dc=live - q)
    make("mortality", dc=live - q, health=hp * (1 - q), price=gear * (1 - q))
    make("first", dc=live - first, health=hp * (1 - first), price=gear * (1 - first), support=near * (1 - first))
    for key, w in dict(
        near=near,
        survive=1 - q,
        graph=data["graph"],
        active=access,
        prior=home[:, 0],
        flat=np.ones_like(hp),
        hp=near * hp,
        health=donor * hp,
        heavy=donor * gear,
        safe=donor * access,
        threat=near * q,
        weak=near * (1 - hp),
        need=donor * need[:, None],
    ).items():
        make("support_" + key, support=w)
    base_ally = parts["ally"]
    for key, v in dict(
        team=near[:, :5].max(1),
        site=ally,
        enemy=donor[:, 5:].max(1),
        wrong=near[row[:, None], data["peer"]][:, :5].max(1),
        net=escort(donor) - donor[:, 5:].max(1),
        money=escort(near * gear),
        low=(t <= 2),
        contrast=escort(donor) - escort(near * q),
        context=escort(donor) * (t >= 2) * (c <= 3),
    ).items():
        out["credit_" + key] = out["guard"] - base_ally + 0.055 * sparse * v
    for key, v in dict(
        even=t == c,
        small=t <= 2,
        light=size <= 3,
        short=size <= 2,
        edge=t > c,
        under=t < c,
        big=t >= 3,
        stronger=(t <= 2) | (t == c) | (t >= 4),
        all=np.ones(n),
    ).items():
        out["max_" + key] = out["guard"] - parts["peak"] + 0.2 * v * diff(max2(hp))
    for key, v in dict(
        full=hp,
        first=hp * (1 - first),
        future=hp * (1 - q),
        active=hp * access,
        close=hp * near,
        square=hp**2,
        weak=(hp > 0.5).astype(float),
        low=(hp > 0.25).astype(float),
        root=np.sqrt(hp),
    ).items():
        out["hp_" + key] = out["guard"] - parts["peak"] + 0.20 * ((t <= 2) | (t == c)) * diff(max2(v))
    for key, g in dict(low=size <= 3, full=np.ones(n), even=t == c, small=size <= 2, under=t < c, edge=t > c).items():
        out["gear_" + key] = out["guard"] - parts["bill"] - 0.08 * g * diff(side(gear) / m)
    for key, scale in dict(small=0.5, bold=1.5, twice=2).items():
        out[key] = scale * out["guard"]
    context = (c <= 3) & (t >= 2)
    original = out["credit_context"]
    without = out["omit_ally"]
    peer = data["peer"]

    def swap(v):
        return v[row[:, None], peer] * live

    def different(v):
        return np.where(np.arange(5) == peer[row, slot, None], 0, v[:, :5]).max(1)

    hp_old = data["past"][:, :, 5] * live / 100
    mean = side(q) / m
    rate = np.repeat(mean, 5, 1)
    for name, v in dict(
        near=escort(near),
        fixed=0.4,
        prior=escort(data["older"] * (1 - q)),
        health=escort(donor * hp),
        peer=escort(near * (1 - swap(q))),
        wrong=different(donor),
        site=ally,
        threat=escort(near * q),
        uniform=escort(near * (1 - rate)),
        first=escort(near * (1 - first)),
        armor=escort(donor * gear),
        opposite=max2(donor)[:, 1],
        lean=escort(donor) * (at > 0.25),
        mix=escort(donor) * (1 + hp[row, slot]) * 0.5,
    ).items():
        out["ctx_" + name] = without + 0.055 * context * v
    for name, v in dict(
        previous=hp_old,
        average=hp,
        alive=hp * (1 - q),
        gear=gear,
        weak=(hp > 0.5).astype(float),
        threat=hp * (1 - first),
        support=hp * (1 - 0.5 * q),
    ).items():
        control = diff(max2(v)) if name != "average" else diff(side(v) / m)
        out["ctx_hp_" + name] = original - parts["peak"] + 0.20 * ((t <= 2) | (t == c)) * control
    out["ctx_future"] = original + 0.055 * short * diff(side(-q))
    out["ctx_earlier"] = original - 0.08 * sparse * diff(
        side((data["past"][:, :, 7] / 5000).clip(0, 1.5) * live - gear) / m
    )
    out["ctx_reverse"] = original - 2 * parts["bill"]
    out["ctx_count"] = original - parts["peak"] - parts["bill"]
    for key, scale in dict(half=0.5, strong=1.5, double=2).items():
        out["ctx_" + key] = scale * original
    out["ctx_pressure"] = original + (0.055 * context) * (escort(near * (1 - q)) - escort(near))
    out["ctx_power"] = original + 0.20 * ((t <= 2) | (t == c)) * diff(max2(hp * (gear + 0.5)) - max2(hp))
    out["ctx_halfgun"] = original - 0.5 * parts["bill"]
    out["ctx_count_plus"] = original + 0.5 * parts["numbers"]
    out["ctx_clutch"] = original + 0.2 * (t == c) * (t <= 2) * diff(max2(hp))
    return out


def trial(z, d, s, rows):
    h, r = d["h"], d["r"]
    y = h.win.to_numpy()
    out = examine(d)
    support(z, d, s, rows, out)
    t, c = d["roster"].T
    sel = dict(
        held=d["held"],
        unheld=~d["held"],
        sparse=(c <= 3) & (t >= 2),
        short=np.minimum(t, c) <= 2,
        even=t == c,
        non_nuke=h["map"].to_numpy() != "nuke",
        non_big=~h["map"].isin(["mirage", "dust2"]).to_numpy(),
        whole=(c == 5) & (t == 5),
        solo=t == 1,
        late=d["left"] < 45,
        open=d["left"] == 105,
    )
    for policy in ("review", "clock"):
        (p,) = load(f"aspenflow-{s}-{policy}", r, "travel")
        (prior,) = load(f"yarnflow-{s}-{policy}", r, "relay_none")
        bounds = prior @ LINK
        w = weights(h) if policy == "review" else np.full(len(r), 1 / len(r))
        u = 4 * p * (1 - p)
        pred = {key: (p + u * v).clip(bounds[:, 3], 1 - bounds[:, 2]) for key, v in out.items()}
        pred["travel"] = p
        np.savez(OUT / f"rowanflow-{s}-{policy}-local.npz", r=r, **pred)

        bank = {k: dict(win=(v - y) ** 2) for k, v in pred.items()}
        primary = "credit_context"
        core = (
            "guard",
            "velocity",
            "first",
            "support_health",
            "credit_context",
            "ctx_strong",
            "ctx_half",
            "ctx_double",
            "ctx_future",
            "ctx_count",
            "ctx_hp_weak",
            "ctx_reverse",
            "omit_ally",
            "only_ally",
            "only_peak",
            "only_bill",
            "only_numbers",
            "omit_peak",
            "omit_numbers",
            "omit_bill",
        )
        controls = [k for k in pred if k.startswith(("ctx_", "escort_", "credit_only_", "premium_"))]
        tests = [("travel", k) for k in core] + [(k, primary) for k in ("omit_ally", "guard", *controls)]
        begin = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        stats = {k: calibrate(y, v, w) for k, v in pred.items()}
        for line in rows[begin:]:
            line.update({"ref_" + k: v for k, v in stats[line["ref"]].items()})
            line.update(stats[line["model"]])
        for name, keep in sel.items():
            compare(rows, s, policy, name, h, bank, [("travel", primary), ("omit_ally", primary)], keep)
        if s == "strict":
            for name in sorted(h["map"].unique()):
                mask = h["map"].to_numpy() == name
                if h.series[mask].nunique() > 1:
                    compare(rows, s, policy, name, h, bank, [("travel", primary)], mask)
                else:
                    sub = h.iloc[mask]
                    w0 = weights(sub) if policy == "review" else np.full(len(sub), 1 / len(sub))
                    base = w0 @ bank["travel"]["win"][mask]
                    score = w0 @ bank[primary]["win"][mask]
                    rows.append(
                        dict(
                            split=s,
                            policy=policy,
                            scope=name,
                            task="win",
                            model=primary,
                            ref="travel",
                            n=len(sub),
                            series_n=1,
                            base=base,
                            score=score,
                            gain=base - score,
                        )
                    )


def objective(z):
    # A named teammate and current carrier are both inside at +5s,
    # the original carrier still holding and the round still preplant.
    r = z["r"]
    live = z["live"]
    i, a = np.where(z["held"][:, None] & live[:, :5] & ~z["carrier"][:, :5])
    j = z["slot"][i]
    assert (j != a).all()
    f = z["focus"][i]
    close = z["near"][i, f, a]
    target = z["targets"]["same"][i] & z["targets"]["at"][i] & close
    near = np.exp(-z["gap"][i, a] / 650)
    x = z["x"]
    route = z["route"]
    acc = np.exp(-route[i, f, -1] / 850)
    start = np.exp(-z["raw"][i, f] / 850) * live[i]
    u = np.arange(len(i))
    c = acc[u, j]
    b = acc[u, a]
    under = z["raw"][i, f, a] <= 650
    covered = z["raw"][i, f, j] <= 650
    at = under & covered
    base = [
        near,
        near**2,
        c,
        b,
        c**2,
        b**2,
        c * b,
        start[u, a],
        start[u, j],
        covered,
        under,
        at,
        c * under,
        b * covered,
        x[i, a, 5] / 100,
        x[i, j, 5] / 100,
        x[i, a, 7] / 5000,
        x[i, j, 7] / 5000,
        z["frame"].seconds.to_numpy()[i] / 100,
        start[:, 5:].sum(1),
        start[:, :5].sum(1),
    ]
    project, speed = load("wakeroute", r, "project", "speed")

    def move(p, prior=False):
        cost = route[i, f, -3 if prior else -1, p]
        change = (route[i, f, -5 if prior else -3, p] - cost).clip(-240, 240) / 240
        velocity = speed[i, f, -3 if prior else -1, p] / 120
        glide = velocity if prior else (cost - project[i, f, p]) / 120
        return [change, velocity, glide, change * c, change * b, glide * c, glide * b, velocity * near, glide * at]

    both = move(j) + move(a)
    me = z["peer"][i, a]
    rot = move(j) + move(me)
    # Preserve carrier identity in a second reassignment control.
    me = np.where(me == j, z["peer"][i, me], me)
    other = move(j) + move(me)
    threat = [z["geom"][i, a], z["geom"][i, j], z["geom"][i, a] * b, z["geom"][i, j] * c]
    parts = [base, both, move(j, True) + move(a, True), other, threat, rot]
    cols = np.split(np.arange(sum(map(len, parts))), np.cumsum(list(map(len, parts)))[:-1])
    fields = {
        name: np.concatenate([cols[i] for i in subset])
        for name, subset in dict(
            static=[0], motion=[0, 1], stale=[0, 2], wrong=[0, 3], danger=[0, 1, 4], peer=[0, 5]
        ).items()
    }
    X = np.column_stack([np.column_stack(k) for k in parts]).astype(float)
    assert np.isfinite(X).all()
    return dict(i=i, a=a, j=j, x=X, fields=fields, y=target)


def fit(z, d, s):
    task = z["design"]
    i, x, y, fields = (task[k] for k in ("i", "x", "y", "fields"))
    use = np.isin(i, d["ix"])
    pred = {k: np.full(len(i), np.nan) for k in fields}
    for tr, te in zip(*z["flags"][s], strict=True):
        a = np.flatnonzero(tr[i] & z["known"][i])
        b = np.flatnonzero(te[i])
        assert not (tr & te).any()
        mu = x[a].mean(0)
        base = y[a].mean()
        u = x[a] - mu
        scale = u.std(0).clip(0.05)
        u /= scale
        v = (x[b] - mu) / scale
        mat = u.T @ u + 60 * np.eye(x.shape[1])
        rhs = u.T @ (y[a] - base)
        for k, col in fields.items():
            pred[k][b] = (base + v[:, col] @ np.linalg.solve(mat[np.ix_(col, col)], rhs[col])).clip(0, 1)
    result = {k: v[use] for k, v in pred.items()}
    assert all(np.isfinite(v).all() for v in result.values())
    return np.searchsorted(d["ix"], i[use]), task["a"][use], y[use], result


def support(z, d, s, rows, out):
    ix = d["ix"]
    n = len(ix)
    t, a, y, pred = fit(z, d, s)
    valid = z["known"][ix][t]
    wake = d["wake"][t]
    occupant = d["fate"][t, a, 3]
    nearest = d["near"][t, a]
    eligible = d["roster"][t, 0] >= 3
    pred["alone"] = wake * occupant
    pred["shared"] = np.minimum(wake, occupant)
    pred["blend"] = 0.5 * (pred["danger"] + pred["alone"])
    pred["cap"] = np.minimum(pred["danger"], pred["shared"])
    pred["curve"] = np.sqrt(pred["alone"] * pred["shared"])
    pred["soft"] = 0.5 * (pred["danger"] + pred["curve"])
    # Two occupancy marginals share the same continuing-round clock.
    # Cap single-player forecasts at continuation to retain a proper
    # upper bound. The holder is the original T only approximately.
    stay = d["site"][t, :4].sum(1).clip(0.001, 1)
    named = d["fate"][t, d["slot"][t], 3]
    effective = np.minimum(wake, named)
    conditional = np.minimum(1, occupant / stay)
    pred["paired"] = effective * conditional
    pred["active"] = wake * conditional
    pred["named"] = effective * occupant
    pred["blend_clock"] = 0.5 * (pred["paired"] + pred["alone"])
    pred["match"] = 0.5 * (pred["paired"] + pred["curve"])
    pred["bounded"] = np.minimum(pred["match"], named)
    # A wrong-player control within the spare Ts (holding C4 identity
    # fixed). Single spare Ts keep their own probabilities.
    groups, start, count = np.unique(t, return_index=True, return_counts=True)
    right = np.arange(len(t)) + 1
    right[start + count - 1] = start
    pred["other"] = pred["match"][right]
    total = d["dead"][t, a]
    arrival = nearest * (1 - total)
    np.savez(OUT / f"rowanflow-{s}-pair-local.npz", r=d["r"][t], i=d["slot"][t], j=a, guard=arrival, **pred)
    # Integrate before any eligibility mask for winner forecasts.
    context = d["roster"][:, 1] <= 3
    for name in ("alone", "motion", "wrong", "soft", "cap", "danger", "match", "other"):
        score = np.zeros(n)
        np.maximum.at(score, t, pred[name])
        out["escort_" + name] = out["credit_context"] + 0.055 * context * score
        out["credit_only_" + name] = out["omit_ally"] + 0.11 * context * score
    for name in ("alone", "wrong", "static"):
        score = np.zeros(n)
        np.maximum.at(score, t, pred["danger"] - pred[name])
        out["premium_" + name] = out["credit_context"] + 0.1 * score

    scores = {k: dict(pair=(v - y) ** 2) for k, v in pred.items()}
    h = d["h"].iloc[t].reset_index(drop=True)
    tests = [
        ("static", "motion"),
        ("stale", "motion"),
        ("peer", "motion"),
        ("wrong", "motion"),
        ("motion", "danger"),
        ("alone", "danger"),
        ("shared", "danger"),
        ("alone", "blend"),
        ("alone", "curve"),
        ("alone", "soft"),
        ("alone", "cap"),
        ("danger", "cap"),
        ("alone", "paired"),
        ("alone", "active"),
        ("alone", "named"),
        ("alone", "blend_clock"),
        ("alone", "match"),
    ]
    tests.extend([("other", "match"), ("match", "bounded")])
    compare(rows, s, "clock", "pair", h, scores, tests, valid)
    compare(rows, s, "clock", "choice", h, scores, tests, valid & eligible)
    raw = z["raw"][ix][t, z["focus"][ix][t]]
    already = (raw[np.arange(len(t)), a] <= 650) & (raw[np.arange(len(t)), d["slot"][t]] <= 650)
    compare(
        rows,
        s,
        "clock",
        "outside",
        h,
        scores,
        [("alone", "match"), ("other", "match"), ("wrong", "motion"), ("stale", "motion")],
        valid & ~already,
    )
    m = valid[start] & eligible[start]
    rank = {}
    for name, v in dict(**pred, cover=arrival, nearest=nearest, occupancy=occupant).items():
        maxima = np.maximum.reduceat(v, start)
        selected = np.minimum.reduceat(np.where(v == np.repeat(maxima, count), np.arange(len(v)), len(v)), start)
        assert np.array_equal(t[selected], groups)
        rank[name] = dict(miss=(~y[selected]).astype(float))
        if name in ("danger", "alone", "cap", "soft", "curve", "paired", "active", "blend_clock", "match"):
            for thr in (0.3, 0.5, 0.7):
                for label, eligible_ in (("calls", valid[start]), ("advance", valid[start] & ~already[selected])):
                    u = selected[(maxima >= thr) & eligible_]
                    if len(u):
                        rows.append(
                            dict(
                                split=s,
                                policy="clock",
                                scope=label + str(round(thr * 100)),
                                model=name,
                                task="pair",
                                hits=y[u].sum(),
                                n=len(u),
                                score=np.mean((v[u] - y[u]) ** 2),
                                **calibrate(y[u], v[u], np.full(len(u), 1 / len(u))),
                            )
                        )
    compare(
        rows,
        s,
        "clock",
        "nominate",
        h.iloc[start].reset_index(drop=True),
        rank,
        [
            ("nearest", "danger"),
            ("cover", "danger"),
            ("occupancy", "danger"),
            ("wrong", "motion"),
            ("static", "motion"),
            ("alone", "soft"),
            ("alone", "match"),
            ("other", "match"),
        ],
        m,
    )


if __name__ == "__main__":
    z = data()
    rows = []
    for s in SPLITS:
        d = panel(z, s)
        trial(z, d, s, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "rowanflow.csv", index=False, float_format="%.10f")
    print(
        f[(f.scope == "all") & (f.ref == "travel") & (f.model == "credit_context")][
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )
