"""Phosgenite. Can a trade forecast help beyond immediate pressure?

Development preplant clocks at wound +2 s, Aragonite's 13,169 readings.
All ten players may contribute. Strict omits teams, event and map.
Teams omits both teams and event, maps omits map alone. First keeps
one qualifying reading per round. Clocks can overlap. Equal weight,
95% series intervals conditional on the fitted forecasts.

Primary strict T win contrast is stage versus direct. Fit logistic win
models on identical resources, C4 timing, site approach, crossfire and
action inputs. Stage adds the side of the first unique opposing gun
victim in the next two seconds and whether a teammate trades the kill
within 1.5 seconds. Integrate Aragonite's direct 101-class law, folded
into four outcomes plus no event. Fitting uses the observed event in
training only. No held outcomes enter predictions. Current and Aragonite
reproduce the earlier direct and staged models. Material includes C4 and
site pressure. Stock also integrates the four outcomes. Direct includes
additional directed action, its controls swap recent firing, hit history,
aim and movement between living teammates (wrong), rewind facing and
sight by 250 ms (lag), omit movement (still), or remove or transfer
estimated sound responses across living teammates (mute, ear).

Exploratory refinements after inspecting these scores. Power estimates
unopposed pressure across all live rivals, condensed into one threat per
target. Reduce it by the target's return angle and another ally's cover.
Use it to discount that player's projected site contribution. Power has
no future-event features. Exchange refits exactly that representation
with the same four observed training branches as Stage. Balance adds
loss of the last player on either side and change in relative strength.
Named also prices which players might be removed from each side and
how much equipment, C4 control and local site coverage are lost. Freeze
site weights at the reading. Only remove the first victim and, on trade
branches, the killer. Other casualties are ignored. No other kill identity
or timing is supplied in held matches. Swap, earlier, fixed, silent and
rotate repeat the earlier direct action controls for Power. Rewind
reverses movement. No_action drops directional pressure entirely. Units
omits the new site and time block too.

Price controls use the same Named conditional coefficients. Uniform
reallocates the joint pair law among all live adversary pairs, holding
victim side and trade status fixed. Shuffle shifts forecast actors to
the next live teammate. Ignore gives the same pair mass to untraded
branches, including the small fraction of trade mass when no teammate is
available. Legal instead moves only those impossible trades. Coarse fits
loss side without trade status. Race uses Aragonite's competing intervals.
Pooled averages Named and Exchange. Calls take the first reading where
the forecast changes the favored side against Aragonite at each margin.
They are a diagnostic of new information, with thresholds chosen after
training. Only summary rows are written.

Additional exploratory controls for Power. No_clock removes the time
and urgency terms. No_route keeps only time, missing holder when late
and C4 selection in the site block and removes local risk. No_pair
drops the product terms between pressure, carrier position and time.
No_bomb removes holder and selection markers. Mirror exchanges the CT
site labels while leaving T unchanged. Moved transfers C4 inventory
and selection to another living T where possible. These perturbations
affect the site block only. Urgent means <=20 s left, time means >20 s.
Parity uses equal live counts. Clear requires a current opposing ray,
blocked means no such ray. First within a subset starts at its first
eligible reading, without reference to outcomes.

All geometry is for spectator review. Sight, sound and gun readiness
are proxies and cannot establish intent, hearing or the causal effect
of a response. These development estimates do not support deployment.
"""

import time

import numpy as np
import pandas as pd
from aragonitefeatures16 import A, B, rotate, sound
from aragonitescore16 import (
    GPU,
    OUT,
    assess,
    complete,
    degrees,
    design,
    development,
    expit,
    gather,
    groups,
    load,
    logistic,
)

SLOT = np.arange(10)
T = SLOT < 5
SIDE = SLOT // 5
SIGN = np.where(T, 1.0, -1.0)
ROWS = OUT / "phosgenitevalue.csv"


def side(q):
    return q.reshape(len(q), 2, 5).sum(2)


def gap(v):
    return v[:, 0] - v[:, 1]


def dot(x):
    return (x * SIGN).sum(1)


def state(z):
    x = z["x"][:, 0]
    kit = z["kit"]
    live = z["live"]
    gear = x[:, :, 7] / 5000
    hp = x[:, :, 5] / 100
    armor = x[:, :, 6] > 0
    rifle = kit[:, :, 6:10].sum(2) > 0
    strength = (0.35 + 0.24 * hp + 0.10 * armor + 0.13 * rifle + 0.18 * gear.clip(0, 1.2)) * live
    size = side(live)
    pop = size.sum(1)
    a = gap(size)
    quality = side(strength) / size
    left = 115 - z["sec"]
    urgent = np.exp(-left / 20)
    dist = z["dist"][:, 0]
    access = np.exp(-dist / 850)
    held = (kit[:, :, 0] > 0) & live
    carrier = (held[:, None] * dist).sum(2)
    travel = carrier.min(1)
    near = held.any(1) * np.exp(-travel / 480)
    force = (access * strength[:, None] * SIGN).sum(2)
    t = (access[:, :, :5] * strength[:, None, :5]).sum(2)
    tilt = t + 2 * np.exp(-carrier / 850)
    p = expit(2 * gap(tilt))
    press = p * force[:, 0] + (1 - p) * force[:, 1]
    focus = p[:, None] * access[:, 0] + (1 - p[:, None]) * access[:, 1]
    delay = expit((3.2 + travel / 200 - left) / 2) * held.any(1)
    stock = np.c_[
        a,
        5 * a / pop,
        size == 1,
        gap(side(strength)),
        gap(quality),
        dot(hp * live),
        dot(gear * live),
        dot(armor * live),
        dot((hp < 0.3) * live),
        dot(kit[:, :, 6]),
        dot(rifle * live),
        dot(kit[:, :, 1] + kit[:, :, 2]),
        (kit[:, :, 10] * live).sum(1),
        gap(side(hp) / size),
        gap(side(gear * live) / size),
        urgent,
        delay,
        held.any(1),
        urgent * ~held.any(1),
        near,
        press,
        press * urgent,
        near * press,
        (kit[:, :, 12] == 3).any(1),
    ]
    return stock, strength, focus


def cues(z):
    # At most 2 x 250 ms per channel, conservatively suppressing competing friendly reports.
    parts = []
    for start in range(0, len(z["x"]), 1024):
        ix = slice(start, start + 1024)
        a = sound(dict(emit=z["emit"][ix]), z["x"][ix])[:, :2]
        parts.append(a.max(1).astype("f"))
    return np.concatenate(parts)


def pressure(z, strength, focus, reports, k):
    live = z["live"]
    x = z["x"][:, 0].copy()
    old = z["x"][:, 1]
    row = np.arange(len(x))[:, None]
    peer = np.where(live, rotate(live), SLOT)
    shift = x[:, :, :3] - old[:, :, :3]
    close = (z["dist"][:, 1].min(1) - z["dist"][:, 0].min(1)).clip(-120, 120) / 120
    views = z["seen"][:, 0]
    age = z["activity"]
    if k == "wrong":
        x[:, :, 3:5] = x[row, peer, 3:5]
        age = age[row, peer]
        shift = shift[row, peer]
        close = close[row, peer]
    if k == "ear":
        reports = reports[row, :, peer].transpose(0, 2, 1, 3, 4)
    if k == "lag":
        x[:, :, 3:5] = old[:, :, 3:5]
        views = z["seen"][:, 1]
    if k == "still":
        shift *= 0
        close *= 0
    ok = live[:, :, None] & live[:, None, :] & (SIDE[:, None] != SIDE)
    angle = degrees(x)
    d = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-d / 420) * ok
    align = np.exp(-angle / 8) * ok
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0) & (z["kit"][:, :, 12] >= 4)
    recent = np.exp(-age[:, :, 0] / 10)
    fire = views * align * ready[:, :, None]
    lock = (0.30 + 0.70 * ready[:, :, None]) * align * (0.23 + 0.77 * views)
    # Threat to each slot from another, removing mutual alignment and checking backup sight.
    answer = lock.transpose(0, 2, 1)
    allies = (lock.sum(1)[:, :, None] - answer).clip(0)
    exposed = (lock * (1 - answer) * (1 - 0.7 * allies.clip(0, 1))).max(1)
    burst = (fire * recent[:, :, None]).max(1)
    speed = np.linalg.norm(shift[:, :, :2], axis=2) / 55
    hurt = np.exp(-age[:, :, 2] / 12)
    target = (0.6 + strength) * exposed
    overrun = near.max(1) * (1 - ready)
    out = np.c_[
        dot(exposed),
        dot(target),
        dot(target) / live.sum(1),
        dot(burst),
        dot(align.max(1)),
        dot(fire.max(1)),
        dot(fire.max(1) * hurt),
        dot(hurt * live),
        dot(overrun),
        dot(speed * near.max(1)),
        dot(focus * close * live),
    ]
    if k != "mute":
        step, shot = reports[:, 0], reports[:, 1]
        out = np.c_[
            out,
            dot(step[..., 0].max(2) * live),
            dot(shot[..., 0].max(2) * live),
            dot(((step[..., 2] + shot[..., 2]) * ok).max(2)),
            dot((step[..., 1] * fire).max(2)),
        ]
    return out


def labels(z):
    edge = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    a = edge[:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    q = np.stack([a[:, j == B].sum(1) for j in SLOT], 1)
    assert np.array_equal(a.sum((1, 2)), z["src"] >= 0)
    return complete(q.reshape(-1, 2, 5, 2).sum(2))


def standard(x, a):
    y = x[a]
    t = ((x - y.mean(0)) / y.std(0).clip(0.04)).clip(-4, 4)
    return np.c_[np.ones(len(x)), t]


def fit(z, cv, f, features, y, regular=125):
    n = len(y)
    result = {}

    def new(k):
        return result.setdefault(k, np.zeros(n))

    p = complete(f["direct"].reshape(-1, 2, 5, 2).sum(2))
    for a, b in zip(*cv, strict=True):
        for k, x in features.items():
            g = standard(x, a)
            u = g[a]
            test = g[b]
            win = z["win"][a]
            new(k)[b] = expit(test @ logistic(u, win, penalty=regular))
            if k not in ("current", "direct", "material"):
                continue
            param = logistic(np.c_[u, 3 * y[a, :4]], win, penalty=regular)
            price = expit((test @ param[:-4])[:, None] + np.r_[3 * param[-4:], 0])
            tag = {"current": "aragonite", "material": "stock", "direct": "stage"}[k]
            new(tag)[b] = (p[b] * price).sum(1)
    return result


def force(z, reports, key):
    live = z["live"]
    x = z["x"][:, 0].copy()
    old = z["x"][:, 1]
    hp = x[:, :, 5] / 100
    armor = x[:, :, 6] > 0
    kit = z["kit"]
    rifle = kit[:, :, 6:10].sum(2) > 0
    cost = x[:, :, 7] / 4800
    body = (0.36 + 0.20 * hp + 0.14 * armor + 0.10 * rifle + 0.20 * cost.clip(0, 1.25)) * live
    n = len(body)
    index = np.arange(n)
    peer = np.where(live, rotate(live), SLOT)
    shift = x[:, :, :3] - old[:, :, :3]
    age = z["activity"]
    gate = z["seen"][:, 0]
    if key == "swap":
        x[:, :, 3:5] = x[index[:, None], peer, 3:5]
        shift = shift[index[:, None], peer]
        age = age[index[:, None], peer]
    if key == "earlier":
        x[:, :, 3:5] = old[:, :, 3:5]
        gate = z["seen"][:, 1]
    if key == "fixed":
        shift *= 0
    if key == "rewind":
        shift = -shift
    viable = live[:, :, None] & live[:, None, :] & (SIDE[:, None] != SIDE)
    target = x[:, :, :3] + shift
    d = np.linalg.norm(target[:, :, None] - target[:, None], axis=-1)
    nearby = np.exp(-d / 450)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0) & (kit[:, :, 12] >= 4)
    angle = degrees(x)
    align = np.exp(-angle / 6)
    recent = np.exp(-age[:, :, 0] / 9)
    hit = np.exp(-age[:, :, 2] / 8)
    shot = np.exp(-age[:, :, 1] / 8)
    velocity = np.linalg.norm(shift, axis=-1) / 60
    if key == "rotate":
        reports = reports[index[:, None], :, peer].transpose(0, 2, 1, 3, 4)
    cue = reports[:, :2, :, :, :].max(1)
    response = cue[..., 1] + cue[..., 2]
    if key == "silent":
        response *= 0
    # Physical surrogate of unopposed pressure, damped by readiness and
    # movement and increased after a shot or damage. No observed hits after read.
    aim = (0.16 + 0.84 * ready) * (0.77 + 0.23 * np.exp(-velocity))
    lane = gate * (0.13 + 0.80 * align) + (0.20 * align + 0.15 * nearby + 0.05 * response).clip(0, 0.5)
    threat = viable * lane * (aim * (1 + 0.18 * recent + 0.35 * shot))[:, :, None]
    reply = threat.transpose(0, 2, 1)
    support = (threat.sum(1)[:, :, None] - reply).clip(0, 1)
    danger = (threat * (1 - 0.72 * reply.clip(0, 1)) * (1 - 0.55 * support)).max(1)
    danger = (danger * (1 + 0.35 * hit + 0.2 * (1 - hp))).clip(0, 1) * live
    return body, danger


def economy(z, body, danger):
    x = z["x"][:, 0]
    kit = z["kit"]
    live = z["live"]
    size = side(live)
    pop = size.sum(1)
    hp = x[:, :, 5] / 100
    armor = x[:, :, 6] > 0
    cost = x[:, :, 7] / 5000
    a = gap(size)
    t = 115 - z["sec"]
    short = np.exp(-t / 17)
    dist = z["dist"][:, 0]
    reach = np.exp(-dist / 825)
    held = kit[:, :, 0] > 0
    carrier = (held[:, None] * dist).sum(2)
    near = held.any(1) * np.exp(-carrier.min(1) / 450)
    rush = ((kit[:, :, 12] == 3) & held).any(1)
    deny = expit((3.2 + carrier.min(1) / 230 - t) / 2) * held.any(1)
    # Estimate reach weighted by how much of each team is likely to stay available.
    exposed = body * danger
    safe = body - 0.3 * exposed
    attack = (safe[:, None, :5] * reach[:, :, :5]).sum(2)
    defend = (safe[:, None, 5:] * reach[:, :, 5:]).sum(2)
    tilt = attack + 2 * np.exp(-carrier / 825)
    p = expit(2 * gap(tilt))
    focus = p[:, None] * reach[:, 0] + (1 - p[:, None]) * reach[:, 1]
    space = attack - defend
    lead = p * space[:, 0] + (1 - p) * space[:, 1]
    routes = focus * body
    gaploss = dot(exposed)
    capacity = gap(side(body) / size)
    strength = side(body)
    material = np.c_[
        a,
        a / pop,
        size == 1,
        gap(strength),
        gap(strength) / strength.sum(1),
        capacity,
        dot(hp * live),
        dot(cost * live),
        dot(armor * live),
        gap(side(hp) / size),
        gap(side(cost * live) / size),
        dot(kit[:, :, 6]),
    ]
    site = np.c_[short, deny, short * ~held.any(1), near * short, near, lead, lead * short, lead * near, rush]
    action = np.c_[gaploss, gaploss / pop, dot(danger * routes)]
    return material, site, action


def intervention(z, body, danger):
    # Pair-major then trade. Only the victim and, on trade branches,
    # the initial killer are removed. A trade on a last defender is impossible.
    attacker = np.repeat(A, 2)
    victim = np.repeat(B, 2)
    trade = np.arange(100) % 2
    live = z["live"]
    left = side(live)
    point = 2 * (victim >= 5).astype(int) + trade
    removed = (victim[:, None] == SLOT) | ((attacker[:, None] == SLOT) & (trade[:, None] == 1))
    # Compute first-order changes in force and access at fixed contested site.
    size = left[:, None, :] - removed.reshape(100, 2, 5).sum(2)[None]
    side_power = side(body)
    new_power = side_power[:, None, :] - np.stack([body[:, g] @ removed[:, g].T for g in (T, ~T)], 2)
    net = (new_power[:, :, 0] - new_power[:, :, 1]) / new_power.sum(2).clip(0.25)
    old = gap(side_power) / side_power.sum(1)
    carrier = z["kit"][:, :, 0]
    reach = np.exp(-z["dist"][:, 0] / 825)
    tilt = (reach[:, :, :5] * (body + 2 * carrier)[:, None, :5]).sum(2)
    p = expit(2 * gap(tilt))
    important = (p[:, None] * reach[:, 0] + (1 - p[:, None]) * reach[:, 1]) * body
    one = np.eye(4)[point]
    base = np.broadcast_to(3 * one, (*net.shape, 4))
    minimal = np.stack([size[:, :, 0] == 0, size[:, :, 1] == 0, net - old[:, None]], 2) * 3

    # Side state at fixed survivor count, standardized by hand to keep
    # rare inventory interactions under shrinkage.
    def loss(a):
        return (a * SIGN) @ removed.T

    pos = np.stack([loss(body), loss(important), loss(carrier), loss(danger * body)], 2) * 2
    effects = np.concatenate([base, minimal, pos], 2)
    return np.pad(effects, ((0, 0), (0, 1), (0, 0)))


def match(z):
    pair = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    target = 2 * pair.argmax(1) + z["trade"]
    return np.where(pair.any(1), target, 100)


def prices(z, cv, f, x, effects, ev, reg=125):
    n = len(x)
    out = {}

    def add(k):
        return out.setdefault(k, np.zeros(n))

    q = f["direct_edges"]
    dist = complete(q)
    rows = np.arange(n)
    live = z["live"]
    peer = np.where(live, rotate(live), SLOT)
    pair = peer[:, A] * 5 + peer[:, B] % 5
    shuffled = q[rows[:, None], pair]
    valid = (live[:, A] & live[:, B]).reshape(n, 2, 25)
    uniform = q.reshape(n, 2, 25, 2).sum(2, keepdims=True) * valid[..., None] / valid.sum(2, keepdims=True)[..., None]
    uniform = uniform.reshape(n, 50, 2)

    def side_law(a):
        return a.reshape(n, 2, 25, 2).sum(2)

    np.testing.assert_allclose(side_law(q), side_law(shuffled), atol=1e-7)
    np.testing.assert_allclose(side_law(q), side_law(uniform), atol=1e-7)
    ignore = q.copy()
    ignore[:, :, 0] += q[:, :, 1]
    ignore[:, :, 1] = 0
    legal = np.where((side(live)[:, SIDE[B]] == 1)[:, :, None], ignore, q)
    weights = dict(
        shuffle=complete(shuffled),
        uniform=complete(uniform),
        ignore=complete(ignore),
        legal=complete(legal),
        race=complete(f["race_edges"]),
    )
    np.testing.assert_allclose(dist.sum(1), 1)
    assert dist.min() > -1.0e-5
    for train, test in zip(*cv, strict=True):
        g = standard(x, train)
        y = z["win"][train]
        add("power")[test] = expit(g[test] @ logistic(g[train], y, penalty=reg))
        for k, ncol in [("coarse", 2), ("exchange", 4), ("balance", 7), ("named", 11)]:
            branch = effects[rows[train], ev[train], : max(4, ncol)]
            held = effects[test, :, : max(4, ncol)]
            if k == "coarse":
                branch = branch.reshape(-1, 2, 2).sum(2)
                held = held.reshape(-1, 101, 2, 2).sum(3)
            theta = logistic(np.c_[g[train], branch], y, penalty=reg)
            term = (g[test] @ theta[:-ncol])[:, None] + held @ theta[-ncol:]
            price = expit(term)
            add(k)[test] = (price * dist[test]).sum(1)
            if k == "named":
                for key, w in weights.items():
                    add(key)[test] = (price * w[test]).sum(1)
    out["pooled"] = (out["named"] + out["exchange"]) * 0.5
    return out


def controls(z, body, danger, power):
    # Isolate site, timer, side and individual assignment changes, while
    # keeping the same response estimates and logistic regularization.
    m, s, a = economy(z, body, danger)
    assert s.shape[1] == 9
    no_clock = np.c_[m, s[:, [4, 5, 7, 8]], a]
    no_route = np.c_[m, s[:, [0, 2, 8]], a[:, :2]]
    no_pair = np.c_[m, s[:, [0, 1, 2, 4, 5, 8]], a]
    stripped = z["kit"].copy()
    stripped[:, :, 0] = 0
    stripped[:, :, 12] = np.where(stripped[:, :, 12] == 3, 0, stripped[:, :, 12])
    no_bomb = np.column_stack(economy(dict(z, kit=stripped), body, danger))
    left = z["dist"].copy()
    left[:, 0, :, 5:] = left[:, 0, ::-1, 5:].copy()
    mirror = np.column_stack(economy(dict(z, dist=left), body, danger))
    hold = z["kit"].copy()
    live = z["live"]
    peer = np.where(live, rotate(live), SLOT)
    index = np.arange(len(live))[:, None]
    for j in (0, 12):
        hold[:, :, j] = hold[index, peer, j]
    moved = np.column_stack(economy(dict(z, kit=hold), body, danger))
    assert np.isfinite(power).all()
    return dict(no_clock=no_clock, no_route=no_route, no_pair=no_pair, no_bomb=no_bomb, mirror=mirror, moved=moved)


def sections(z, frame, p, rows):
    # Heterogeneity checks are exploratory and use only current inputs.
    left = 115 - z["sec"]
    live = z["live"]
    parity = gap(side(live)) == 0
    hit = z["seen"][:, 0].any((1, 2))
    for key, v in [
        ("urgent", left <= 20),
        ("time", left > 20),
        ("parity", parity),
        ("uneven", ~parity),
        ("clear", hit),
        ("blocked", ~hit),
    ]:
        q = {
            k: p[k][v]
            for k in ("named", "power", "aragonite", "exchange", "no_action", "mirror", "no_pair", "no_clock")
        }
        assess(rows, dict(r=z["r"][v]), frame.iloc[v], "strict", key, z["win"][v], q, ["named", "power"])


def calls(z, frame, p, rows):
    pred = p["named"]
    old = p["aragonite"]
    for edge in (0.0, 0.05, 0.1):
        ids = np.flatnonzero(((pred > 0.5) != (old > 0.5)) & (abs(pred - old) >= edge))
        b = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(b):
            continue
        ahead = pred > 0.5
        ok = z["win"] == ahead
        lead = z["lag"] <= 128
        aim = np.where(ahead, pred, 1 - pred)
        rows.append(
            dict(
                split="strict",
                scope="first_crossing",
                task="changed_side",
                n=len(b),
                model="named",
                ref="aragonite",
                forecast=aim[b].mean(),
                observed=ok[b].mean(),
                cut=edge,
                eligible=len(np.unique(z["r"])),
                hits=ok[b].sum(),
                miss=(~ok[b]).sum(),
                next_kill=lead[b].sum(),
                traded=z["trade"][b].sum(),
            )
        )
        if edge == 0.05:
            for hit in [True, False]:
                sample = b[ok[b] == hit]
                if len(sample):
                    i = sample[abs(pred[sample] - old[sample]).argmax()]
                    rec = frame.iloc[i]
                    print(
                        "example",
                        rec.pair,
                        rec["map"],
                        rec["round"],
                        z["tick"][i],
                        "old",
                        old[i],
                        "new",
                        pred[i],
                        "T won",
                        z["win"][i],
                        "src,dst,lag",
                        z["src"][i],
                        z["dst"][i],
                        z["lag"][i],
                        "trade",
                        z["trade"][i],
                        flush=True,
                    )


def main():
    start = time.monotonic()
    z = load()
    y = labels(z)
    d = development()[0]
    frame = d.iloc[z["r"]]
    x, strength, focus = state(z)
    reports = cues(z)
    forms = {"current": design(z), "material": x}
    for k in ("direct", "wrong", "lag", "still", "mute", "ear"):
        add = pressure(z, strength, focus, reports, k)
        forms[k] = np.c_[x, add]
    for key in ("swap", "earlier", "fixed", "rewind", "rotate", "silent", "full"):
        body, danger = force(z, reports, key)
        m, s, a = economy(z, body, danger)
        forms[key] = np.c_[m, s, a]
    power = forms.pop("full")
    forms.update(controls(z, body, danger, power))
    forms["units"] = m
    forms["no_action"] = np.column_stack(economy(z, body, np.zeros_like(danger))[:2])
    effects = intervention(z, body, danger)
    ev = match(z)
    np.testing.assert_allclose(effects[np.arange(len(y)), ev, :4], 3 * y[:, :4])
    rows = []
    print("features", round(time.monotonic() - start, 2), flush=True)
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(GPU, z, s)
        p = fit(z, cv, f, forms, y)
        p.update(prices(z, cv, f, power, effects, ev))
        if s == "strict":
            with np.load(OUT / "aragonitescore-review-local.npz") as old:
                np.testing.assert_allclose(old["win"], p["aragonite"], atol=1e-8)
            calls(z, frame, p, rows)
            sections(z, frame, p, rows)
        assert all(np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in p.values())
        assess(rows, z, frame, s, "win", z["win"], p, ["stage", "direct", "power", "exchange", "named"])
        print(
            s,
            round(time.monotonic() - start, 2),
            {k: round(float(((v - z["win"]) ** 2).mean()), 7) for k, v in p.items()},
            flush=True,
        )
    pd.DataFrame(rows).to_csv(ROWS, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
