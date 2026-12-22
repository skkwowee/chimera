"""Selenite. Does the teammate who can cover the likely attacker matter?

Spectator only, development only. Quartz clocks with a one-player lead
250 ms after a gun kill and no subsequent death yet. Every clock counts,
including no current screen or no later contact. Features use both teams
up to the clock. Screen is estimated from geometry, smoke, flash,
scope and field of view. No perception or intent is inferred.

Primary endpoint: leading side loses the next unique casualty in 5s
without a unique opposing casualty immediately next within another 2s
(Unanswered). Death by any cause counts. Tie on first or no death is
a negative, tie on second never restores. Trade requires opposing gun
kills with the second victim the first killer. Earlier round ends censor
no rows. Held team and tournament refits, strict also excludes map.

Hypothesis: another player's ability to aim at exactly the threatening
rival forecasts lasting losses better than pooled cover or rotating
that rival among survivors. Include reciprocal threats and how far
each player is from reinforcing a site. Anonymous radar boxes provide
access estimates, not actual C4 location or any future plant outcome.
Fit candidate ridge with one shared set of weights across both sides.
Pool by summing raw linear forecasts before clipping side probabilities.
The separately fitted candidate probabilities are marginal scores and
not used as a normalized distribution. Team win bridge uses a fixed
+.20 win probability prior per projected net lasting casualty in favor.
Fit team ridge to the residual on training data only. This is a linear
prior on weights, not a learned stack or an estimate of causal effects.
Use unbounded raw net forecasts in the prior. Score clipped forecasts.
Countercheck with next death alone and direct pooled controls.

Exploratory objective models. State includes economies, HP, numbers,
round time and plant flag. Clock adds elapsed plant time and defuse
status. Timed adds peak and summed route access per team to both
sites sorted by T pressure, scaled by elapsed time and plant flag.
Linear uses straight distance. Focus uses the T-heavy site or
post-plant proximity to known planter coordinates. Physical combines
Timed and Focus. Hazard adds aggregate incoming threats, Duty their
alignment with objective position. Local uses projected attrition
weighted by relative site access as a prior on Physical. The fixed
and shuffled comparisons respectively ignore position and rotate
it among live teammates. These tests followed the initial comparisons. For the Link model
hold target risk fixed and pair it with the most threatening enemy's
estimated coverage. Wrong rotates only the rival used when looking
up cover from other active allies, preserving risk and pooled cover.
Stale uses the kill-time cover and zero change. Damage information
on both sides up to the forecast is available in this spectator test.
First_loss uses first casualty risk regardless of restoration.
Timing covers a 16 tick interval in addition to the 5s forecast.

Gain means decreased Brier or observed minus predicted for first calls.
Pointwise intervals resample series with predictions fixed. Secondary
analyses exploratory. First calls use earliest crossing per round, ties
by score then slot. Lead is seconds to next casualty, not to its reply.
Danger alerts predict eventual loss. Their lead metrics count correct
calls with a unique next death within 5s only (timed), regardless of
which side suffers it. Other correct calls remain in the denominator.
Printed slots one based. T 1..5 and CT 6..10. Zero/999 denote absent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import OUT, development
from pairpaths16 import graph
from quartzview16 import cohort, labels
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def outcomes(d, t, deaths):
    old = labels(d, t, deaths)
    n = len(t["r"])
    victim, source, responder, next_victim = np.full((4, n), -1)
    lag, delay = np.full((2, n), 999)
    back = np.zeros(n, bool)
    for k, r in enumerate(t["r"]):
        l, h = np.searchsorted(deaths[:, 0], [r, r + 1])
        seq = deaths[l:h]
        seq = seq[seq[:, 1] > t["tick"][k]]
        if not len(seq) or seq[0, 1] - t["tick"][k] > 320 or (seq[:, 1] == seq[0, 1]).sum() != 1:
            continue
        _, when, i, j, gun, _, _ = seq[0]
        if j < 0:
            continue
        assert t["live"][k, j]
        victim[k], source[k], lag[k] = j, i, when - t["tick"][k]
        if len(seq) < 2 or (seq[:, 1] == seq[1, 1]).sum() != 1 or seq[1, 1] - when > 128:
            continue
        _, when2, q, b, g2, _, _ = seq[1]
        if b < 0 or b // 5 == j // 5:
            continue
        responder[k], next_victim[k], delay[k] = q, b, when2 - when
        back[k] = bool(gun and g2 and i == b and q >= 0 and q // 5 == j // 5 and j != q)
    person = victim[:, None] == np.arange(10)
    lasting = person & (delay[:, None] > 128)
    trade = person & back[:, None]
    t.update(who=victim, source=source, next_victim=next_victim, responder=responder, lagall=lag, delay=delay)
    side = t["friends"]
    team = dict(
        win=~old["loss"],
        equal=old["any"],
        unanswered=old["unrecovered"],
        trade=t["traded"],
        extend=(lasting & ~side).any(1),
    )
    for key, mat in zip(("equal", "unanswered", "trade"), (person, lasting, trade), strict=True):
        np.testing.assert_array_equal((mat & side).any(1), team[key])
    return team, np.stack([person, lasting, trade], 2).astype(float)


def approach(d, t):
    path = Path.home() / ".awpy"
    config = json.loads((path / "maps/map-data.json").read_text())
    z = t["x"][:, 1, :, :3]
    out = np.zeros((len(z), 10, 2, 2))
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tree, adj = graph(path / "navs" / f"de_{name}.json")
        for s, nodes in enumerate(sites(name, tree.data, config["de_" + name])):
            dist, _ = routes(tree, adj, nodes, z[ix])
            out[ix, :, s] = np.exp(-dist / 850)
    return out * t["live"][:, :, None, None]


def roll(live):
    order = np.tile(np.arange(10), (len(live), 1))
    for k in range(len(live)):
        for side in (0, 1):
            ids = np.flatnonzero(live[k] & (np.arange(10) // 5 == side))
            order[k, ids] = np.roll(ids, 1)
    return order


def design(t, z):
    x = t["x"][:, 1]
    o = t["x"][:, 0]
    n = len(x)
    u = np.arange(n)
    h = t["friends"]
    v = t["live"]
    e = v & ~h
    slot = np.arange(10)
    sides = slot[:, None] // 5 == slot[None, :] // 5
    same = v[:, None, :] & sides & ~np.eye(10, dtype=bool)
    opp = v[:, None, :] & ~sides
    size = t["size"]
    is_t = t["i"] < 5
    plant = x[u, t["i"], 13] > 0
    clock = t["seconds"] / 100
    time_t = np.where(is_t, 1, -1)
    hurt = (o[..., 5] - x[..., 5]) / 100
    hp = x[..., 5] / 100
    equip = x[..., 7] / 5000
    speed = np.linalg.norm(x[..., :3] - o[..., :3], axis=-1) / 60
    firing = t["own"][:, :, 1].sum(2) > 0
    ready = (x[..., 8] > 0) & (x[..., 9] == 0) & (x[..., 14] <= 0)

    def total(w, m):
        return (w * m).sum(1)

    def peak(w, m):
        return (w * m).max(1)

    def pool(w):
        return np.c_[total(w, h), total(w, e)]

    def both(w):
        return np.c_[total(w, h), total(w, e), peak(w, h), peak(w, e)]

    def byside(w):
        return np.where(h, total(w, h)[:, None], total(w, e)[:, None])

    state = np.c_[
        np.ones(n),
        is_t,
        plant,
        clock,
        clock**2,
        (clock * ~plant) * time_t,
        plant * time_t,
        size == 2,
        size == 3,
        size == 4,
        plant * (size == 2),
        plant * (size == 3),
        plant * (size == 4),
        pool(hp),
        pool(equip),
        pool(x[..., 6] / 100),
        pool(ready),
        pool(firing),
        pool(hurt),
        pool(x[..., 14] > 0),
        pool(speed),
        pool(t["own"][:, :, 0].sum(2) > 0),
        hp[u, t["i"]],
        equip[u, t["i"]],
    ]
    # Sort sites by strongest live T approach. Include CT access to
    # the same site as well as raw T and CT positioning.
    attack = z[:, :5].sum(1)
    order = np.argsort(-attack, axis=1, kind="stable")
    z = np.take_along_axis(z, order[:, None, :], axis=2)
    site = []
    for w in z.transpose(2, 0, 1):
        advantage = peak(w, h) - peak(w, e)
        surplus = total(w, h) - total(w, e)
        site.extend([both(w), advantage * plant, surplus * plant, advantage * clock, surplus * clock])
    site = np.column_stack(site)
    g = t["geom"]
    d = g[:, 1, :, :, 0]
    prior = g[:, 0, :, :, 3] > 0
    screen = g[:, 1, :, :, 3] > 0
    line = (g[:, 1, :, :, 1] > 0) & (g[:, 1, :, :, 2] == 0)
    strength = g[:, 1, :, :, 4]

    def reverse(w):
        return w.swapaxes(1, 2)

    inbound = reverse(screen) & opp
    outbound = screen & opp
    contact = np.column_stack(
        [
            both(w.sum(2))
            for w in (
                inbound,
                outbound,
                inbound & outbound,
                inbound & ~reverse(prior),
                reverse(prior) & opp & ~inbound,
                line & opp,
            )
        ]
    )
    exposure = np.column_stack(
        [
            both((w * opp).max(2))
            for w in (strength, reverse(strength), reverse(strength) * inbound, strength * outbound, d)
        ]
    )

    # Candidate i, enemy j. A teammate k may cover j. k cannot be i.
    def pair(at):
        geo = g[:, at]
        aimed = geo[:, :, :, 4]
        view = geo[:, :, :, 3]
        clear = geo[:, :, :, 1] - geo[:, :, :, 2]
        near = geo[:, :, :, 0]
        available = (
            (1 + ready[:, :, None]) / 2
            if at == 1
            else (1 + ((o[..., 8] > 0) & (o[..., 9] == 0) & (o[..., 14] <= 0))[:, :, None]) / 2
        )
        pressure = available * (0.5 + 0.5 * near) * (0.1 + 0.9 * aimed) * (0.1 + 0.2 * clear + 0.7 * view)
        incoming = reverse(pressure) * opp

        # Max of same-target allies and count already seeing j.
        def teammate(w):
            return np.max(same[:, :, :, None] * w[:, None, :, :], axis=2) * opp

        cover = teammate(pressure)
        glimpse = teammate(view)
        packed = teammate(near)
        return incoming, cover, glimpse, packed

    risk, cover, seen, packed = pair(1)
    oldrisk, oldcover, oldseen, oldpacked = pair(0)

    def maxe(w):
        return w.max(2)

    count = opp.sum(2)
    common = np.stack(
        np.broadcast_arrays(
            np.ones_like(hp),
            h,
            plant[:, None],
            clock[:, None],
            slot < 5,
            count / 5,
            1 / count,
            t["i"][:, None] == slot,
            hp,
            equip,
            x[..., 6] / 100,
            speed,
            hurt,
            ready,
            firing,
            t["own"][:, :, 0].sum(2) > 0,
            byside(hp),
            byside(equip),
            byside(hurt),
            byside(firing),
            z[:, :, 0],
            z[:, :, 1],
            byside(z[:, :, 0]),
            byside(z[:, :, 1]),
            maxe(same * d),
            maxe(d * opp),
            maxe(opp * strength),
            maxe(opp * reverse(strength)),
            maxe(inbound * reverse(strength)),
            maxe(outbound * strength),
            inbound.sum(2),
            outbound.sum(2),
            (inbound & outbound).sum(2),
            (reverse(prior) & opp).sum(2),
            (prior & opp).sum(2),
            (line & opp).sum(2),
            maxe(risk),
            risk.sum(2),
            maxe(oldrisk),
            maxe(cover),
            cover.sum(2),
            maxe(oldcover),
            seen.sum(2),
            oldseen.sum(2),
            maxe(packed),
            maxe(inbound * reverse(d)),
            maxe(inbound * reverse(strength)) * (1 - hp),
        ),
        2,
    )
    order = roll(v)

    def assign(r, c, s, p, lagcover, lagseen):
        enemy = r.argmax(2)

        def pick(a):
            return np.take_along_axis(a, enemy[:, :, None], axis=2)[:, :, 0]

        return np.stack(
            [
                pick(c),
                pick(s),
                pick(p),
                maxe(r * c),
                maxe(r * s),
                maxe(inbound * ~s.astype(bool)),
                maxe(r * (1 - c)),
                maxe(r * (1 - s)),
                maxe(r * (1 - p)),
                maxe(r * (c - lagcover)),
                maxe(r * (s - lagseen)),
            ],
            2,
        )

    def swap(w):
        return np.take_along_axis(w, order[:, None, :], axis=2)

    extra = dict(
        link=assign(risk, cover, seen, packed, oldcover, oldseen),
        wrong=assign(risk, swap(cover), swap(seen), swap(packed), swap(oldcover), swap(oldseen)),
        stale=assign(risk, oldcover, oldseen, oldpacked, oldcover, oldseen),
    )
    direct = np.c_[state, site, contact, exposure]
    return dict(state=state, access=np.c_[state, site], direct=direct), common, extra


def objective(d, t, z, base, extra):
    """Post-hoc test of spatial concentration after observing access gain.
    Use the actual plant tick and approximate planter position only
    on planted clocks. Else sort the two sites by living T access.
    Mismatch uses CT access to the lower T-pressure box. Duty measures whether the
    same individual with important local access is also threatened.
    Peer rotates threat across living teammates. Diffuse replaces
    pressure by its within-side average. Signed terms favor the lead.
    """
    from history16 import DEST

    x = t["x"][:, 1]
    v = t["live"]
    n = len(x)
    seconds = np.zeros(n)
    planted = x[np.arange(n), t["i"], 13] > 0
    xyz = np.zeros((n, 3))
    for (s, m), ix in d.iloc[t["r"]].groupby(["series", "demo"]).indices.items():
        ids = ix[planted[ix]]
        if not len(ids):
            continue
        key = f"{s}_{m}"
        rn = d["round"].to_numpy()[t["r"][ids]] - 1
        with np.load(OUT / "smokecenters_local" / f"{key}.npz") as f:
            start = f["rounds"][rn, 0]
        event = np.load(DEST / "clock_local" / f"{key}.npy")[rn]
        delta = t["tick"][ids] - start - event[:, 0]
        assert np.isfinite(event).all() and (delta >= 0).all()
        seconds[ids] = delta / 64
        xyz[ids] = event[:, 1:]
    t["planted"] = planted
    t["age"] = seconds
    focus = z[:, :5].sum(1).argmax(1)
    access = z[np.arange(n), :, focus]
    opposite = z[np.arange(n), :, 1 - focus]
    sign = np.where(t["i"] < 5, 1.0, -1.0)
    age = seconds / 20
    tap = (v[:, 5:] & (x[:, 5:, 12] > 0)).any(1)
    assert not (tap & ~planted).any()
    urgency = np.c_[age, sign * age, sign * age**2, sign * tap, sign * planted * (t["size"] == 2)]
    base["clock"] = np.c_[base["state"], urgency]
    base["timed"] = np.c_[base["access"], urgency]
    # Tighten the landmark postplant to observed planter XYZ. Off-site
    # control always uses CT distance to the lower T-pressure radar
    # box, which can coincide with the plant after a rotation.
    dist = np.linalg.norm(x[:, :, :3] - xyz[:, None], axis=2)
    access = np.where(planted[:, None], np.exp(-dist / 650) * v, access)
    ts = np.arange(10) < 5
    near = v & ts
    ct = v & ~ts
    t["access"] = access

    def contest(w):
        a = access[:, :5].max(1)
        b = w[:, 5:].max(1)
        count = access[:, :5].sum(1) - w[:, 5:].sum(1)
        diff = a - b
        return np.c_[
            sign * diff,
            sign * count,
            sign * a,
            sign * b,
            sign * age * b,
            sign * planted * diff,
            sign * planted * count,
            sign * (a * b),
            sign * count * diff,
            sign * count * (t["seconds"] / 100),
            sign * (b > 0.8) * planted,
        ]

    base["focus"] = np.c_[base["clock"], contest(access)]
    base["mismatch"] = np.c_[base["clock"], contest(opposite)]
    base["physical"] = np.c_[base["timed"], contest(access)]
    # Guard against fitting the same direction as pressure. Include
    # comparable role-by-side marginal controls in every variant.
    danger = extra["link"][:, :, 7]
    other = extra["link"][:, :, 6]

    def sidepool(w, m):
        return np.c_[(w * m).sum(1), (w * m).max(1)]

    marker = np.column_stack([sidepool(w, m) for w in (danger, other) for m in (near, ct)])
    foundation = np.c_[base["physical"], marker]
    base["hazard"] = foundation
    perm = roll(v)

    def penalty(w, name):
        if name == "peer":
            w = np.take_along_axis(w, perm, axis=1)
        elif name == "diffuse":
            w = np.where(ts, ((w * near).sum(1) / near.sum(1))[:, None], ((w * ct).sum(1) / ct.sum(1))[:, None])
        # Larger danger for the single closest player if no nearby
        # substitute. Signed excess and both side totals.
        out = []
        for side in (near, ct):
            local = access * side
            step = np.sort(local, axis=1)[:, -2]
            only = (local - step[:, None]).clip(min=0)
            out.append(np.c_[(local * w).sum(1), (local * w).max(1), (only * w).sum(1)])
        return np.c_[*out, (out[0] - out[1]) * sign[:, None]]

    for name in ("duty", "peer", "diffuse"):
        base[name] = np.c_[foundation, penalty(danger, name), penalty(other, name)]


def leverage(t, base, p, actor_x, xx, xy, splits, g, blocks, solve, win, variant):
    """Exploratory bridge on the objective-aware team model.
    Cost of losing a player is .20 plus .20 times their centered access
    (range -1..1). A cyclic swap keeps each side's total cost fixed.
    The fixed case ignores spatial value. No realized outcome selects who
    matters or which team gets the prior. Refit on outer training only.
    """
    h = t["friends"]
    v = t["live"]
    e = v & ~h
    b = base["physical"]
    z = t["access"]
    sign = e.astype(float) - h.astype(float)
    center = z.copy()
    for side in (h, e):
        center -= side * ((side * z).sum(1) / side.sum(1))[:, None]
    peer = np.take_along_axis(center, roll(v), axis=1)
    assert np.allclose((center * h).sum(1), 0) and np.allclose((center * e).sum(1), 0)
    cost = sign[:, :, None] * (1 + np.stack([0 * center, center, peer], axis=2))
    value = np.einsum("nik,nij->nkj", cost, actor_x)
    bxx = blocks(b, b, g)
    by = blocks(b, win[:, None].astype(float), g)
    bx = blocks(b, value.reshape(len(b), -1), g)
    for split, fold in splits.items():
        out = np.zeros((len(b), 3))
        for tr, te in fold:
            ids = te[g]
            w = 0.20 * solve(xx[tr].sum(0), xy[tr].sum(0), 24)[:, int(variant != "first_loss")]
            adjustment = bx[tr].sum(0).reshape(b.shape[1], 3, -1) @ w
            beta = solve(bxx[tr].sum(0), by[tr].sum(0) - adjustment, 25)
            out[ids] = b[ids] @ beta + value[ids] @ w
        if variant != "link":
            p[split]["local_" + variant] = dict(win=out[:, 1])
            continue
        for name, score in zip(("fixed", "local", "shuffled"), out.T, strict=True):
            p[split][name] = dict(win=score)


def fit(d, t, team, actor, base, common, extra):
    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    splits = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for folds in splits.values():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in folds), np.ones(len(ix)))
    a, j = np.where(t["live"])
    h = t["friends"]
    e = t["live"] & ~h

    def sumby(x, m):
        return np.einsum("nij,ni->nj", x, m)

    def pooled(x):
        return np.c_[sumby(x, h), sumby(x, e)]

    def blocks(x, y, g):
        idx = np.argsort(g, kind="stable")
        return np.stack([x[q].T @ y[q] for q in np.split(idx, np.searchsorted(g[idx], np.arange(1, len(ix))))])

    def solve(xx, xy, reg):
        return np.linalg.solve(xx + np.diag(np.r_[0.0, np.full(len(xx) - 1, reg)]), xy)

    truth = np.column_stack(list(team.values())).astype(float)
    p = {k: {} for k in splits}
    role = {k: {} for k in splits}
    # Shared geometry without assignment is strong. Pool it directly
    # as a control for replacing that regression with an actor model.
    B = base["direct"]
    base["pool"] = np.c_[B, pooled(common[:, :, 24:])]
    base["aggregate"] = np.c_[base["pool"], pooled(extra["link"])]
    for name, x in base.items():
        model = ridge(x, truth, r >= 0, g, splits, 25, True)
        for split in splits:
            p[split][name] = dict(zip(team, model[split].T, strict=True))
    bxx = blocks(B, B, g)
    bxy = blocks(B, truth[:, 0, None], g)
    for name, values in dict(plain=None, **extra).items():
        x = common if values is None else np.concatenate([common, values], 2)
        xx = blocks(x[a, j], x[a, j], g[a])
        xy = blocks(x[a, j], actor[a, j], g[a])
        leverage(t, base, p, x, xx, xy, splits, g, blocks, solve, team["win"], name)
        if name == "link":
            leverage(t, base, p, x, xx, xy, splits, g, blocks, solve, team["win"], "first_loss")
        diff = sumby(x, e) - sumby(x, h)
        bx = blocks(B, diff, g)
        for split, folds in splits.items():
            yhat = np.zeros_like(actor)
            bridge = np.zeros((len(r), 2))
            for tr, te in folds:
                ids = te[g]
                w = solve(xx[tr].sum(0), xy[tr].sum(0), 24)
                yhat[ids] = (x[ids] @ w) * t["live"][ids, :, None]
                # Fit each residual to the common B design. The train
                # subset defines both w and all residual normal equations.
                prior = 0.20 * w[:, :2]
                residual = bxy[tr].sum(0) - bx[tr].sum(0) @ prior
                b = solve(bxx[tr].sum(0), residual, 25)
                bridge[ids] = B[ids] @ b + diff[ids] @ prior
            summed = sumby(yhat, h)
            p[split][name] = dict(
                win=bridge[:, 1],
                equal=summed[:, 0],
                unanswered=summed[:, 1],
                trade=summed[:, 2],
                extend=sumby(yhat, e)[:, 1],
            )
            p[split][name + "_first"] = dict(win=bridge[:, 0])
            role[split][name] = yhat.clip(0, 1)
    for models in p.values():
        for outcomes in models.values():
            for key, score in outcomes.items():
                outcomes[key] = score.clip(0, 1)
    return p, role


def evaluate(d, t, team, actor, p, role, rows):
    r = t["r"]
    n = len(r)
    order = first(r, t["tick"], np.zeros(n), r >= 0)
    f = np.zeros(n, bool)
    f[order] = True
    live = t["live"]
    opp = np.arange(10)[:, None] // 5 != np.arange(10)[None, :] // 5
    view = (t["geom"][:, 1, :, :, 3] > 0) & opp & live[:, None, :] & live[:, :, None]
    views = view.any((1, 2))
    mask = dict(all=r >= 0, first=f, visible=views, blind=~views)
    primary = [
        ("link", "plain"),
        ("link", "wrong"),
        ("link", "stale"),
        ("link", "direct"),
        ("link", "aggregate"),
        ("link", "link_first"),
        ("access", "state"),
        ("direct", "access"),
        ("pool", "direct"),
        ("aggregate", "pool"),
    ]
    for scope, sel in mask.items():
        ci = bootstrap(d, r[sel])
        for split, models in p.items():
            if scope != "all" and split != "strict":
                continue
            for model, ref in primary:
                if scope != "all" and (model, ref) not in (("link", "plain"), ("link", "wrong"), ("link", "direct")):
                    continue
                for label, truth in team.items():
                    if label not in models[ref]:
                        continue
                    if (scope != "all" or split == "maps") and label not in ("win", "unanswered"):
                        continue
                    old = models[ref][label][sel]
                    score = models[model][label][sel]
                    y = truth[sel]
                    loss = (score - y) ** 2
                    baseline = (old - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="score",
                            model=model,
                            ref=ref,
                            label=label,
                            n=len(y),
                            hits=y.sum(),
                            pred=score.mean(),
                            rate=y.mean(),
                            brier=loss.mean(),
                            baseline=baseline.mean(),
                            **ci(baseline - loss),
                        )
                    )
            if scope != "all":
                continue
            for ref in ("plain", "wrong", "stale"):
                for k, label in enumerate(["equal", "unanswered", "trade"]):

                    def loss(q, k=k):
                        return (((q[:, :, k] - actor[:, :, k]) ** 2) * t["friends"]).sum(1)

                    actual = loss(role[split]["link"])
                    other = loss(role[split][ref])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="actor",
                            model="link",
                            ref=ref,
                            label=label,
                            n=n,
                            hits=team[label].sum(),
                            brier=actual.mean(),
                            baseline=other.mean(),
                            **ci(other - actual),
                        )
                    )


def alerts(d, t, team, actor, p, role, rows):
    r = t["r"]
    u = np.arange(len(r))
    for split in ("strict", "teams"):
        for model in ("link", "plain"):
            for label, k in (("equal", 0), ("unanswered", 1)):
                plural = p[split][model][label]
                best = np.where(t["friends"], role[split][model][:, :, k], -1).argmax(1)
                individual = role[split][model][u, best, k]
                for name, prob, truth, cuts in (
                    ("team", plural, team[label], (0.35, 0.5)),
                    ("named", individual, actor[u, best, k] > 0, (0.15, 0.25)),
                ):
                    for cut in cuts:
                        ids = first(r, t["tick"], prob, prob >= cut)
                        if len(ids) < 10:
                            continue
                        yes = ids[truth[ids]]
                        lag = t["lagall"][yes]
                        rows.append(
                            dict(
                                split=split,
                                test="alert",
                                scope=name,
                                model=model,
                                label=label,
                                threshold=cut,
                                n=len(ids),
                                hits=len(yes),
                                false=len(ids) - len(yes),
                                pred=prob[ids].mean(),
                                rate=truth[ids].mean(),
                                median=np.median(lag) / 64 if len(yes) else None,
                                lead1=(lag >= 64).sum(),
                                wins=team["win"][yes].sum(),
                                traded=team["trade"][yes].sum(),
                                rounds=len(np.unique(r)),
                                **bootstrap(d, r[ids])(truth[ids] - prob[ids]),
                            )
                        )
                        if (
                            name != "named"
                            or model != "link"
                            or split != "strict"
                            or label != "unanswered"
                            or cut != 0.25
                        ):
                            continue
                        for tag, mask in dict(
                            long=truth & (t["lagall"] >= 64) & ~team["win"],
                            short=truth & team["win"],
                            traded=team["trade"] & (best == t["who"]),
                            wrong=(~truth) & ~team["equal"],
                        ).items():
                            for j in ids[mask[ids]][:2]:
                                z = d.iloc[r[j]]
                                print(
                                    tag,
                                    r[j],
                                    z["pair"],
                                    z["map"],
                                    "round",
                                    z["round"],
                                    "tick",
                                    t["tick"][j],
                                    "killer",
                                    t["i"][j] + 1,
                                    "call",
                                    best[j] + 1,
                                    round(prob[j], 3),
                                    "actual",
                                    t["who"][j] + 1,
                                    "source",
                                    t["source"][j] + 1,
                                    "lag",
                                    t["lagall"][j],
                                    "reply",
                                    t["responder"][j] + 1,
                                    "delay",
                                    t["delay"][j],
                                    "win",
                                    team["win"][j],
                                    flush=True,
                                )


def check_site(d, t, team, p, rows):
    r = t["r"]
    pairs = [
        ("clock", "state"),
        ("timed", "clock"),
        ("timed", "linear"),
        ("fixed", "physical"),
        ("local", "fixed"),
        ("local", "shuffled"),
        ("local", "physical"),
        ("local", "local_plain"),
        ("local", "local_wrong"),
        ("local", "local_stale"),
        ("local", "local_first_loss"),
        ("local", "timed"),
        ("local", "clock"),
        ("focus", "clock"),
        ("focus", "mismatch"),
        ("physical", "timed"),
        ("hazard", "physical"),
        ("duty", "hazard"),
        ("duty", "peer"),
        ("duty", "diffuse"),
    ]
    first_only = np.zeros(len(r), bool)
    first_only[first(r, t["tick"], np.zeros(len(r)), r >= 0)] = True
    subsets = dict(all=r >= 0, first=first_only, post=t["planted"], pre=~t["planted"])
    for scope, sel in subsets.items():
        ci = bootstrap(d, r[sel])
        for split, models in p.items():
            if split != "strict" and scope != "all":
                continue
            for name, ref in pairs:
                if scope != "all" and (
                    name in ("clock", "hazard", "duty", "fixed")
                    or (name == "local" and ref not in ("physical", "shuffled", "fixed"))
                ):
                    continue
                for label in ("win", "unanswered", "trade"):
                    if label not in models[name] or label not in models[ref]:
                        continue
                    if label != "win" and (scope != "all" or split != "strict"):
                        continue
                    y = team[label][sel]
                    pred = models[name][label][sel]
                    loss = (pred - y) ** 2
                    base = (models[ref][label][sel] - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="site",
                            label=label,
                            model=name,
                            ref=ref,
                            n=sel.sum(),
                            hits=y.sum(),
                            rate=y.mean(),
                            pred=pred.mean(),
                            brier=loss.mean(),
                            baseline=base.mean(),
                            **ci(base - loss),
                        )
                    )
    for name in ("clock", "focus", "physical", "duty", "local"):
        q = 1 - p["strict"][name]["win"]
        for cut in (0.4, 0.5):
            ids = first(r, t["tick"], q, q >= cut)
            if len(ids) < 10:
                continue
            loss = ~team["win"][ids]
            lag = t["lagall"][ids]
            ok = loss & (lag <= 320)
            rows.append(
                dict(
                    split="strict",
                    scope="first",
                    test="danger",
                    label="loss",
                    model=name,
                    threshold=cut,
                    n=len(ids),
                    hits=loss.sum(),
                    false=(~loss).sum(),
                    rate=loss.mean(),
                    pred=q[ids].mean(),
                    median=np.median(lag[ok]) / 64 if ok.any() else None,
                    lead1=(ok & (lag >= 64)).sum(),
                    timed=ok.sum(),
                    traded=team["trade"][ids].sum(),
                    rounds=len(np.unique(r)),
                    **bootstrap(d, r[ids])(loss - q[ids]),
                )
            )
            if name == "local" and cut == 0.5:
                for flag in (True, False):
                    for j in ids[(loss == flag) & (lag >= 64) & (lag <= 320)][:2]:
                        z = d.iloc[r[j]]
                        print(
                            "danger",
                            r[j],
                            z["pair"],
                            z["map"],
                            z["round"],
                            t["tick"][j],
                            "killer",
                            t["i"][j] + 1,
                            "age",
                            t["age"][j],
                            "pLoss",
                            round(q[j], 3),
                            "site",
                            np.round(t["access"][j], 2),
                            "actual",
                            t["who"][j] + 1,
                            "source",
                            t["source"][j] + 1,
                            "lag",
                            t["lagall"][j],
                            "reply",
                            t["responder"][j] + 1,
                            "delay",
                            t["delay"][j],
                            "loss",
                            flag,
                        )


def sensitivity(d, t, team, p, rows):
    """Concentration checks on fixed strict scores. Uniform round
    averages all clocks per round before resampling by series. Omission
    extrema delete one map or series at a time from the original
    window-weighted comparison without retraining.
    """
    r = t["r"]
    unique, ix, n = np.unique(r, return_inverse=True, return_counts=True)
    q = p["strict"]
    ci = bootstrap(d, unique)
    arenas = d["map"].to_numpy()[r]
    series = d.series.to_numpy()[r]

    def omit(delta, ids):
        g = pd.factorize(ids)[0]
        return (delta.sum() - np.bincount(g, delta)) / (len(delta) - np.bincount(g))

    for name, ref in (
        ("timed", "clock"),
        ("local", "physical"),
        ("local", "shuffled"),
        ("local", "fixed"),
        ("local", "clock"),
    ):
        y = team["win"]
        score = (q[name]["win"] - y) ** 2
        base = (q[ref]["win"] - y) ** 2
        delta = base - score
        map_out = omit(delta, arenas)
        series_out = omit(delta, series)
        rows.append(
            dict(
                split="strict",
                scope="round",
                test="sensitivity",
                label="win",
                model=name,
                ref=ref,
                n=len(unique),
                baseline=(np.bincount(ix, base) / n).mean(),
                brier=(np.bincount(ix, score) / n).mean(),
                min_map=map_out.min(),
                max_map=map_out.max(),
                min_series=series_out.min(),
                max_series=series_out.max(),
                **ci(np.bincount(ix, delta) / n),
            )
        )
    # Apply the same clock and alert restriction to all contenders.
    # Retain only the first actual opportunity before the final 15s
    # of a normal bomb timer. Delay to casualty is an outcome only.
    early = t["age"] < 25
    offer = first(r, t["tick"], np.zeros(len(r)), early)
    for name in ("clock", "timed", "physical", "local"):
        score = 1 - q[name]["win"]
        ids = offer[score[offer] >= 0.5]
        truth = ~team["win"][ids]
        lag = t["lagall"][ids]
        ok = truth & (lag <= 320)
        rows.append(
            dict(
                split="strict",
                scope="early_first_only",
                test="danger",
                label="loss",
                model=name,
                threshold=0.5,
                n=len(ids),
                rounds=len(offer),
                hits=truth.sum(),
                false=(~truth).sum(),
                pred=score[ids].mean(),
                rate=truth.mean(),
                lead1=(ok & (lag >= 64)).sum(),
                timed=ok.sum(),
                median=np.median(lag[ok]) / 64 if ok.any() else None,
                **bootstrap(d, r[ids])(truth - score[ids]),
            )
        )


def main():
    d = development()[0]
    _, t, deaths = cohort(d)
    team, actor = outcomes(d, t, deaths)
    routes_and_line = approach(d, t)
    z = routes_and_line[..., 0]
    base, common, extra = design(t, z)
    objective(d, t, z, base, extra)
    line = design(t, routes_and_line[..., 1])[0]["access"]
    base["linear"] = np.c_[line, base["clock"][:, base["state"].shape[1] :]]
    p, role = fit(d, t, team, actor, base, common, extra)
    rows = []
    evaluate(d, t, team, actor, p, role, rows)
    alerts(d, t, team, actor, p, role, rows)
    check_site(d, t, team, p, rows)
    sensitivity(d, t, team, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "seleniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
