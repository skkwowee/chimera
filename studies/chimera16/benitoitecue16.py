"""Benitoite. Is a player facing a smoke threatened from another angle?

Primary fixed comparison. Among all living players on a Brookite smoke
screen, one vote per slot and preplant pause, forecast a gun death within
five seconds untraded by any teammate in the next two seconds. Compare
the strict held Brier adding current outside views and facing (Outside)
to Screen. An outside opponent is not paired with the vulnerable player
by Teak's smoke test. Their line might still cross the same smoke behind
another wall or outside the original view. Count any subsequent opposing
gun death of the killer at 1..128 ticks, including replies after tick 320.
Ends without a reply count as no trade. Neither intent nor communication
is measured. Prospective fits use the cutoff and earlier. Development only.

Combine qualifying lines from more than one smoke at one actor-clock.
Screen includes age, count, speed and alignment of the actor's linked
opponents, personal resources and gunfire, proximity to allies and other
enemies, opening geometry, current motion and round context. Ready adds
active and earlier gunfire and health on those outside lines. Outside
also includes Ready. Stale swaps outside sight and alignment for the
previous half second. Peer swaps those of another living teammate against
the same outside opponents, retaining the original fired and health fields
and falling back to self when alone. Project adds joint movement probes
and reversed trajectories serve as a control. These use Triggerpath's
wall-clipped projections over 1s with fixed smoke, pose and bearing.

Potential support considers other living teammates' potential lines on
the same enemies, angular separation from the player under threat and
moving opportunities. Wrong shifts the challenged enemy to another live
opponent. Derive an unconditional trade forecast via a two-stage model
of loss then recovery, integrating without observed losses at test.
Conditional scores on actual gun deaths describe discrimination only.
Clock, Cover, Shift and other loss-only fits reveal actual identity
and death time. They test whether pause
positions of teammates add information after revealing the casualty.
A teammate killing the same killer counts even after intervening deaths.

Additional probes after the strict pilot include a killer assignment
model. Fit binary logit scores among all living opposing candidates
on training losses and normalize their odds for each held player.
Forecast trade probability conditional on each possible killer without
using the actual death time. Mix with these weights, then multiply by
Project death probability. Uniform averages over all living opponents
instead. Only the separate killer accuracy check uses held deaths. Its
base assigns equal mass to linked opponents and Uniform to all enemies.

Relay is a further exploratory test. For a specified enemy count any
other teammate paired with that same enemy on that very smoke. Add their
readiness, angle and separation to the support controls. Relay_shift
substitutes another living enemy where available. Conditional Relay
diagnostics use the original death clock and killer. The prospective
Role_relay averages over all future killer candidates, as above.
Shared deaths and trade rates are descriptive, subject to selection.

Other probes split the motion model into
inside-only and external-only additions. Current potential sight uses static
world lines plus the vision, impairment and smoke proxies. First means
taking opposing gun HP before giving any. First source and highest
outside threat in examples are for review, naming the latter by current
ready aim times potential visibility with small floors. The alerts use
the probability of loss, never this rank. Conditional and unconditional
scores have different denominators. Open counts movement probes
opening a clear physical line despite the screen being active now.
No assertions about what a player sees, physical control or causation.

Fit regularized logistic models separately for each development panel.
Strict excludes event, teams and map. Training sets overlap. Equal-weight
rows, positive gains reduce Brier, ten-bin ECE. Bootstrap intervals sample
whole series, holding forecasts and modeling choices fixed. Calls take the
highest probability at first qualifying clock per round. Delayed treats
all earlier deaths as misses. Only spectator playback is appropriate.
"""

import numpy as np
import pandas as pd
from brookitecue16 import fit, masks, setup
from gapfresh16 import rotate
from history16 import OUT
from islegrid16 import SPLITS
from teakcue16 import stats


def samples():
    z = setup()
    with np.load(OUT / "teakcue-local.npz") as f:
        r, i, j = f["r"], f["i"], f["j"]
        _, idx, g = np.unique(np.c_[r, f["age"], f["xyz"]], axis=0, return_index=True, return_inverse=True)
        np.testing.assert_array_equal(r[idx], z["r"])
        np.testing.assert_array_equal(f["age"][idx], z["age"])
        np.testing.assert_array_equal(f["xyz"][idx], z["xyz"])
    u, v = np.r_[i, j], np.r_[j, i]
    keys, ix, group = np.unique(np.c_[np.tile(r, 2), u], axis=0, return_index=True, return_inverse=True)
    clock, a = keys.T
    n = len(a)
    row = np.arange(n)
    src = np.tile(g, 2)
    sub = src[ix]
    b = {key: z[key][sub] for key in ("round_id", "tick", "k", "live", "pose")}
    b.update(r=clock, a=a, frame=z["frame"].iloc[sub].reset_index(drop=True), flags=z["flags"])
    assert (b["live"][row, a]).all() and np.array_equal(clock, z["r"][sub])
    # Membership across all eligible screens at this exact clock and slot.
    linked = np.zeros((n, 10), bool)
    linked[group, v] = True
    same = (np.arange(10)[None, :] // 5) == (a[:, None] // 5)
    friends = b["live"] & same & (np.arange(10) != a[:, None])
    foe = b["live"] & ~same
    others = foe & ~linked
    assert not (linked & ~foe).any()
    assert np.array_equal(linked.sum(1), np.bincount(group))
    links = np.zeros((len(z["r"]), 10, 10), bool)
    links[src, v, u] = True
    allied = np.zeros((n, 10, 10), bool)
    allied[group, v] = links[src, v]
    allied &= friends[:, None, :]
    assert not allied[~linked].any()
    b["allied"] = allied
    times = np.zeros((n, 5))
    np.maximum.at(times, group, masks(z)["soft"][src])
    multi = np.zeros(n, bool)
    multi[group[z["count"][src] > 1]] = True
    b.update(
        linked=linked,
        friends=friends,
        foe=foe,
        others=others,
        multi=multi,
        times=times,
        death=z["died"][sub, a],
        killer=z["killer"][sub, a],
    )
    b["lost"] = b["killer"] >= 0
    b["same"] = b["lost"] & linked[row, b["killer"]]
    b["outside"] = b["lost"] & ~b["same"]
    b["helper"] = np.full(n, -1)
    b["response"] = np.full(n, 999, int)
    b["first_in"] = np.full(n, 999, int)
    b["first_out"] = np.full(n, 999, int)
    b["first_source"] = np.full(n, -1, int)
    b["shot"] = np.full(n, 999, int)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for h, (rr, now, k, died) in enumerate(zip(b["round_id"], b["tick"], b["killer"], b["death"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [rr, rr + 1])
        _, t, x, y, gun, kind, hp = log[lo:hi].T
        dt = t - now
        actor = a[h]
        eligible = (dt > 0) & (dt <= 320) & (gun == 1)
        b["shot"][h] = dt[eligible & (kind == 2) & (x == actor)].min(initial=999)
        duel = (gun == 1) & (x >= 0) & (y >= 0) & (x // 5 != y // 5)
        hit = duel & eligible & (kind == 0) & (hp > 0)
        b["first_out"][h] = dt[hit & (x == actor)].min(initial=999)
        b["first_in"][h] = dt[hit & (y == actor)].min(initial=999)
        if b["first_in"][h] < 999:
            sources = np.unique(x[hit & (y == actor) & (dt == b["first_in"][h])])
            if len(sources) == 1:
                b["first_source"][h] = sources[0]
        if k < 0:
            continue
        assert (duel & (kind == 1) & (dt == died) & (x == k) & (y == actor)).any() and died <= 320
        trade = duel & (kind == 1) & (y == k) & (dt > died) & (dt <= died + 128)
        if trade.any():
            assert trade.sum() == 1
            q = trade.argmax()
            b["helper"][h] = x[q]
            b["response"][h] = dt[q] - died
            assert friends[h, x[q]]
    b["trade"] = b["response"] <= 128
    b["alone"] = b["lost"] & ~b["trade"]
    b["later"] = b["alone"] & (b["death"] >= 64)
    b["first"] = b["first_in"] < b["first_out"]
    print(
        "engaged, shared, gun deaths, outside, traded, untraded, delayed",
        n,
        *[b[k].sum() for k in ("multi", "lost", "outside", "trade", "alone", "later")],
        flush=True,
    )
    return b


def designs(b):
    a = b["a"]
    k = b["k"]
    n = len(a)
    row = np.arange(n)
    slot = np.arange(10)
    who = slot[None, :]
    friends = b["friends"]
    outside = b["others"]
    link = b["linked"]
    foe = b["foe"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"][k], b["r"])
        state = f["state"][k].reshape(n, 10, 5, -1)
        cue = f["cue"][k].reshape(n, 10, 5, -1)
    with np.load(OUT / "pastview-local.npz") as f:
        stale = f["possible"][b["r"], -2]
    peer = rotate(b["live"])
    ally = peer[row, a]
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(f["r"][k], b["r"])
        forward, reverse = f["x"][k], f["back"][k]

    def directed(source, target):
        return state[row[:, None], source, target % 5]

    def past(source, target):
        return cue[row[:, None], source, target % 5]

    out = directed(a[:, None], who)
    incoming = directed(who, a[:, None])
    report = past(who, a[:, None])
    assert (incoming[:, :, 0][foe] > 0).all()

    def maximum(mask, *fields):
        return np.stack([np.where(mask, col, 0).max(1) for col in fields], axis=1)

    pos = b["pose"][:, :, :3]
    dist = np.linalg.norm(pos - pos[row, a, None], axis=-1)
    near = np.exp(-dist / 900)
    own = link.argmax(1)
    actor = out[row, own]
    threat = maximum(
        link,
        near,
        incoming[:, :, 2],
        incoming[:, :, 7],
        out[:, :, 2],
        out[:, :, 7],
        incoming[:, :, 16],
        incoming[:, :, 18],
        incoming[:, :, 20],
        incoming[:, :, 22],
        report[:, :, 0],
        report[:, :, 2],
        report[:, :, 4],
        report[:, :, 6],
    )
    x = np.c_[
        b["times"],
        b["multi"],
        link.sum(1),
        a < 5,
        b["frame"].seconds,
        actor[:, [16, 18, 20, 22, 24]],
        past(a[:, None], who)[row, own, 0],
        threat,
        friends.sum(1),
        outside.sum(1),
        maximum(friends, near),
        maximum(outside, near),
        np.sum(friends * near, axis=1),
        np.sum(outside * near, axis=1),
    ]
    ready = np.c_[
        x,
        maximum(
            outside,
            report[:, :, 0],
            report[:, :, 2],
            report[:, :, 6],
            report[:, :, 8],
            incoming[:, :, 16],
            incoming[:, :, 18],
            incoming[:, :, 20],
        ),
    ]

    def angles(who_at, old=False):
        src = directed(who, who_at[:, None])
        dst = directed(who_at[:, None], who)
        if old:
            present = stale[row[:, None], who, who_at[:, None]]
            facing = stale[row[:, None], who_at[:, None], who]
            offset = 7
        else:
            present = src[:, :, 9]
            facing = dst[:, :, 9]
            offset = 2
        barrel = src[:, :, offset] * src[:, :, 16]
        return maximum(
            outside,
            present,
            facing,
            barrel,
            present * barrel,
            facing * dst[:, :, offset],
            present * barrel * (1.0 - facing),
            present * src[:, :, 0],
        )

    static = np.c_[ready, angles(a)]
    d = dict(
        screen=x, ready=ready, outside=static, stale=np.c_[ready, angles(a, True)], peer=np.c_[ready, angles(ally)]
    )

    def pairs(h, j):
        return np.where(h < 5, 5 * h + j % 5, 5 * (j % 5) + h % 5)

    def approach(paths):
        y = paths[row[:, None], pairs(who, a[:, None])]
        return np.c_[
            static,
            maximum(outside, y[:, :, 2], y[:, :, 3], y[:, :, 4], y[:, :, 5], y[:, :, 6]),
            maximum(link, y[:, :, 2], y[:, :, 3], y[:, :, 4]),
        ]

    d.update(project=approach(forward), reverse=approach(reverse))
    d.update(
        inside=np.c_[static, d["project"][:, -3:]],
        external=d["project"][:, :-3],
        held=np.c_[
            static,
            maximum(
                link, forward[row[:, None], pairs(who, a[:, None]), 7], forward[row[:, None], pairs(who, a[:, None]), 8]
            ),
        ],
    )
    b["opening"] = d["project"][:, -3] > 0
    b["reversed"] = d["reverse"][:, -3] > 0
    b["focus"] = maximum(link, out[:, :, 2] * out[:, :, 16])[:, 0]
    b["ability"] = maximum(link, incoming[:, :, 2] * incoming[:, :, 16])[:, 0]

    # Per-enemy support. For each hypothesized killer k ask whether another
    # teammate could confront k and whether k can hold both in one direction.
    h = who[:, :, None]
    q = who[:, None, :]
    ri = row[:, None, None]

    def unit(y):
        return y / np.linalg.norm(y, axis=-1, keepdims=True).clip(1)

    def help_block(target):
        att = state[ri, q, target % 5]
        follow = forward[ri, pairs(q, target)]
        span = unit(pos[ri, q] - pos[ri, target])
        anchor = unit(pos[row, a, None] - pos[row[:, None], target[:, :, 0]])
        apart = np.sqrt(np.maximum(1 - (span * anchor[:, :, None, :]).sum(3), 0))
        risk = att[:, :, :, 2] * att[:, :, :, 16]
        view = att[:, :, :, 9]
        other = friends[:, None, :]
        return np.stack(
            [
                np.where(other, m, 0).max(2)
                for m in (
                    att[:, :, :, 0],
                    risk,
                    view,
                    view * risk,
                    view * risk * apart,
                    follow[:, :, :, 2],
                    follow[:, :, :, 4],
                    follow[:, :, :, 4] * apart,
                )
            ],
            2,
        )

    def summary(cover):
        threat = np.maximum(incoming[:, :, 9] * incoming[:, :, 2], link * incoming[:, :, 2])
        likely = foe * (0.1 + near + threat)
        return np.c_[
            np.max(cover * likely[..., None], axis=1), (cover * likely[..., None]).sum(1) / likely.sum(1)[:, None]
        ]

    true = help_block(np.broadcast_to(h, (n, 10, 1)))
    wrong = help_block(peer[:, :, None])
    d.update(support=np.c_[d["project"], summary(true)], wrong=np.c_[d["project"], summary(wrong)])
    # Only separate post-selection summaries below may use observed killer.
    culprit = b["killer"].clip(0)
    basic = np.c_[
        x,
        link[row, culprit],
        near[row, culprit],
        incoming[row, culprit][:, [2, 9, 16, 18, 20]],
        out[row, culprit][:, [2, 9]],
        b["death"] / 320,
    ]
    actual = dict(clock=basic, cover=np.c_[basic, true[row, culprit]], shift=np.c_[basic, wrong[row, culprit]])
    b["threat"] = maximum(outside, incoming[:, :, 2] * incoming[:, :, 9] * incoming[:, :, 16])[:, 0]
    b["covered"] = true[row, culprit, 2] > 0
    b["covered_later"] = true[row, culprit, 5] > 0
    b["outside_view"] = maximum(outside, incoming[:, :, 9])[:, 0] > 0
    b["first_guess"] = np.where(
        outside, (incoming[:, :, 2] + 0.01) * (0.2 + incoming[:, :, 16]) * (0.1 + incoming[:, :, 9]), -1
    ).argmax(1)
    b["first_guess"][~outside.any(1)] = -1
    u, killer = np.nonzero(foe)
    path = forward[u, pairs(killer, a[u])]
    aim = np.c_[
        link[u, killer],
        near[u, killer],
        incoming[u, killer][:, [2, 7, 9, 16, 18, 20, 22]],
        out[u, killer][:, [2, 7, 9, 16, 18, 20, 22]],
        report[u, killer][:, [0, 4, 6, 8]],
        path[:, [2, 3, 4, 6]],
        link[u, killer] * b["times"][u].max(1),
    ]
    roles = (u, killer, aim, np.c_[aim, true[u, killer]], np.c_[aim, wrong[u, killer]])
    # Exact shared line can be one of multiple exits at this clock.
    att = state[ri, q, h % 5]
    can = b["allied"]
    strength = att[:, :, :, 2] * att[:, :, :, 16]
    span = unit(pos[ri, q] - pos[ri, h])
    anchor = unit(pos[row, a, None] - pos)
    apart = np.sqrt(np.maximum(1 - (span * anchor[:, :, None, :]).sum(3), 0))
    relay = np.stack([(can * m).max(2) for m in (1.0, att[:, :, :, 16], strength, strength * apart)], 2)
    b["together"] = can.any((1, 2))
    b["shared_killer"] = b["lost"] & can[row, culprit].any(1)
    b["shared_reply"] = b["trade"] & can[row, culprit, b["helper"]]
    actual.update(
        relay=np.c_[actual["cover"], relay[row, culprit]],
        relay_shift=np.c_[actual["cover"], relay[row, peer[row, culprit]]],
    )
    roles = (*roles, np.c_[roles[3], relay[u, killer]], np.c_[roles[3], relay[u, peer[u, killer]]])
    return d, actual, roles


def price(b, roles, train, test, bank, identity):
    """Learn relative killer odds given death on *training* losses only."""
    u, h, aim, true, wrong, relay, shift = roles
    edge = b["killer"][u] == h
    use = train[u] & b["lost"][u]
    actual = use & edge
    hold = test[u]
    rows = u[hold]
    ix = h[hold]
    loc = np.flatnonzero(test)
    ref = np.searchsorted(loc, rows)
    n = len(loc)
    score = fit(aim[use], edge[use], aim[hold], penalty=65)
    raw = score / (1 - score).clip(1e-10)
    p = raw / np.bincount(ref, raw)[ref]
    identity[rows, ix] = p
    np.testing.assert_allclose(identity[test].sum(1), 1, atol=1e-6)
    uniform = 1 / np.bincount(ref)[ref]
    total = bank["lost"]["project"][test]
    y = b["trade"][u[actual]]
    for design, name in (
        (aim, "role"),
        (true, "role_support"),
        (wrong, "role_wrong"),
        (relay, "role_relay"),
        (shift, "relay_shift"),
    ):
        d = fit(design[actual], y, design[hold], penalty=120)
        weights = {name: p}
        if name == "role_support":
            weights.update(uniform=uniform)
        for key, prob in weights.items():
            q = np.bincount(ref, d * prob, minlength=n)
            for t, part in (("trade", q), ("alone", 1 - q)):
                if key not in bank[t]:
                    bank[t][key] = np.full(len(train), np.nan)
                bank[t][key][test] = total * part


def evaluate(b, s, matrices):
    tr, te = b["flags"][s]
    k = b["k"]
    frame = b["frame"]
    test = te[:, k].any(0)
    assert (te[:, k].sum(0) <= 1).all()
    n = len(k)
    prior, conditional, roles = matrices
    identity = np.zeros((n, 10))
    common = (
        "screen",
        "ready",
        "outside",
        "peer",
        "stale",
        "project",
        "reverse",
        "support",
        "wrong",
        "inside",
        "external",
        "held",
    )
    thin = ("screen", "outside", "project", "reverse", "support", "inside", "external")
    tasks = dict(alone=common, later=thin, lost=thin, outside=thin, same=thin, first=thin, trade=thin)
    bank = {t: {key: np.full(n, np.nan) for key in options} for t, options in tasks.items()}
    hist = {key: np.full(n, np.nan) for key in conditional}
    for left, right in zip(tr, te, strict=True):
        train, check = left[k], right[k]
        if not check.any():
            continue
        assert not np.intersect1d(frame.series[train], frame.series[check]).size
        if s == "strict":
            for key in ("event", "map"):
                assert not np.intersect1d(frame[key][train], frame[key][check]).size

            def teams(m):
                return set("|".join(frame.pair[m].unique()).split("|"))

            assert not teams(train) & teams(check)
        for t, options in tasks.items():
            for name in options:
                x = prior[name]
                bank[t][name][check] = fit(x[train], b[t][train], x[check], penalty=150)
        # Unconditional trade risk integrates possible loss with a second
        # model trained only on actual deaths. At test the second model
        # sees the same prefix inputs for all players.
        risk = train & b["lost"]
        for name in ("screen", "project", "support", "wrong"):
            x = prior[name]
            q = fit(x[risk], b["trade"][risk], x[check], penalty=180)
            tag = "chain_" + name
            total = bank["lost"]["project"][check]
            for t, part in (("trade", q), ("alone", 1 - q)):
                if tag not in bank[t]:
                    bank[t][tag] = np.full(n, np.nan)
                bank[t][tag][check] = total * part
        price(b, roles, train, check, bank, identity)
        observed = check & b["lost"]
        for name, x in conditional.items():
            if observed.any():
                hist[name][observed] = fit(x[risk], b["trade"][risk], x[observed], penalty=180)
    for branch in bank.values():
        for y in branch.values():
            np.testing.assert_array_equal(np.isfinite(y), test)
    return test, bank, hist, identity


def compare(rows, b, s, scope, m, task, ref, key, bank, y):
    if m.sum() < 2:
        return
    q = y[m]
    u = bank[ref][m]
    v = bank[key][m]
    base = (q - u) ** 2
    score = (q - v) ** 2

    def calibration(p):
        return np.abs(np.bincount((10 * p).astype(int).clip(0, 9), p - q)).sum() / len(p)

    rows.append(
        dict(
            split=s,
            task=task,
            scope=scope,
            ref=ref,
            model=key,
            n=m.sum(),
            hits=q.sum(),
            rate=q.mean(),
            forecast=v.mean(),
            ece=calibration(v),
            prior_ece=calibration(u),
            base=base.mean(),
            score=score.mean(),
            gain=(base - score).mean(),
            **stats(b["frame"].iloc[m], base - score),
        )
    )


def selection(b, mask, p, th):
    use = np.flatnonzero(mask & (p >= th))
    candidates = use[np.lexsort((b["a"][use], -p[use], b["tick"][use], b["round_id"][use]))]
    return candidates[np.unique(b["round_id"][candidates], return_index=True)[1]]


def examples(b, bank, test):
    from peonycue16 import slot

    score = bank["alone"]["outside"]
    selection_all = selection(b, test, score, 0.4)
    difference = score - bank["alone"]["screen"]
    for p in np.flatnonzero(b["shared_reply"] & (b["death"] >= 64))[:5]:
        f = b["frame"].iloc[p]
        print(
            "relay",
            f["pair"],
            f["map"],
            f["round"],
            f["seconds"],
            b["round_id"][p],
            b["tick"][p],
            slot(b["a"][p]),
            slot(b["killer"][p]),
            slot(b["helper"][p]),
            b["death"][p],
            b["response"][p],
            np.round([bank["trade"][key][p] for key in ("screen", "role_support", "role_relay")], 3),
        )
    for scope, mask in dict(
        outside=b["outside"] & b["alone"] & (b["death"] >= 64),
        immediate=b["outside"] & b["alone"] & (b["death"] < 64),
        trade=b["trade"],
        alive=~b["lost"],
    ).items():
        use = selection_all[mask[selection_all]]
        for h in use[np.argsort(-difference[use])[:4]]:
            frame = b["frame"].iloc[h]
            print(
                scope,
                frame["pair"],
                frame["map"],
                "round",
                frame["round"],
                "clock",
                frame["seconds"],
                "tape",
                b["round_id"][h],
                b["tick"][h],
                "victim",
                slot(b["a"][h]),
                "screen",
                "/".join(slot(x) for x in np.flatnonzero(b["linked"][h])),
                "multi",
                int(b["multi"][h]),
                "forecast",
                np.round([bank["alone"][k][h] for k in ("screen", "outside", "project")], 3),
                "first_in",
                b["first_in"][h],
                slot(b["first_source"][h]),
                "first_out",
                b["first_out"][h],
                "shot",
                b["shot"][h],
                "loss",
                b["death"][h],
                slot(b["killer"][h]),
                "open",
                int(b["opening"][h]),
                int(b["reversed"][h]),
                "trade",
                b["response"][h],
                slot(b["helper"][h]),
                "guess",
                slot(b["first_guess"][h]),
                "external_view",
                int(b["outside_view"][h]),
                "win",
                frame["win"],
            )


def calls(rows, b, s, test, bank):
    for task, names, level in [
        ("alone", ("screen", "outside", "project"), 0.4),
        ("later", ("screen", "outside", "project"), 0.3),
        ("outside", ("screen", "outside", "project"), 0.25),
        ("trade", ("screen", "chain_support"), 0.1),
    ]:
        for key in names:
            p = bank[task][key]
            h = selection(b, test, p, level)
            if not len(h):
                continue
            y = b[task][h]
            ticks = b["death"][h]
            later = ticks >= 64
            ci = stats(b["frame"].iloc[h], y.astype(float))
            rows.append(
                dict(
                    task=task + "_call",
                    scope="first",
                    split=s,
                    model=key,
                    threshold=level,
                    n=len(h),
                    hits=y.sum(),
                    rate=y.mean(),
                    forecast=p[h].mean(),
                    rate_low=ci.get("series_low"),
                    rate_high=ci.get("series_high"),
                    lost=b["lost"][h].sum(),
                    outside=b["outside"][h].sum(),
                    traded=b["trade"][h].sum(),
                    delayed=(later & y).sum(),
                    before_shot=(later & y & (b["shot"][h] >= 64) & (b["first_in"][h] >= 64)).sum(),
                    shared=b["multi"][h].sum(),
                    named=(b["outside"][h] & (b["killer"][h] == b["first_guess"][h])).sum(),
                    lead=np.median(ticks[y]) / 64 if y.any() else np.nan,
                )
            )


def descriptive(rows, b):
    for name, mask in dict(
        shared=b["multi"],
        solo=~b["multi"],
        linked_many=b["linked"].sum(1) > 1,
        together=b["together"],
        away=b["multi"] & ~b["together"],
        common_killer=b["shared_killer"],
        other_link=b["same"] & ~b["shared_killer"],
        external_view=b["outside_view"],
        external_ready=b["threat"] > 0.3,
        none=~b["outside_view"],
        view_and_aim=b["outside_view"] & (b["focus"] > 0.5),
        open=b["opening"],
        either=b["opening"] & b["reversed"],
        forward=b["opening"] & ~b["reversed"],
        back=~b["opening"] & b["reversed"],
        steady=~b["opening"] & ~b["reversed"],
        forward_quiet=b["opening"] & ~b["reversed"] & ~b["outside_view"],
        back_quiet=~b["opening"] & b["reversed"] & ~b["outside_view"],
        current_ally=b["lost"] & b["covered"],
        projected_ally=b["lost"] & ~b["covered"] & b["covered_later"],
        absent_ally=b["lost"] & ~b["covered"] & ~b["covered_later"],
    ).items():
        rows.append(
            dict(
                task="rate",
                split="strict",
                scope=name,
                n=mask.sum(),
                hits=b["alone"][mask].sum(),
                rate=b["alone"][mask].mean(),
                lost=b["lost"][mask].sum(),
                outside=b["outside"][mask].sum(),
                traded=b["trade"][mask].sum(),
                returned=b["shared_reply"][mask].sum(),
                delayed=b["later"][mask].sum(),
                first=b["first"][mask].sum(),
            )
        )


def main():
    b = samples()
    matrices = designs(b)
    rows = []
    descriptive(rows, b)
    for s in SPLITS:
        test, bank, hist, identity = evaluate(b, s, matrices)
        print("completed", s, flush=True)
        eligible = test & b["lost"]
        pred = identity[eligible]
        truth = np.eye(10)[b["killer"][eligible]]
        nearest = b["linked"][eligible] / b["linked"][eligible].sum(1)[:, None]
        flat = b["foe"][eligible] / b["foe"][eligible].sum(1)[:, None]
        rows.append(
            dict(
                split=s,
                scope="loss_only",
                task="killer",
                model="role",
                n=eligible.sum(),
                hits=(pred.argmax(1) == truth.argmax(1)).sum(),
                rate=(pred.argmax(1) == truth.argmax(1)).mean(),
                forecast=pred.max(1).mean(),
                score=((truth - pred) ** 2).sum(1).mean(),
                base=((truth - nearest) ** 2).sum(1).mean(),
                uniform=((truth - flat) ** 2).sum(1).mean(),
            )
        )
        for t, branches in bank.items():
            tests = [
                ("screen", "outside"),
                ("screen", "project"),
                ("outside", "project"),
                ("reverse", "project"),
                ("external", "project"),
                ("inside", "project"),
                ("project", "support"),
            ]
            if t == "alone":
                tests.extend(
                    [
                        ("peer", "outside"),
                        ("stale", "outside"),
                        ("ready", "outside"),
                        ("wrong", "support"),
                        ("held", "inside"),
                    ]
                )
            if t in ("trade", "alone"):
                tests.extend(
                    [
                        ("role_support", "role_relay"),
                        ("relay_shift", "role_relay"),
                        ("role", "role_support"),
                        ("role_wrong", "role_support"),
                        ("uniform", "role_support"),
                        ("chain_support", "role_support"),
                        ("project", "role_support"),
                    ]
                )
                tests.extend(
                    [
                        ("chain_project", "chain_support"),
                        ("chain_wrong", "chain_support"),
                        ("support", "chain_support"),
                        ("project", "chain_support"),
                        ("chain_screen", "chain_support"),
                    ]
                )
            for old, new in tests:
                compare(rows, b, s, "all", test, t, old, new, branches, b[t])
                if t in ("alone", "lost") and old in ("screen", "reverse") and new in ("outside", "project"):
                    compare(rows, b, s, "shared", test & b["multi"], t, old, new, branches, b[t])
                    if s == "strict":
                        compare(rows, b, s, "single", test & ~b["multi"], t, old, new, branches, b[t])
                        compare(rows, b, s, "no_external_sight", test & ~b["outside_view"], t, old, new, branches, b[t])
        for name in ("clock", "shift"):
            compare(rows, b, s, "loss_only", test & b["lost"], "recovery", name, "cover", hist, b["trade"])
        for name in ("cover", "relay_shift"):
            compare(rows, b, s, "loss_only", test & b["lost"], "recovery", name, "relay", hist, b["trade"])
        calls(rows, b, s, test, bank)
        if s == "strict":
            examples(b, bank, test)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "benitoitecue.csv", float_format="%.10f", index=False)
    show = t[
        (t.split == "strict") & t.scope.isin(["all", "loss_only"]) & t.task.isin(["alone", "lost", "trade", "recovery"])
    ]
    print(
        show[["task", "ref", "model", "n", "hits", "base", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )
    print(t[(t.task == "alone_call") & (t.split == "strict")].dropna(axis=1).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
