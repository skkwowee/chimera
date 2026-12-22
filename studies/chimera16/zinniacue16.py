"""Zinnia. At an outside player's first shot, who wins this fight?

Development only. Predeclared primary is summed eleven-class Brier on
strict held groups. Team vs Pair. Select Xylia's first personal firearm
discharge during the half-second window starting at a new sampled line.
Only outside players (neither shooter nor victim of the original injury).
Include earlier incoming injury. The sampled opponent need not be the
intended target. Require actor and opponent still alive at end of this
discharge tick and measured firing pose. Keep one clock per actor shot,
preferring earliest original impact and breaking ties by stable event ID.
All inputs available through this shot, including updated health.

For the first opposing firearm death of either participant at +1..128,
name the killer among ten slots, else null. Null includes simultaneous
deaths. The side of a non-null killer identifies the victim. Ally means
someone other than the two participants lands this kill. Return means a
gun death of the killer by any teammate of the victim within another
128 ticks. All windows end at round end. None imply an intentional trade.

The pair model knows recent gun messages, injury history, health and
roster, both duel poses before and at the shot, visibility adjusted
for static obstacles and a rough smoke proxy, distances, and the
fire_bullets pose and accuracy fields. It also sees help distances and
helper activity. Team adds directed firing lines between this pair and
the rest of the roster. Pose drops fire_bullets direction but retains
both ticks of camera aim, recoil, spread and inaccuracy. Rotate changes
only firing yaw by 15 degrees. Earlier replaces teammate lines with the
original impact state. Wrong cycles them among potential helpers on the
same side. Neither a bullet endpoint nor player attention is available.

Fit separate ridge heads for an event, its side, and a supporting killer
given side. Pair_event, Pair_side, Pair_assignment replace only the
event rate, conditional winning side or within-side killer distribution
of Team by Pair. Use a within-side softmax among supporting teammates if that
branch is taken. Price the possible return conditioned on each actor
using training cases only. Mix with the predicted chain on held clocks.
Timing, thresholds and controls are exploratory. Strict excludes event,
teams and map. Other panels overlap. Positive gain lowers Brier or log
loss. Intervals resample series with forecasts fixed. One alert per
round, earliest clock then highest score then deterministic row order.
Volume reports use held peaks to set cutoffs retrospectively.
Lead from shot in seconds among hits, except for Return_update at
the observed kill itself. Return_given diagnoses true first-killer
assignments while keeping all player features at their shot-time values.
For Return_update keep the latest eligible shot per distinct actual
kill, update the roster and recent gun messages through this kill,
and predict the next 128 ticks. Close lacks the earlier sightlines,
Past omits prospective responders' recent messages and Wrong rotates
earlier sightlines. These later features never enter the first-shot
models. Win counts the named killer's team winning on correct alerts.
Earlier lines use the original approximate on-screen flags rather than
the current static sight definition. Late forecasts share the same
conditional timing head, trained on the Team features. All metrics
by shot except the second update. Anonymous cache from Yarrowbay.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from cedarview16 import first
from competition16 import degrees
from history16 import OUT, development
from quincecue16 import odds
from recoverfield16 import rays
from redbudcue16 import identity
from teakcue16 import stats
from yarrowbaycue16 import annotate, build, load, match

S = np.arange(10)


def read():
    y = build()
    load(y)
    y["ring"] = y["j"]
    annotate(y)
    t = y["t"]
    u = y["u"]
    i, j = y["i"], y["j"]
    row = np.arange(len(i))
    outside = ~t["roles"][u, y["l"], :2].any(1)
    live = y["pose"][:, 1, :, 5] > 0
    good = outside & y["covered"] & live[row, i] & live[row, j]
    shot = y["view"] + y["fire"]
    idx = np.flatnonzero(good)
    order = idx[np.lexsort((u[idx], t["clock"][u[idx]], i[idx], shot[idx], y["r"][idx]))]
    _, pick = np.unique(np.c_[y["r"], shot, i][order], axis=0, return_index=True)
    q = order[pick]
    z = {
        k: y[k][q]
        for k in (
            "u",
            "r",
            "i",
            "j",
            "side",
            "fire",
            "turn",
            "pose",
            "bullet",
            "same",
            "wrong",
            "incoming",
            "shot_before",
            "prior_named",
            "prior_from",
            "hurt_before",
        )
    }
    u = z["u"]
    z.update(live=live[q], shot=shot[q], age=shot[q] - t["clock"][u])
    with np.load(OUT / "refugegrid-local.npz") as f:
        z["clock"] = (z["shot"] - f["start"][t["e"][u]]) / 64
    with np.load(OUT / "salalbank-local.npz") as f:
        r0 = np.arange(len(q))[:, None, None]
        order = t["order"][u]
        z["old"] = f["geom"][u, 3][r0, order[:, :, None], order[:, None, :]]
    z["frame"] = development()[0].iloc[z["r"]].reset_index(drop=True)
    with np.load(OUT / "islegrid-local.npz") as f:
        ix = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(f["r"][ix], z["r"])
        z["folds"] = {k: (f[k + "_train"][:, ix], f[k + "_test"][:, ix]) for k in ("strict", "maps", "teams", "extra")}
    print("outside", good.sum(), "unique", len(q), "both live", live[q].sum(), flush=True)
    return z


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] < 3)]
    n = len(z["i"])
    at = np.full(n, 129)
    who = np.full(n, -1)
    last = np.full(n, -1)
    after = np.full(n, 257)
    signal = np.zeros((n, 10, 5))
    for k, (r, t, i, j) in enumerate(zip(z["r"], z["shot"], z["i"], z["j"], strict=True)):
        a, b = np.searchsorted(e[:, 0], [r, r + 1])
        _, tick, src, dst, _, kind, dmg = e[a:b].T
        dt = tick - t
        before = (dt >= -32) & (dt <= 0)
        shot = before & (kind == 2)
        hostile = (dst >= 0) & (src // 5 != dst // 5)
        hp = before & (kind == 0) & hostile & (dmg > 0)
        signal[k, src[shot], 0] = 1
        signal[k, src[shot & (dt >= -8)], 1] = 1
        signal[k, src[hp], 2] = 1
        signal[k, dst[hp], 3] = 1
        signal[k, src[hp & ((dst == i) | (dst == j))], 4] = 1
        gun = hostile & (kind == 1)
        event = gun & ((dst == i) | (dst == j)) & (dt > 0) & (dt <= 128)
        at[k] = dt[event].min(initial=129)
        first = event & (dt == at[k])
        if first.sum() != 1:
            continue
        who[k] = src[first].item()
        reply = gun & (dst == who[k]) & (dt > at[k]) & (dt <= at[k] + 128)
        if reply.any():
            last[k] = src[reply].item()
            after[k] = dt[reply].item()
    yes = who >= 0
    ally = yes & (who // 5 == z["i"] // 5)
    support = yes & (who != z["i"]) & (who != z["j"])
    assert z["live"][yes, who[yes]].all()
    assert (signal[np.arange(n), z["i"], 0] == 1).all()
    z.update(
        at=at, who=who, yes=yes, win=ally, support=support, answer=last, returned=last >= 0, after=after, signal=signal
    )
    print(
        "event",
        yes.sum(),
        "actor side",
        ally.sum(),
        "support",
        support.sum(),
        "reply",
        (last >= 0).sum(),
        "tie",
        ((at <= 128) & ~yes).sum(),
        flush=True,
    )


def features(z):
    n = len(z["r"])
    r = np.arange(n)
    i, j = z["i"], z["j"]
    live = z["live"]
    x = z["pose"][:, 1]
    past = z["pose"][:, 0]
    hp = x[:, :, 5] / 100
    change = (past[:, :, 5] - x[:, :, 5]) / 100
    c = np.zeros((n, 10, 12), "f")
    c[:, :, :6] = x[:, :, :6]
    c[:, :, 11] = x[:, :, 6]
    wall, smoke = rays(z["frame"], c, z["clock"])
    sight = wall & ~smoke
    look = degrees(c)
    c[:, :, :6] = past[:, :, :6]
    c[:, :, 11] = past[:, :, 6]
    oldlook = degrees(c)
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    active = live[:, :, None] & live[:, None, :] & (S[:, None] // 5 != S[None, :] // 5)
    sights = sight * active
    focus = np.exp(-look / 15)
    lines = np.stack([sights, focus, sights * focus, sights * np.exp(-look / 4)], 3) * active[:, :, :, None]
    old = z["old"][:, :, :, [3, 4, 6, 5]] * active[:, :, :, None]
    old[:, :, :, 3] *= old[:, :, :, 0]
    z.update(lines=lines, near=near, stale=old)
    q = z["bullet"]

    def aim(yaw):
        angle, error = match(past, i, q[:, :3], q[:, 3], yaw)
        best = angle.argmin(1)
        named = angle[r, j]
        target = error[r, j]
        return np.c_[
            np.exp(-named / 4),
            np.exp(-target / 40),
            best == j,
            (named < 8) & (target < 64),
            np.exp(-angle.min(1) / 4) * (best != j),
        ]

    shot = aim(q[:, 4])
    skew = aim(q[:, 4] + 15)
    z["aligned"] = shot[:, 2].astype(bool) & shot[:, 3].astype(bool)
    rot = np.tile(S, (n, 1))
    side = []
    actors = []
    support = []
    for a, b in [(i, j), (j, i)]:
        same = live & (a[:, None] // 5 == S // 5)
        mate = same & (a[:, None] != S)
        support.append(mate)
        for count in range(2, 5):
            u, w = np.where(mate & (mate.sum(1)[:, None] == count))
            rot[u, w] = np.roll(w.reshape(-1, count), 1, axis=1).ravel()
        side.append(
            np.c_[
                same.sum(1),
                (hp * same).sum(1),
                hp[r, a],
                change[r, a],
                x[r, a, 6],
                z["signal"][r, a],
                lines[r, a, b],
                np.exp(-look[r, a, b] / 4),
                np.exp(-oldlook[r, a, b] / 4),
                np.exp(-oldlook[r, a, b] / 15),
            ]
        )
        actors.append(np.concatenate([hp[:, :, None], z["signal"], near[r, :, b, None], near[r, :, a, None]], 2))
    outside = np.stack(support, 1)
    z["mates"] = outside

    def gather(data):
        return np.stack([np.concatenate([data[r, :, k], data[r, k]], 2) for k in (j, i)], 1)

    pair = np.c_[
        z["i"] < 5,
        z["fire"],
        z["age"],
        z["side"] == 0,
        z["side"] == 2,
        z["same"],
        z["wrong"],
        z["prior_named"],
        z["prior_from"],
        z["shot_before"],
        z["hurt_before"],
        z["clock"],
        near[r, i, j],
        q[:, 6:9],
        *side,
    ]
    A = np.stack(actors, 1)
    G = gather(lines)
    wrong = G[r[:, None, None], np.arange(2)[None, :, None], rot[:, None, :]]

    def summary(block):
        masked = block * outside[:, :, :, None]
        return masked.max(2).reshape(n, -1)

    minimal = np.c_[pair, summary(A[:, :, :, [0, 1, 4, 6, 7]])]
    cases = {}
    for key, pose, gun in [
        ("team", G, shot),
        ("pair", None, shot),
        ("pose", G, None),
        ("rotate", G, skew),
        ("earlier", gather(old), shot),
        ("wrong", wrong, shot),
    ]:
        base = minimal if gun is None else np.c_[minimal, gun]
        direct = A if pose is None else np.concatenate([A, pose], 3)
        summary_x = base if pose is None else np.c_[base, summary(pose)]
        cases[key] = (summary_x, direct)
    return cases


def fit(z, bank, split):
    train, held = z["folds"][split]
    active = held.any(0)
    n = len(active)
    u = np.arange(n)
    yes = z["yes"]
    d = (~z["win"]).astype(int)
    actor = np.stack([z["i"], z["j"]], 1)
    options = z["mates"]
    seat = options.any(2)
    index = np.arange(n) * 2 + d
    eligible = seat.reshape(-1)
    cs = dict(ok=options.reshape(n * 2, 10), yes=np.zeros(n * 2, bool), outcome=np.repeat(z["who"], 2))
    cs["yes"][index] = z["support"]
    forecasts = {}
    for key, (x, players) in bank.items():
        if split != "strict" and key not in ("team", "pair", "pose"):
            continue
        # A candidate helper must be alive and on the proposed killer side.
        policy = players.reshape(n * 2, 10, -1)
        strongest = (players * options[:, :, :, None]).max(2)
        hand = np.concatenate(
            [
                strongest,
                players[u[:, None], np.arange(2), actor],
                seat[:, :, None],
                np.broadcast_to(np.arange(2)[None, :, None], (n, 2, 1)),
                np.broadcast_to(x[:, None, :16], (n, 2, 16)),
            ],
            2,
        ).reshape(n * 2, -1)
        p = np.zeros((n, 10))
        for a, b in zip(train, held, strict=True):
            if not b.any():
                continue
            event = odds(x, a, b, yes)
            side = odds(x, a & yes, b, z["win"])
            mass = np.c_[event * side, event * (1 - side)]
            tr = np.zeros(n * 2, bool)
            tr[index[a & yes]] = True
            te = np.repeat(b, 2) & eligible
            helper = np.zeros(n * 2)
            helper[te] = odds(hand, tr & eligible, te, cs["yes"])
            slot = np.zeros((n * 2, 10))
            slot[te] = identity(policy, tr, te, cs)
            law = slot.reshape(n, 2, 10)[b] * helper.reshape(n, 2, 1)[b]
            law[np.arange(b.sum())[:, None], np.arange(2), actor[b]] = 1 - helper.reshape(n, 2)[b]
            np.testing.assert_allclose(law.sum(2), 1)
            p[b] = (law * mass[:, :, None]).sum(1)
        forecasts[key] = p
        score = np.c_[p, 1 - p.sum(1)] - np.eye(11)[np.where(yes, z["who"], 10)]
        print(split, key, active.sum(), round((score[active] ** 2).sum(1).mean(), 7), flush=True)

    # Change only one component of Team's probability law at a time.
    # Event is the probability of losing either member. Side is the
    # winning side conditional on an event. Assignment is within side.
    def factor(key):
        probs = forecasts[key].reshape(n, 2, 5)
        side = probs.sum(2, keepdims=True)
        mass = side.sum(1, keepdims=True)
        return mass, side / mass.clip(min=1e-15), probs / side.clip(min=1e-15)

    mass, side, slot = factor("team")
    prev, orientation, who = factor("pair")
    forecasts["pair_event"] = (prev * side * slot).reshape(n, 10)
    forecasts["pair_side"] = (mass * orientation * slot).reshape(n, 10)
    forecasts["pair_assignment"] = (mass * side * who).reshape(n, 10)
    return active, forecasts


def aftermath(z, bank, test, p, split):
    # Enumerate every compatible first killer and the teammates still
    # eligible to avenge their implied victim. Only the training fold
    # is filtered to the actual first killer.
    row, who = np.where(z["live"])
    side = who // 5 != z["i"][row] // 5
    victim = np.where(side, z["i"][row], z["j"][row])
    foe = (who[:, None] // 5 != S // 5) & (victim[:, None] != S) & z["live"][row]
    named = z["who"][row] == who
    answer = z["answer"][row]
    reply = z["returned"][row]
    assert foe[named & reply, answer[named & reply]].all()
    live = z["live"]
    x = z["pose"][:, 1]
    f = z["lines"]
    direct = (who == z["i"][row]) | (who == z["j"][row])
    closest = z["near"][row, who]
    origin = np.stack(
        [
            closest,
            z["near"][row, victim],
            x[row, :, 5] / 100,
            z["signal"][row, :, 0],
            z["signal"][row, :, 2],
            z["signal"][row, :, 3],
        ],
        2,
    )
    context = np.c_[
        side,
        direct,
        foe.sum(1),
        x[row, who, 5],
        x[row, victim, 5],
        z["signal"][row, who],
        z["near"][row, who, victim],
        f[row, who, victim],
        f[row, victim, who],
        z["fire"][row],
        z["same"][row],
        z["clock"][row],
    ]
    obs = dict(ok=foe, yes=reply, outcome=answer)
    lines = np.concatenate([f[row, :, who], f[row, who]], 2)
    full = np.concatenate([origin, lines], 2)
    inputs = dict(close=origin, team=full)
    if split == "strict":
        stale = z["stale"]
        inputs["stale"] = np.concatenate([origin, stale[row, :, who], stale[row, who]], 2)
    returned = {}
    conditional = {}
    delayed = np.zeros_like(p["team"])
    for name, mat in inputs.items():
        avail = foe.any(1)
        factors = np.c_[context, (mat * foe[:, :, None]).max(1)]
        odds_return = np.zeros(len(row))
        odds_name = np.zeros_like(foe, float)
        for train, held in zip(*z["folds"][split], strict=True):
            if not held.any():
                continue
            a = train[row] & named
            b = held[row]
            if name == "team":
                timing = np.c_[factors[a | b], bank["team"][0][row[a | b]]]
                delayed[row[b], who[b]] = odds(timing, a[a | b], b[a | b], z["at"][row[a | b]] >= 64)
            if (b & avail).any():
                use = (a | b) & avail
                odds_return[b & avail] = odds(factors[use], a[use], b[use], reply[use])
                odds_name[b & avail] = identity(mat, a, b & avail, obs)
        branch = odds_name * odds_return[:, None]
        weight = p["team"][row, who]
        total = np.zeros_like(p["team"])
        np.add.at(total, row, weight[:, None] * branch)
        oracle = np.zeros_like(total)
        oracle[row[named]] = branch[named]
        returned[name] = total
        conditional[name] = oracle
    assert np.all(delayed[test & live.any(1)].sum(1) > 0)
    return returned, conditional, {name: q * delayed for name, q in p.items() if name in ("team", "pair")}


def score(z, test, bank, split, task, y, rows):
    ok = y >= 0
    actor = z["i"]
    opponent = z["j"]
    team = actor[:, None] // 5 == S // 5
    outer = (actor[:, None] != S) & (opponent[:, None] != S)
    obs = np.eye(11)[np.where(ok, y, 10)]

    def metrics(x):
        v = np.c_[x, 1 - x.sum(1)]
        assert (v >= -1e-8).all()
        losses = {
            "named": ((v - obs) ** 2).sum(1),
            "nll": -(obs * np.log(v.clip(min=1e-12))).sum(1),
            "any": (v[:, 10] - obs[:, 10]) ** 2,
            "winner": (((x - obs[:, :10]) * team).sum(1)) ** 2,
            "support": (((x - obs[:, :10]) * outer).sum(1)) ** 2,
        }
        return losses

    a = bank["team"]
    target = metrics(a)
    scopes = {"all": test}
    if split == "strict" and task == "first":
        scopes.update(
            no_hp=test & ~(z["same"] | z["wrong"]),
            hp=test & z["same"],
            hurt=test & (z["turn"] == 1),
            aligned=test & z["aligned"],
            elsewhere=test & ~z["aligned"],
            quiet=test & ~z["shot_before"],
        )
    for name, p in bank.items():
        if name == "team":
            continue
        loss = metrics(p)
        for scope, k in scopes.items():
            if scope != "all" and name not in ("pair", "pose"):
                continue
            for key, b in loss.items():
                if (scope != "all" and key != "named") or (key == "support" and task.startswith("return")):
                    continue
                pred = target[key][k]
                ref = b[k]
                rows.append(
                    dict(
                        task=task,
                        metric=key,
                        split=split,
                        scope=scope,
                        ref=name,
                        n=k.sum(),
                        events=ok[k].sum(),
                        support=(ok[k] & (actor[k] != y[k]) & (opponent[k] != y[k])).sum(),
                        base=ref.mean(),
                        score=pred.mean(),
                        gain=(ref - pred).mean(),
                        correct=((a[k].argmax(1) == y[k]) & ok[k]).sum(),
                        ref_correct=((p[k].argmax(1) == y[k]) & ok[k]).sum(),
                        **stats(z["frame"].iloc[k], ref - pred),
                    )
                )
                if scope == "all" and key == "named":
                    print(
                        "score",
                        split,
                        task,
                        name,
                        round(rows[-1]["gain"], 6),
                        round(rows[-1]["series_low"], 6),
                        round(rows[-1]["series_high"], 6),
                        flush=True,
                    )


def calls(z, test, bank, split, task, y, lead, rows):
    actor, opp = z["i"], z["j"]
    shot = z["new"] if task == "return_update" else z["shot"]
    away = (actor[:, None] != S) & (opp[:, None] != S)
    for name, p in bank.items():
        if name not in ("pair", "team", "close"):
            continue
        modes = {"killer": p}
        if not task.startswith("return"):
            modes["support"] = p * away
        for metric, mass in modes.items():
            best = mass.max(1)
            who = mass.argmax(1)
            hit = (who == y) & (y >= 0)

            def report(scope, level, best=best, who=who, hit=hit, name=name, metric=metric):
                q = np.flatnonzero(test & (best >= level))
                if not len(q):
                    return
                take = q[first(z["r"][q], shot[q], best[q])]
                good = take[hit[take]]
                mask = who[take] == opp[take]
                win = z["frame"].win.to_numpy() == (who < 5)
                rows.append(
                    dict(
                        task=task,
                        metric=metric,
                        split=split,
                        model=name,
                        scope=scope,
                        threshold=level,
                        n=len(take),
                        events=len(good),
                        rate=hit[take].mean(),
                        forecast=best[take].mean(),
                        lead=np.median(lead[good]) / 64 if len(good) else np.nan,
                        one_second=(lead[good] >= 64).sum(),
                        other=((y[take] >= 0) & ~hit[take]).sum(),
                        early=((z["at"][take] < 64) & z["yes"][take]).sum(),
                        actor=(who[take] == actor[take]).sum(),
                        opponent=mask.sum(),
                        traded=z["returned"][good].sum(),
                        wins=win[good].sum(),
                    )
                )
                if split == "strict" and scope == "volume100" and name == "team":
                    order = take[np.argsort(-best[take])]
                    for b in np.r_[order[:1], order[hit[order] & (lead[order] >= 64)][:1], order[~hit[order]][:1]]:
                        print(
                            "sample",
                            task,
                            metric,
                            z["r"][b],
                            shot[b],
                            actor[b],
                            opp[b],
                            round(best[b], 4),
                            who[b],
                            y[b],
                            lead[b],
                            z["who"][b],
                            z["at"][b],
                            z["answer"][b],
                            z["after"][b],
                            flush=True,
                        )

            for level in (
                [0.05, 0.10, 0.15, 0.20, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] if split == "strict" else [0.10, 0.25, 0.5]
            ):
                report("first", level)
            if split != "strict":
                continue
            q = np.flatnonzero(test)
            order = np.sort(best[q[first(z["r"][q], -best[q], best[q])]])
            for k in (100, 250):
                if len(order) >= k and order[-k] > 0:
                    report("volume" + str(k), order[-k])
            for lo, hi in pairwise([0, 0.05, 0.10, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]):
                m = test & (best >= lo) & (best < hi)
                if m.any():
                    rows.append(
                        dict(
                            task=task,
                            metric=metric,
                            split=split,
                            model=name,
                            scope="bin",
                            threshold=lo,
                            n=m.sum(),
                            events=hit[m].sum(),
                            rate=hit[m].mean(),
                            forecast=best[m].mean(),
                        )
                    )


def update(z):
    # New landmark: this first kill is now known. Do not carry any of
    # these updated indicators back into the first shot forecasts.
    n = len(z["r"])
    with np.load(OUT / "popfire-local.npz") as f:
        t = f["events"]
    t = t[t[:, 5] <= 2]
    killer = z["who"]
    victim = np.where(z["win"], z["j"], z["i"])
    now = z["shot"] + z["at"]
    rows = np.flatnonzero(z["yes"])
    # One copy of a gun death, most recent eligible prior shot.
    ix = rows[np.argsort(-z["shot"][rows], kind="stable")]
    _, u = np.unique(np.c_[z["r"], now, killer, victim][ix], axis=0, return_index=True)
    use = np.zeros(n, bool)
    use[ix[u]] = True
    live = z["live"].copy()
    recent = np.zeros((n, 10, 8))
    for k in np.flatnonzero(use):
        r = z["r"][k]
        lo, hi = np.searchsorted(t[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, hp = t[lo:hi].T
        dt = tick - now[k]
        deaths = (kind == 1) & (tick > z["shot"][k]) & (dt <= 0) & (j >= 0)
        live[k, j[deaths]] = False
        past = (dt <= 0) & (dt > -32) & (i >= 0) & (gun > 0)
        fire = past & (kind == 2)
        hurt = past & (kind == 0) & (hp > 0) & (j >= 0) & (i // 5 != j // 5)
        direct = killer[k]
        recent[k, i[fire], 0] = 1
        recent[k, i[fire & (dt > -8)], 1] = 1
        np.add.at(recent[k, :, 2], i[fire], 1)
        recent[k, i[hurt], 3] = 1
        recent[k, j[hurt], 4] = 1
        recent[k, i[hurt & (j == direct)], 5] = 1
        recent[k, j[hurt & (i == direct)], 6] = 1
        np.add.at(recent[k, :, 7], j[hurt], hp[hurt] / 100)
    who = killer.clip(min=0)
    k = np.arange(n)
    valid = live & (who[:, None] // 5 != S // 5) & live[k, who, None] & use[:, None]
    assert not valid[k, victim].any()
    h = use & z["returned"]
    assert valid[k[h], z["answer"][h]].all()
    c = z["pose"][:, 1]
    g = z["lines"]
    frame = np.c_[
        z["at"] / 64,
        z["support"],
        z["win"],
        valid.sum(1),
        c[k, who, 5],
        z["near"][k, who, victim],
        z["same"],
        recent[k, who],
    ]
    close = np.stack([z["near"][k, who], z["near"][k, victim], c[:, :, 5] / 100], 2)
    field = np.concatenate([g[k, :, who], g[k, who]], axis=2)
    z.update(new=now, valid_next=valid, take=use, new_state=frame, first_pose=field, last_fire=recent, nearby=close)
    print("kill clocks", use.sum(), "returns", h.sum(), flush=True)


def repriced(z, split):
    position = z["first_pose"]
    hit = z["last_fire"]
    eligible = z["valid_next"]
    use = z["take"]
    frame = z["new_state"]
    models = {
        "team": np.concatenate([z["nearby"], hit, position], 2),
        "close": np.concatenate([z["nearby"], hit], 2),
        "past": np.concatenate([z["nearby"], position], 2),
    }
    if split == "strict":
        alt = np.tile(S, (len(frame), 1))
        for count in range(2, 5):
            r, k = np.where(eligible & (eligible.sum(1)[:, None] == count))
            alt[r, k] = np.roll(k.reshape(-1, count), 1, axis=1).ravel()
        models["wrong"] = np.concatenate([z["nearby"], hit, position[np.arange(len(frame))[:, None], alt]], 2)
    context = dict(ok=eligible, yes=z["returned"], outcome=z["answer"])
    preds = {}
    ok = use & eligible.any(1)
    for key, x in models.items():
        p = np.zeros_like(eligible, float)
        state = np.c_[frame, (x * eligible[:, :, None]).max(1)]
        for a, b in zip(*z["folds"][split], strict=True):
            tr = a & ok
            te = b & ok
            if te.any():
                p[te] = odds(state, tr, te, z["returned"])[:, None] * identity(x, tr, te, context)
        preds[key] = p
    return preds


def evaluate(z, bank, p, test, split, rows):
    current = repriced(z, split)
    actual = test & z["take"]
    score(z, actual, current, split, "return_update", z["answer"], rows)
    calls(z, actual, current, split, "return_update", z["answer"], z["after"] - z["at"], rows)
    returned, cond, late = aftermath(z, bank, test, p, split)
    delayed = np.where(z["at"] >= 64, z["who"], -1)
    for task, ref, target, m, clock in [
        ("first", p, z["who"], test, z["at"]),
        ("late", late, delayed, test, z["at"]),
        ("return", returned, z["answer"], test, z["after"]),
        ("return_given", cond, z["answer"], test & z["yes"], z["after"]),
    ]:
        score(z, m, ref, split, task, target, rows)
        if task != "return_given":
            calls(z, m, ref, split, task, target, clock, rows)


def main():
    z = read()
    events(z)
    bank = features(z)
    update(z)
    rows = []
    for split in z["folds"]:
        active, p = fit(z, bank, split)
        evaluate(z, bank, p, active, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "zinniacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
