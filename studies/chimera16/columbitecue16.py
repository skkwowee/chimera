"""Columbite. Can a third player close a duel before the line reopens?

Use Tantalite's 5,769 preplant development readings. Both opponents
alive now, clear head or chest ray in at least one direction 250 ms
earlier and neither now under a smoke proxy. Either member need only
be present. Neither must be involved in the anchoring wound. Call
the larger horizontal mover focal. Never require future survival,
a future shot, or an active round at the deadline. Spectator only.
Recorded sounds, ray openings and aim do not establish perception,
coordination, choice, or a causal effect.

Competing events through 32 ticks. Recontact takes priority, any gun
HP between the two or a sampled opening with both alive at tick 16
or 32. Otherwise the first opposing gun kill from outside the pair
on either member counts as an interruption. Ties and neither form the
residual class. Primary is summed three-state Brier on interruption
of focal, rival or neither, comparing Full to Current on strict folds.

Estimate either interruption with one pooled logistic model over both
roles, excluding opposite interruption only on training rows. Normalize
both odds against the common residual. Pair includes prior exposure,
aim and recent actions of the pair. Current adds active outside shooters,
their alignment, third-party fire, earlier HP, competing aim and cover.
Full adds recent cue responses plus projected firing lines at 125 and
375 ms and the nearest earlier reopening along the pair's paths.
Rewind interpolates eye and chest positions every two ticks, under
current smoke. Hold third players still while rewinding. For projections
hold gaze and stance, cap head and chest travel at walls. No hull, floor
or acceleration. Reverse flips velocity. Stale lags velocities by 125 ms.
Wrong substitutes another living teammate's motion where possible.
Scramble permutes recent fire and alignment among eligible outside
shooters at fixed current and projected lines. No sight or event from
the label interval enters a predictor.

Compare direct Tantalite Edge with factoring recontact conditional on
neither interruption. Price the four outcomes for subsequent pair HP
by tick 96, either death by tick 128 and final focal-side win. Use
training-only logistic conditionals on Tantalite Raw plus outcome
indicators. Sum over all possible branches at prediction. Pair_only
uses the Tantalite compact path conditioning on recontact only. Direct
adds Full to Edge on both sides. Joint prices both deaths including
their dependence. Bootstrap whole series with predictions fixed.
First takes the earliest clock and roster-order pair per round. Repeated
readings can overlap. All secondary results exploratory.

Raw and Pair use regularized logistic fits, their extra feature blocks
use one joint Newton update. Direct joint loss uses independent death
marginals. After initial inspection also try Link, preserving both
marginals under a conditional odds ratio learned from training. Divert
tests whether either player is already returning fire at a third
opponent. Add interactions between earlier hits, shifted aim, recent
fire and current or projected alignment to Motion_only. Divert_wrong
uses borrowed motion for those probes. Joint and Divert_joint mix the
respective predicted joint deaths with the same conditional win prices.
Alert on the first qualifying forecast in each round, naming the
possible victim. Lead counts seconds on hits. The model does not name
the outsider. Examples inspect them only in hindsight.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tantalitecue16 import (
    OUT,
    TriangleMesh,
    assess,
    blocks,
    clear,
    clouds,
    cohort,
    degrees,
    expit,
    eye,
    forecast,
    groups,
    logistic,
    norm,
    obscured,
    rotate,
    rtcore_scene,
    window,
)


def outcomes(z, y):
    with np.load(OUT / "popfire-local.npz") as data:
        e = data["events"]
    a, e = window(e, z["r"], z["tick"], 128)
    _, tick, i, j, gun, kind, _ = e.T
    f = z["f"][a]
    g = z["g"][a]
    gap = tick - z["tick"][a]
    kill = (kind == 1) & (gun == 1) & (i >= 0) & (i // 5 != j // 5)
    ext = kill & (i != f) & (i != g)

    def lag(m):
        out = np.full(len(z["f"]), 999)
        np.minimum.at(out, a[m], gap[m])
        return out

    delay = np.c_[lag(ext & (j == f)), lag(ext & (j == g))]
    risk = (delay <= 32) & (delay < delay[:, ::-1]) & ~y["contact"][:, None]
    assert not (risk.sum(1) > 1).any()
    other = lag((kind == 1) & (j == g))
    y["rival"] = other <= 128
    np.testing.assert_array_equal(y["death"], lag((kind == 1) & (j == f)) <= 128)
    assert not (risk.any(1) & y["damage"]).any()
    assert (y["death"][risk[:, 0]]).all() and (y["rival"][risk[:, 1]]).all()
    killer = np.full(len(risk), -1)
    use = ext & (((j == f) & risk[a, 0]) | ((j == g) & risk[a, 1])) & (gap == delay[a].min(1))
    killer[a[use]] = i[use]
    assert (risk.any(1) == (killer >= 0)).all()
    print(
        "interruptions",
        risk.sum(0),
        "simultaneous",
        ((delay[:, 0] == delay[:, 1]) & (delay[:, 0] <= 32)).sum(),
        flush=True,
    )
    return risk, delay.min(1), killer


def layout(z):
    n = len(z["r"])
    row = np.arange(2 * n)
    u = row // 2
    p = np.c_[z["f"], z["g"]].ravel()
    q = np.c_[z["g"], z["f"]].ravel()
    live = z["x"][:, 0, :, 5] > 0
    id_ = np.arange(10)
    candidates = live[u] & (p[:, None] // 5 != id_ // 5) & (id_ != q[:, None])
    return row, u, p, q, live, candidates


def geometry(z):
    row, u, p, q, live, candidates = layout(z)
    frame = z["frame"]
    bank = clouds(frame)
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    head = eye(now)
    body = now[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    fresh = now[:, :, :3] - mid[:, :, :3]
    stale = mid[:, :, :3] - old[:, :, :3]
    alt = rotate(live)
    modes = dict(fresh=fresh, reverse=-fresh, stale=stale, wrong=fresh[np.arange(len(live))[:, None], alt])
    # Each record is a potential outside shooter against a named target.
    obs = {name: np.zeros((len(row), 10, 2, 2), float) for name in ("back", *modes)}
    depth = np.zeros(len(row))
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def lane(h, b, c, r, scene=scene):
            return (clear(scene, h, b) | clear(scene, h, c)) & ~obscured(bank, r, h, c)

        # Search backward for the most recent center-line opening. Track
        # an explicit no-opening state if today's smoke masks the old line.
        tick = np.full(len(idx), 99)
        slots = np.c_[z["f"][idx], z["g"][idx]]
        ix = idx[:, None]
        left = head[ix, slots].copy()
        center = body[ix, slots].copy()
        for t in range(2, 17, 2):
            k = (t - 1) // 8
            before = z["x"][ix, k, slots]
            after = z["x"][ix, k + 1, slots]
            pos = before + (after - before) * (t / 8 - k)
            h = eye(pos)
            c = pos[:, :, :3].copy()
            c[:, :, 2] += 45 - 14 * pos[:, :, 11]
            line = lane(h[:, 0], h[:, 1], c[:, 1], idx) | lane(h[:, 1], h[:, 0], c[:, 0], idx)
            use = line & (tick > t)
            tick[use] = t
            left[use] = h[use]
            center[use] = c[use]
        units = (idx[:, None] * 2 + np.arange(2)).ravel()
        depth[units] = np.repeat(np.where(tick < 99, (18 - tick) / 16, 0), 2)
        m, r = np.where(candidates[units])
        a = units[m]
        rr = u[a]
        target = p[a]

        def projected(h, c, v, scene=scene):
            speed = norm(v)
            raw = np.ascontiguousarray(v / speed[:, None].clip(0.001), dtype="f")
            raw[speed < 0.001] = [1, 0, 0]
            length = np.minimum(*(scene.run(np.ascontiguousarray(o, dtype="f"), raw, query="DISTANCE") for o in (h, c)))
            return raw * np.minimum(speed, (length - 1).clip(0))[:, None]

        gun = now[rr, r]

        def opportunity(start, h, c, gun=gun, rr=rr, lane=lane):
            opening = lane(start, h, c, rr)
            # Carry the outside player's actual view direction forward.
            yaw, pitch = np.deg2rad(gun[:, 3:5]).T
            forward = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            rel = c - start
            angle = np.rad2deg(np.arccos(((rel * forward).sum(1) / norm(rel).clip(1)).clip(-1, 1)))
            return np.c_[opening, np.exp(-angle / 10)]

        h = left.reshape(-1, 3)[m]
        c = center.reshape(-1, 3)[m]
        obs["back"][a, r, 0] = opportunity(head[rr, r], h, c) * (depth[a, None] > 0)
        for key, v in modes.items():
            for j, step in enumerate((1, 3)):
                v0 = projected(head[rr, r], body[rr, r], step * v[rr, r])
                v1 = projected(head[rr, target], body[rr, target], step * v[rr, target])
                at = opportunity(head[rr, r] + v0, head[rr, target] + v1, body[rr, target] + v1)
                obs[key][a, r, j] = at
        del scene, mesh, tri
    return obs, depth


def threat(z):
    row, u, p, q, live, candidates = layout(z)
    obs, depth = geometry(z)
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    aim = degrees(now)
    before = degrees(old)
    a = np.arange(10)
    health = now[u, p, 5]
    activity = z["activity"]
    velocity = norm(now[u, p, :3] - mid[u, p, :3])
    oldspeed = norm(mid[u, p, :3] - old[u, p, :3])
    incoming = z["seen"][u, :, p]
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    held = np.exp(-aim[u, :, p] / 12)
    pair = np.c_[
        row % 2,
        p < 5,
        z["age"][u] / 64,
        z["frame"].seconds.to_numpy()[u] / 90,
        health / 100,
        health < 35,
        now[u, p, 6] / 100,
        now[u, p, 7] / 4500,
        now[u, p, 11],
        ready[u, p],
        (now[u, p, 14] > 0),
        candidates.sum(1),
        live[u].sum(1),
        np.exp(-activity[u, p, :3] / 12),
        np.exp(-aim[u, p, q] / 10),
        np.exp(-aim[u, q, p] / 10),
        np.exp(-z["last_hit"][u, q, p] / 12),
        incoming.sum(1),
        (held * incoming * ready[u]).max(1),
        z["seen"][u, p].sum(1),
        velocity / 30,
        oldspeed / 30,
        (velocity < 4) & (oldspeed > 10),
        depth,
    ]
    # Geometry of the other shooters and their competing lines to the
    # target's teammates. Slots outside the candidate set cannot fire.
    oldline = z["past"][u, :, p]
    seen = z["seen"][u, p]
    alarm = np.exp(-aim[u, p] / 10)
    gap = norm(now[u, :, :3] - now[u, p, None, :3])
    near = np.exp(-gap / 750)
    alt = (z["seen"][u] * np.exp(-aim[u] / 10) * (a != p[:, None, None])).max(2)
    prior = np.exp(-before[u, :, p] / 12)
    fast = np.exp(-activity[u, :, 0] / 10)
    wound = np.exp(-z["last_hit"][u, :, p] / 12)
    reply = np.exp(-z["last_hit"][u, p] / 12)
    current = held * ready[u]
    unseen = candidates & ~incoming
    # A reported step or gun event from the target in the earlier
    # quarter-second bin, with living teammates of the listener masked
    # when they emitted in the same bin within nominal range.
    audio = []
    for code, radius in enumerate((1100, 2000)):
        pulse = z["emit"][:, 1, code] & (old[:, :, 5] > 0)
        dist = norm(old[:, None, :, :3] - old[:, :, None, :3])
        heard = (dist < radius) & pulse[:, None]
        same = (a[:, None] // 5 == a[None] // 5) & (a[:, None] != a[None])
        cue = heard[u, :, p] & ~(heard & same).any(2)[u]
        audio.extend([cue, cue * (held - prior).clip(0), cue * held * incoming])

    def pool(*args):
        return np.column_stack([(candidates * v).max(1) for v in args])

    def present(order):
        def take(x):
            return x[row[:, None], order]

        v = take(current)
        burst = take(fast)
        hit = take(wound)
        return pool(
            near,
            oldline,
            incoming,
            seen,
            incoming * near,
            oldline * incoming,
            burst,
            hit,
            take(reply),
            take(prior),
            v,
            alarm,
            incoming * v,
            incoming * v * burst,
            v * burst,
            oldline * v,
            (v - take(prior)).clip(0),
            v * hit,
            v * take(alt),
            v * incoming * (1 - take(alt)),
            unseen * v,
            unseen * hit,
            oldline * take(prior),
            alarm * incoming * v,
            incoming * v * (health[:, None] < 40),
            incoming * burst * (health[:, None] < 40),
        )

    def future(k, order):
        def take(x):
            return x[row[:, None], order]

        view, align = obs[k].transpose(3, 0, 1, 2)
        lane = view.max(2)
        tracked = (view * take(align)).max(2) * take(ready[u])
        # Keep lines and possible firing positions fixed under scrambling.
        return pool(
            lane,
            lane * tracked,
            lane * take(current),
            lane * tracked * take(fast),
            lane * take(wound),
            lane * tracked * unseen,
            lane * tracked * alarm,
            lane * tracked * (health[:, None] < 40),
        )

    order = np.broadcast_to(a, candidates.shape)
    peer = rotate(candidates)
    direct = present(order)
    audio = np.column_stack([pool(v) for v in audio])
    back = future("back", order)
    fresh = future("fresh", order)
    forms = dict(
        current=direct,
        return_only=np.c_[direct, back],
        motion_only=np.c_[direct, fresh],
        no_sound=np.c_[direct, back, fresh],
        full=np.c_[direct, back, fresh, audio],
        scramble=np.c_[present(peer), future("back", peer), future("fresh", peer), audio],
    )
    for k in ("wrong", "stale", "reverse"):
        forms[k] = np.c_[direct, back, future(k, order), audio]

    # Did the apparent retreating player switch to another attacker?
    # Interactions are shooter-specific before taking the maximum.
    def diversion(k):
        view, align = obs[k].transpose(3, 0, 1, 2)
        arc = (view * align).max(2)
        beam = np.maximum(held * incoming, arc)
        traded = np.maximum(wound, reply)
        switch = alarm * (1 - np.exp(-aim[u, p, q, None] / 10))
        loaded = ready[u] * beam
        return pool(
            switch * traded,
            reply * held,
            reply * beam,
            reply * switch,
            reply * fast,
            traded * fast * alarm,
            traded * loaded,
            beam * fast,
            loaded * switch,
            loaded * switch * fast,
            beam * alarm,
            beam * fast * (1 - take_hp),
            beam * (1 - take_hp) ** 2,
            reply * alarm * view.max(2),
        )

    take_hp = health[:, None] / 100
    forms["divert"] = np.c_[direct, fresh, diversion("fresh")]
    forms["divert_wrong"] = np.c_[direct, future("wrong", order), diversion("wrong")]
    print(
        "threat",
        pair.shape,
        forms["full"].shape,
        "opening, width",
        np.mean(depth > 0),
        np.mean(candidates.sum(1)),
        flush=True,
    )
    return pair, forms, candidates.any(1), depth, obs


def competition(pair, forms, eligible, risk, cv):
    train, test = (np.repeat(mask, 2, axis=1) for mask in cv)
    use = eligible & ~risk[:, ::-1].ravel()
    seen, models = forecast(pair, forms, dict(outside=risk.ravel()), (train & use, test))
    assert seen.all()
    pred = {}
    for name, p in models["outside"].items():
        p = np.where(eligible, p, 0).clip(0, 1 - 1e-10).reshape(-1, 2)
        weight = np.c_[p / (1 - p), np.ones(len(p))]
        pred["pair" if name == "raw" else name] = weight / weight.sum(1, keepdims=True)
    return pred


def paths(base, edge, direct, y, risk, third, cv):
    use = ~risk.any(1)
    # Train on the non-interrupted cases, then integrate their predicted
    # mass over every held reading, including the interrupted ones.
    _, conditional = forecast(base, dict(edge=edge), dict(contact=y["contact"]), (cv[0] & use, cv[1]))
    chance = conditional["contact"]["edge"]
    law = {k: np.c_[p[:, :2], p[:, 2] * chance, p[:, 2] * (1 - chance)] for k, p in third.items()}
    # State order focal lost to third, rival lost to third, recontact, none.
    event = np.c_[risk, y["contact"]]
    actual = np.c_[event, ~event.any(1)]
    assert (actual.sum(1) == 1).all()
    bank = {k: {name: direct[k][name] for name in ("raw", "edge", "direct")} for k in direct}
    for k in ("pair", "current", "full", "wrong", "reverse", "stale", "scramble", "divert", "divert_wrong"):
        bank["contact"][k] = law[k][:, 2]
    n = len(base)
    for task in ("death", "rival", "damage", "win"):
        for k in (
            "pair_only",
            "pair",
            "current",
            "full",
            "wrong",
            "reverse",
            "stale",
            "scramble",
            "divert",
            "divert_wrong",
            "oracle",
        ):
            bank[task][k] = np.full(n, np.nan)
    bank["win"]["joint"] = np.full(n, np.nan)
    bank["win"]["both_oracle"] = np.full(n, np.nan)
    joint = {k: np.full((n, 4), np.nan) for k in ("pair", "current", "full", "divert", "direct_link", "pair_only_link")}
    for k in ("direct_link", "pair_only_link", "divert_joint"):
        bank["win"][k] = np.full(n, np.nan)
    for name in ("raw", "edge", "direct"):
        f = bank["death"][name]
        g = bank["rival"][name]
        joint[name] = np.c_[(1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g]
    for tr, te in zip(*cv, strict=True):
        train = base[tr].astype(float)
        design = np.c_[np.ones(n), ((base - train.mean(0)) / train.std(0).clip(0.025)).clip(-5, 5)]
        x = design[tr]
        u = design[te]

        def conditional_prices(target, condition, x=x, u=u, tr=tr):
            condition = condition.reshape(n, -1)
            coef = logistic(np.c_[x, 6 * condition[tr]], target[tr], penalty=100)
            score = u @ coef[: x.shape[1]]
            offset = np.r_[6 * coef[x.shape[1] :], 0]
            return expit(score[:, None] + offset)

        for k in ("death", "rival", "damage", "win"):
            first = conditional_prices(y[k], y["contact" if k != "win" else "death"])
            prior = bank["contact"]["edge"][te] if k != "win" else bank["death"]["pair_only"][te]
            bank[k]["pair_only"][te] = first[:, 1] + prior * (first[:, 0] - first[:, 1])
            price = conditional_prices(y[k], event)
            if k == "death":
                price[:, 0] = 1
                f_price = price
            if k == "rival":
                price[:, 1] = 1
            if k == "damage":
                price[:, :2] = 0
            bank[k]["oracle"][te] = (price * actual[te]).sum(1)
            for name in ("pair", "current", "full", "wrong", "reverse", "stale", "scramble", "divert", "divert_wrong"):
                bank[k][name][te] = (price * law[name][te]).sum(1)
        # P(other loss | focal loss, state), then jointly price both losses.
        coef = logistic(np.c_[x, 6 * event[tr], 6 * y["death"][tr]], y["rival"][tr], penalty=100)
        g_logit = (u @ coef[:-4])[:, None] + np.r_[6 * coef[-4:-1], 0]
        g0, g1 = expit(g_logit), expit(g_logit + 6 * coef[-1])
        g0[:, 1] = g1[:, 1] = 1
        likelihood = np.stack([(1 - f_price) * (1 - g0), f_price * (1 - g1), (1 - f_price) * g0, f_price * g1], 2)
        for name in ("pair", "current", "full", "divert"):
            joint[name][te] = (law[name][te, :, None] * likelihood).sum(1)
        losses = np.eye(4)[y["death"] + 2 * y["rival"]]
        prices = conditional_prices(y["win"], losses[:, 1:])[:, [3, 0, 1, 2]]
        bank["win"]["joint"][te] = (joint["full"][te] * prices).sum(1)
        bank["win"]["both_oracle"][te] = (losses[te] * prices).sum(1)
        # Further joint baseline: preserve both predicted marginals and
        # fit a single conditional odds ratio on outer-training rows.
        link = logistic(np.c_[x, 6 * y["death"][tr]], y["rival"][tr], penalty=100)
        ratio = np.exp(6 * link[-1])
        for source in ("direct", "pair_only"):
            f = bank["death"][source][te]
            g = bank["rival"][source][te]
            b = 1 + (ratio - 1) * (f + g)
            both = 2 * ratio * f * g / (b + np.sqrt(b * b - 4 * (ratio - 1) * ratio * f * g))
            aligned = np.c_[1 - f - g + both, f - both, g - both, both]
            joint[source + "_link"][te] = aligned
            bank["win"][source + "_link"][te] = (aligned * prices).sum(1)
        bank["win"]["divert_joint"][te] = (joint["divert"][te] * prices).sum(1)
    return actual, law, losses, joint, bank


def slot(j):
    return ("T" if j < 5 else "CT") + str(j % 5 + 1) if j >= 0 else "-"


def calls(rows, z, y, risk, third, delay, killer, bank, depth, obs, leads):
    pred = third["full"][:, :2]
    side = pred.argmax(1)
    a = np.arange(len(side))
    focus = 2 * a + side
    _, u, p, q, _, eligible = layout(z)
    alarm = pred.max(1)
    for task, score, flag, threshold in (
        ("interrupt", alarm, risk[a, side], 0.2),
        ("contact", bank["contact"]["full"], y["contact"], 0.55),
    ):
        eligible_rows = np.flatnonzero(score >= threshold)
        first = eligible_rows[np.unique(z["r"][eligible_rows], return_index=True)[1]]
        hit = first[flag[first]]
        miss = first[~flag[first]]
        when = delay if task == "interrupt" else leads["contact"]
        rows.append(
            dict(
                split="strict",
                scope="first_call",
                task=task,
                model="full",
                n=len(first),
                rounds=len(np.unique(z["r"])),
                threshold=threshold,
                hits=len(hit),
                forecast=score[first].mean(),
                observed=flag[first].mean(),
                lead=np.median(when[hit]) / 64,
                lead16=(when[hit] >= 16).sum(),
            )
        )
        print("first", task, len(first), len(hit), score[first].mean(), flush=True)
        if task != "interrupt":
            continue

        # Offline diagnostics, chosen after scoring. No event identity in predictions.
        def detail(i, flag=flag, score=score):
            row = z["frame"].iloc[i]
            j = focus[i]
            m = killer[i]
            if m < 0:
                angle = np.exp(-degrees(z["x"][i : i + 1, 0])[0, :, p[j]] / 10)
                m = ((z["seen"][i, :, p[j]] + 0.25) * angle * eligible[j]).argmax()
            print(
                "example",
                row.series,
                row.demo,
                row["round"],
                z["tick"][i],
                "age",
                z["age"][i],
                slot(p[j]),
                "versus",
                slot(q[j]),
                "outside",
                slot(m),
                "killer",
                slot(killer[i]),
                "tick+",
                delay[i] if flag[i] else "miss",
                "forecast",
                np.round(
                    [
                        score[i],
                        third["pair"][i, side[i]],
                        third["current"][i, side[i]],
                        third["divert"][i, side[i]],
                        bank["contact"]["edge"][i],
                        bank["contact"]["full"][i],
                    ],
                    3,
                ),
                "present",
                int(z["seen"][i, m, p[j]]),
                "back",
                obs["back"][j, m, 0, 0],
                "future",
                obs["fresh"][j, m, :, 0],
                "depth",
                depth[j],
                "focal win",
                y["win"][i],
                flush=True,
            )

        visible = z["seen"][u[focus], killer, p[focus]]
        for part in (hit, miss, hit[delay[hit] >= 16], hit[~visible[hit]]):
            if len(part):
                detail(part[score[part].argmax()])
        for i in np.flatnonzero((z["tick"] == 79603) & (z["frame"].series.astype(str).to_numpy() == "2389979")):
            detail(i)


def report(rows, z, split, task, actual, pred, model="full"):
    for value in pred.values():
        assert np.isfinite(value).all() and value.min() >= -1e-6 and value.max() <= 1.000001
        if value.ndim == 2:
            np.testing.assert_allclose(value.sum(1), 1, atol=1e-6)
    assess(rows, z, z["frame"], split, task, actual, pred, [model])
    print(split, task, {k: round(float(np.square(p - actual).sum() / len(p)), 6) for k, p in pred.items()}, flush=True)


def main():
    d, z, y, leads = cohort()
    risk, delay, killer = outcomes(z, y)
    base, duel, _, _ = blocks(z)
    pair, forms, v, depth, obs = threat(z)
    edge = duel["edge"]
    add = np.c_[edge, forms["full"].reshape(len(base), -1)]
    labels = {k: y[k] for k in ("death", "contact", "rival", "damage", "win")}
    rows = []
    for split, cv in groups(d, z):
        third = competition(pair, forms, v, risk, cv)
        report(rows, z, split, "interrupt", np.c_[risk, ~risk.any(1)], third)
        _, pred = forecast(base, dict(edge=edge, direct=add), labels, cv)
        event, law, losses, joint, bank = paths(base, edge, pred, y, risk, third, cv)
        report(rows, z, split, "race", event, law)
        report(rows, z, split, "joint", losses, joint)
        for key, target in labels.items():
            report(rows, z, split, key, target, bank[key])
            if key == "win":
                names = ("joint", "raw", "pair_only", "current", "pair_only_link", "direct_link", "divert_joint")
                assess(rows, z, z["frame"], split, key, target, {k: bank[key][k] for k in names}, ["joint"])
        for key, label, candidates in (
            ("interrupt", np.c_[risk, ~risk.any(1)], third),
            ("death", labels["death"], bank["death"]),
        ):
            assess(
                rows,
                z,
                z["frame"],
                split,
                key,
                label,
                {k: candidates[k] for k in ("divert", "current", "full", "divert_wrong")},
                ["divert"],
            )
        if split == "strict":
            calls(rows, z, y, risk, third, delay, killer, bank, depth, obs, leads)
    pd.DataFrame(rows).to_csv(OUT / "columbitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
