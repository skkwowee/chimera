"""Quartz. Predicting who retakes a numerical lead after an equalizer.

Development only. A unique opposing firearm death at an active clock
takes a side down from a one-player lead to level teams. Classify the
first subsequent imbalance within 128 ticks or round end. Regain means
the previous leaders lead again. Swing means the side that just tied now
leads. Hold means no lead. All deaths count, even utility and suicides.
Same-tick deaths resolve together, skipping a still-level tick. Names
require one opposing gun kill to be the only death on the decisive tick.
All other events are null in that separate score. Retained means the
first new leader also has more survivors at the end of the window.
Late requires strictly over one second of additional lead to the first
imbalance. Earlier events are misses. No realized event enters inference.

Primary strict summed three-class Brier for Joint versus Static at the
equalizer. A second read at +32 ticks retains only rounds still running
and level throughout. Both use the original deadline. Stale is refit on
the identical active reads with frozen equalizer features. Scores are
not comparable across different risk sets. First considers only the
earliest eligible equalizer per round. Multiple clocks can overlap.

Near uses current health, gear, timing, proximity, actor and prior kill
history, motion, shots, steps and injuries. Static adds current sight,
smoke, aim, teammate overlap and navigation estimates from the equalizer.
Joint projects every surviving player for four quarter-second steps at
the last 16 ticks' horizontal pace, capped at 250 units/second. Stop
on obstruction at head or torso. Freeze stance, facing and smoke at
the read. Estimate overlap only on the same target and step. Single
omits overlap terms. Reverse negates all velocities. Wrong shifts ally
access to a different living opponent where possible. No_chain removes
prior deaths from Joint but keeps current actor, movement and recent
discharge and damage. These opportunities need not represent perceived
sight, actual routes or attempts to coordinate.

Fit occurrence and direction separately on training rows. Conditional
identity learns the next killer within each side among unique gun events.
Estimate the fraction of nameable events by side on the training fold.
Late and Retained multiply the directional forecast by a conditional
training model for that event, never using the held event or direction.
All logistic and softmax models use ridge 80 and training-only scaling.
Exploratory Shooter and Victim hold the corresponding model's occurrence
probability fixed. They reassign direction based on a conditional softmax
over all live players to score who shoots or dies among nameable events.
Both averages those implied direction probabilities. Name probabilities
use the new Shooter scores renormalized within each side. Direct estimates
the two late directions independently and caps their total at one. Late_name
uses the Joint or Static name distribution within the former leading side
and the probability of its regaining the lead after more than one second.
Shared uses the first clock in a round where any of Static, Joint and
Both_joint reaches 40% for a name on the former leading team. Compare
their top names on those identical clocks, even if below threshold.
A positive gain favors the Model column. Scores include a null state
except for binary Regain. ECE, rate and correct refer to the highest
non-null forecast in each row. Round_won counts correct calls where the
indicated side also wins the round. Retained counts correct calls where
that side leads at the horizon. Stale names still require current life.
Strict excludes event, both teams and map. Other refit panels overlap.
Gain is reduced Brier. Intervals resample series with predictions fixed.
Alerts are the first threshold crossing per round per read, leader or
actor as specified. Ties at an instant go to higher probability then
lower slot. Lead is mean seconds on correct calls. All secondary tests
are exploratory and spectator only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from peonycue16 import (
    OUT,
    TriangleMesh,
    aim,
    clear,
    clouds,
    dot,
    frames,
    grid,
    logistic,
    normalize,
    obscured,
    rtcore_scene,
    samples,
    slot,
    stats,
    unit,
)
from redbudcue16 import identity
from scipy.special import expit

SLOT = np.arange(10)
AGES = (0, 32)


def events(z):
    h = np.flatnonzero(z["active"])
    x = z["grid"][h, 3]
    count = (x[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    h = h[count[:, 0] == count[:, 1]]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    keep = []
    data = []
    audio = []
    history = []
    for k in h:
        r, t, b, a = z["kills"][k]
        lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, hp = ev[lo:hi].T
        dt = tick - t
        death = (j >= 0) & (kind == 1)
        if (death & (dt == 0)).sum() != 1:
            continue
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
        hurt = opp & (kind == 0) & (hp > 0)
        shot = (i >= 0) & (kind == 2) & (gun == 1)
        step = (i >= 0) & (kind == 3)
        former = a // 5
        earlier = death & (dt < 0)
        before = np.bincount(j[earlier] // 5, minlength=2)
        assert before[former] + 1 == before[1 - former]
        delay = (t - tick[earlier]).min(initial=999)
        prior = earlier & (dt == -delay)
        prev = np.unique(i[prior & opp])
        prior_id = prev[0] if len(prev) == 1 else -1
        traded = earlier & opp & (i == a) & (dt >= -128)
        chain = death & (dt < 0) & (dt >= -128)
        actor = np.stack([(prior_id == SLOT) * (delay <= 128), np.bincount(i[chain & opp], minlength=10)], 1)
        timeline = np.zeros((2, 10, 7))
        for u, age in enumerate(AGES):
            valid = (dt > age - 32) & (dt <= age)
            for col, (mask, who) in enumerate(
                (
                    (shot, i),
                    (step, i),
                    (hurt, i),
                    (hurt, j),
                    (hurt & (j == b), i),
                    (hurt & (i == b), j),
                    (hurt & (i != b), i),
                )
            ):
                sel = valid & mask
                timeline[u, :, col] = np.bincount(who[sel], minlength=10)
        future = death & (dt > 0) & (dt <= min(128, z["remaining"][k]))
        delta = np.bincount(dt[future], weights=np.where(j[future] // 5 == former, -1, 1), minlength=129).cumsum()
        first = np.flatnonzero(delta != 0)
        when = first[0] if len(first) else 999
        lead = (0 if delta[when] > 0 else 1) if len(first) else 2
        end = 0 if delta[-1] > 0 else 1 if delta[-1] < 0 else 2
        fatal = future & (dt == when)
        clear_id = (fatal.sum() == 1) and opp[fatal].item()
        who = i[fatal].item() if clear_id else -1
        victim = j[fatal].item() if clear_id else -1
        if clear_id:
            assert (who // 5 == former) == (lead == 0)
        keep.append(k)
        data.append((when, lead, end, who, victim, min(delay, 320), chain.sum(), traded.sum(), prior_id))
        audio.append(timeline)
        history.append(actor)
    h = np.array(keep)
    r, tick, b, a = z["kills"][h].T
    order = np.lexsort((tick, r))
    np.testing.assert_array_equal(order, np.arange(len(h)))
    when, lead, end, who, victim, delay, chain, trade, prior = np.array(data).T
    frame = z["frame"].iloc[h].reset_index(drop=True).assign(seconds=z["seconds"][h])
    risk = np.stack([(when > age) & (z["remaining"][h] > age) for age in AGES], 1)
    for read, age in enumerate(AGES):
        live = z["grid"][h, 3 + age // 8, :, 5] > 0
        count = live[risk[:, read]].reshape(-1, 2, 5).sum(2)
        assert np.all(count[:, 0] == count[:, 1]) and np.all(count > 0)
        assert (live[np.flatnonzero(risk[:, read] & (who >= 0)), who[risk[:, read] & (who >= 0)]]).all()
        print(
            "read",
            age,
            "active",
            len(count),
            "labels",
            np.bincount(lead[risk[:, read]]),
            "named",
            np.sum((who >= 0) & risk[:, read]),
            "trade",
            np.sum((trade > 0) & risk[:, read]),
            flush=True,
        )
    return dict(
        h=h,
        r=r,
        tick=tick,
        b=b,
        a=a,
        frame=frame,
        when=when,
        lead=lead,
        end=end,
        who=who,
        victim=victim,
        delay=delay,
        chain=chain,
        trade=trade,
        prior=prior,
        audio=np.array(audio),
        history=np.array(history),
        risk=risk,
    )


def data():
    z = samples()
    z["grid"] = grid(z)
    z["g"] = frames(z, z["grid"])
    with np.load(OUT / "dahliabank-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z["paths"] = f["routes"]
    t = events(z)
    return z, t


def paths(z, t):
    ix, u = np.where(t["risk"])
    n = len(ix)
    df = t["frame"].iloc[ix].reset_index(drop=True)
    df["seconds"] += u / 2
    cloud = clouds(df)
    h = t["h"][ix]
    x = z["grid"][h, 3 + 4 * u]
    prior = z["grid"][h, 1 + 4 * u]
    live = x[:, :, 5] > 0
    assert (prior[:, :, 5][live] > 0).all()
    v = x[:, :, :3] - prior[:, :, :3]
    v[:, :, 2] = 0
    v /= np.linalg.norm(v, axis=2, keepdims=True).clip(min=62.5) / 62.5
    head = x[:, :, :3].copy()
    head[:, :, 2] += 64 - 18 * x[:, :, 11]
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    direction = aim(x)
    ready = (x[:, :, 14] <= 0) & (x[:, :, 9] <= 0) & (x[:, :, 8] > 0)
    raw = np.zeros((n, 9, 10, 10, 3), "f")
    for name, sub in df.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, i, j = np.where(live[sub, :, None] & live[sub, None, :] & (SLOT[:, None] // 5 != SLOT[None, :] // 5))
        r = sub[q]
        for rev in (0, 1):
            p = head[sub].copy()
            c = body[sub].copy()
            step = v[sub] * (1 - 2 * rev)
            for k in range(5):
                if not k and rev:
                    continue
                if k:
                    a, b = np.where(live[sub] & (np.linalg.norm(step, axis=2) > 0.01))
                    if len(a):
                        delta = step[a, b]
                        good = clear(scene, p[a, b], p[a, b] + delta) & clear(scene, c[a, b], c[a, b] + delta)
                        step[a[~good], b[~good]] = 0
                        p += step
                        c += step
                start = p[q, i]
                end = c[q, j]
                line = clear(scene, start, end) | clear(scene, start, p[q, j])
                ok = np.flatnonzero(line)
                if len(ok):
                    line[ok] &= ~obscured(cloud, r[ok], start[ok], end[ok])
                align = np.exp(-np.rad2deg(np.arccos(dot(direction[r, i], unit(end - start)).clip(-1, 1))) / 15)
                raw[r, k + 4 * rev, i, j, 0] = line
                raw[r, k + 4 * rev, i, j, 1] = line * align * ready[r, i]
                raw[r, k + 4 * rev, i, j, 2] = line * align
        del mesh, scene, tri
    bank = np.zeros((*t["risk"].shape, *raw.shape[1:]), "f")
    bank[ix, u] = raw
    return bank


def summarize(a, live):
    visible, armed, look = np.moveaxis(a, -1, 0)
    decay = np.exp(-np.arange(a.shape[1]) * 0.35)[None, :, None, None]
    incoming = armed.swapaxes(-1, -2)
    target = visible.sum(axis=2, keepdims=True) - visible
    support = armed.sum(axis=2, keepdims=True) - armed
    flank = incoming.sum(axis=3, keepdims=True) - incoming

    def best(v):
        return (decay * v).max(axis=(1, 3))

    core = np.stack(
        [
            best(visible),
            best(armed),
            best(look),
            best(incoming),
            best(armed * (1 - incoming)),
            visible.max(axis=3).mean(1),
            best(visible.swapaxes(-1, -2)),
        ],
        2,
    )

    def overlap(count, help_):
        return np.stack(
            [
                best(visible * (count > 0)),
                best(armed * (count > 0)),
                best(visible * help_),
                best(incoming * help_),
                best(armed * flank),
            ],
            2,
        )

    joint = overlap(target, support)
    # Permute only the supporting-player terms among living targets on that side.
    index = np.broadcast_to(SLOT, (len(a), 10)).copy()
    for side in (0, 1):
        valid = live & (side == SLOT // 5)
        rr, j = np.where(valid)
        count = valid.sum(1)
        offset = count.cumsum() - count
        index[rr, j] = j[offset[rr] + valid.cumsum(1)[rr, j] % count[rr]]
    lookup = index[:, None, None, :]
    wrong = overlap(np.take_along_axis(target, lookup, 3), np.take_along_axis(support, lookup, 3))
    return core, joint, wrong


def design(z, t, bank, u):
    h = t["h"]
    x = z["grid"][h, 3 + 4 * u]
    prior = z["grid"][h, 1 + 4 * u]
    g = z["g"][h, u * 4]
    row = np.arange(len(h))
    live = x[:, :, 5] > 0
    delta = x[:, :, None, :3] - x[:, None, :, :3]
    distance = np.linalg.norm(delta, axis=-1)
    near = np.exp(-distance / 650)
    opp = live[:, None, :] & (SLOT[:, None] // 5 != SLOT[None, :] // 5)
    friend = live[:, None, :] & (SLOT[:, None] // 5 == SLOT[None, :] // 5) & (SLOT[:, None] != SLOT[None, :])
    ev = t["audio"][:, u]

    def best(v, mask=opp):
        return np.where(mask, v, 0).max(axis=2)

    vel = x[:, :, :3] - prior[:, :, :3]
    closure = dot(unit(delta), vel[:, None, :, :] - vel[:, :, None, :])
    base = np.stack(
        [
            x[:, :, 5],
            x[:, :, 6],
            x[:, :, 7],
            x[:, :, 8],
            x[:, :, 9],
            x[:, :, 14],
            np.linalg.norm(vel, axis=2),
            best(near),
            best(near, friend),
            best(near * closure),
            best(near * (1 - x[:, None, :, 5] / 100)),
            ev[:, :, 0],
            ev[:, :, 1],
            ev[:, :, 2],
            ev[:, :, 3],
            t["b"][:, None] == SLOT,
            near[row, :, t["b"]],
        ],
        axis=2,
    )
    nav = z["paths"][h[:, None, None], 5 * SLOT[:, None] + SLOT[None, :] % 5, 0]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] <= 0) & (x[:, :, 14] <= 0)
    static = np.stack(
        [
            best(g[:, :, :, 1]),
            best(g[:, :, :, 2]),
            best(g[:, :, :, 3]),
            best(g[:, :, :, 4]),
            best(g[:, :, :, 6]),
            best(g[:, :, :, 6].swapaxes(1, 2)),
            best(g[:, :, :, 6]) * ready,
            best(nav[:, :, :, 1]),
            best(nav[:, :, :, 5]),
            best(nav[:, :, :, 7]),
            best(nav[:, :, :, 11]),
        ],
        axis=2,
    )
    rays = bank[:, u]
    now, overlap, _ = summarize(rays[:, :1], live)
    joint, assist, wrong = summarize(rays[:, 1:5], live)
    back, other, _ = summarize(rays[:, 5:9], live)
    clock = np.c_[t["frame"].seconds, t["a"] // 5, live.sum(1), x[:, :, 13].max(1)]
    history = np.c_[t["delay"], t["chain"], t["trade"] > 0]
    curr = np.concatenate([base, static, now, overlap], axis=2)

    def build(actor, prior=True):
        if prior:
            actor = np.concatenate([actor, t["history"]], axis=2)
        actor = actor * live[:, :, None]
        side = actor.reshape(len(actor), 2, 5, -1)
        group = side.max(2)
        # Keep maxima and both team totals of HP, gear and recent activity.
        totals = side[:, :, :, [0, 2, 11, 13, 14]].sum(2)
        group = np.concatenate([group, totals], axis=2)
        prev = t["a"] // 5
        before, after = group[row, prev], group[row, 1 - prev]
        prefix = np.c_[clock, history] if prior else clock
        occ = np.c_[prefix, before + after, np.maximum(before[:, 7], after[:, 7])]
        who = np.c_[prefix, before - after]
        return actor, occ, who

    projected = np.concatenate([curr, joint, assist], axis=2)
    models = dict(
        near=build(base),
        static=build(curr),
        joint=build(projected),
        single=build(np.concatenate([curr, joint], 2)),
        reverse=build(np.concatenate([curr, back, other], 2)),
        wrong=build(np.concatenate([curr, joint, wrong], 2)),
        no_chain=build(projected, False),
    )
    flags = dict(
        trade=t["trade"] > 0,
        new_line=(now[:, :, 0].max(1) == 0) & (joint[:, :, 0].max(1) > 0),
        overlap=assist[:, :, 0].max(1) > 0,
        equalizer_seen=g[row, :, t["b"], 3].max(1) > 0,
    )
    return models, flags, live


def head(x, train, test, y):
    f = normalize(x, train)
    return expit(f[test] @ logistic(f[train], y[train], penalty=80))


def fits(z, t, u, fields, live, split):
    n = len(t["h"])
    age = AGES[u]
    risk = t["risk"][:, u]
    train = z["train"][split][:, t["h"]] & risk
    test = z["test"][split][:, t["h"]] & risk
    held = test.any(0)
    assert not (train & test).any() and test.sum(0).max() == 1
    lead = t["lead"]
    event = lead < 2
    known = t["who"] >= 0
    former = t["a"] // 5
    spec = dict(
        ok=live.reshape(-1, 5),
        yes=(known[:, None] & (t["who"][:, None] // 5 == np.arange(2))).ravel(),
        outcome=np.repeat(t["who"] % 5, 2),
    )
    bank = {}
    for name, (actor, x, y) in fields.items():
        if split != "strict" and name not in ("static", "joint", "stale"):
            continue
        enhanced = name in ("static", "joint", "stale")
        p = np.zeros((n, 2))
        who = np.zeros((n, 10))
        late = np.zeros((n, 2))
        retained = np.zeros((n, 2))
        force = np.zeros((n, 2))
        for tr, te in zip(train, test, strict=True):
            if not te.any():
                continue
            group = tr & event
            mass = head(x, tr, te, event)
            direction = head(y, group, te, lead == 0)
            p[te] = mass[:, None] * np.c_[direction, 1 - direction]
            if not enhanced and name not in ("near", "reverse"):
                continue
            conditional = identity(actor.reshape(2 * n, 5, -1), np.repeat(tr, 2), np.repeat(te, 2), spec).reshape(
                -1, 10
            )
            chance = np.array([known[tr & (lead == side)].mean() for side in range(2)])
            idx = (former[te, None] != SLOT // 5).astype(int)
            who[te] = conditional * np.take_along_axis(p[te] * chance, idx, axis=1)
            if enhanced:
                # Augment the training duration model with the observed training
                # direction. Integrate both possible directions at test time.
                expanded = np.c_[x, (group & (lead == 0)).astype(float)]
                for label, store in ((t["when"] > age + 64, late), (t["end"] == lead, retained)):
                    f = normalize(expanded, group)
                    coef = logistic(f[group], label[group], penalty=80)
                    for side in range(2):
                        # Use one side-specific mean of the binary indicator,
                        # never a realized held direction.
                        k = np.flatnonzero(group & (lead == side))[0]
                        sample = f[te].copy()
                        sample[:, -1] = f[k, -1]
                        store[te, side] = p[te, side] * expit(sample @ coef)
                for side in range(2):
                    force[te, side] = head(x, tr, te, (lead == side) & (t["when"] > age + 64))
        values = dict(side=p, regain=p[:, 0:1])
        if enhanced or name in ("near", "reverse"):
            assert np.all(who.sum(1) <= p.sum(1) + 1e-7) and not who[~live].any()
            values.update(actor=who, intervene=who * (SLOT[None, :] // 5 == former[:, None]))
        if enhanced:
            values.update(late=late, retained=retained)
            bank["direct_" + name] = dict(late=force / force.sum(1, keepdims=True).clip(min=1))
        bank[name] = values
    # Reassign the projected identity mass within each living side.
    if split == "strict":
        who = bank["joint"]["actor"]
        swap = np.zeros_like(who)
        for side in range(2):
            actual = live & (side == SLOT // 5)
            i, j = np.where(actual)
            count = actual.sum(1)
            offset = count.cumsum() - count
            peer = j[offset[i] + actual.cumsum(1)[i, j] % count[i]]
            swap[i, j] = who[i, peer]
        bank["swap"] = dict(actor=swap, intervene=swap * (SLOT[None, :] // 5 == former[:, None]))
    return held, bank


def allocation(z, t, u, fields, live, split, bank):
    # Reuse the occurrence forecast. Resolve direction separately from
    # shooter propensity and target vulnerability among every live player.
    h = t["h"]
    prior = t["a"][:, None] // 5 == SLOT // 5
    risk = t["risk"][:, u]
    train = z["train"][split][:, h] & risk
    test = z["test"][split][:, h] & risk
    named = t["who"] >= 0
    label = t["lead"]
    for key in ("joint", "static"):
        probs = bank[key]
        mass = probs["side"].sum(1)
        x = fields[key][0]
        names = np.zeros_like(live, dtype=float)
        confidence = np.zeros_like(mass)
        old = np.zeros_like(mass)
        chance = np.zeros_like(names)
        for tr, te in zip(train, test, strict=True):
            if not te.any():
                continue

            def actor_fit(target, a=tr, b=te, x=x):
                return identity(x, a, b, dict(yes=named, ok=live, outcome=t[target]))

            shot = actor_fit("who")
            down = actor_fit("victim")
            names[te] = shot
            confidence[te] = (shot * prior[te]).sum(1)
            old[te] = (down * ~prior[te]).sum(1)
            chance[te] = np.where(prior[te], named[tr & (label == 0)].mean(), named[tr & (label == 1)].mean())
        for name, direction in (("shooter", confidence), ("victim", old), ("both", (confidence + old) / 2)):
            pair = mass[:, None] * np.c_[direction, 1 - direction]
            conditional = np.where(prior, confidence[:, None], 1 - confidence[:, None])
            side_price = np.where(prior, pair[:, 0, None], pair[:, 1, None])
            actor = side_price * chance * names / conditional.clip(min=1.0e-8)
            assert np.all(actor.sum(1) <= mass + 1.0e-7)
            bank[name + "_" + key] = dict(side=pair, regain=pair[:, 0:1], actor=actor, intervene=actor * prior)
        # Conditional on an assigned side, reuse its name distribution
        # instead of allowing realized timing to select the shooter.
        denom = probs["side"][:, 0, None].clip(min=1.0e-8)
        probs["late_name"] = probs["intervene"] * probs["late"][:, 0, None] / denom


def brier(p, y):
    d = p - y
    if p.shape[1] == 1:
        return d[:, 0] ** 2
    return (d * d).sum(1) + d.sum(1) ** 2


def inspect(t, q, u, method, flags, tag):
    i = q
    row = t["frame"].iloc[i]
    p = method["joint"]["intervene"][i]
    shot = slot(int(p.argmax()))
    print(
        "example",
        tag,
        AGES[u],
        row["demo"],
        row["round"],
        round(row.seconds + u / 2, 4),
        t["r"][i],
        t["tick"][i],
        slot(t["b"][i]),
        slot(t["a"][i]),
        "trade",
        bool(t["trade"][i]),
        [k for k, v in flags.items() if v[i]],
        "proposed",
        shot,
        "price",
        {
            nm: round(float(method[nm]["intervene"][i, p.argmax()]), 3)
            for nm in ("static", "joint", "reverse", "stale", "both_joint")
            if nm in method
        },
        "regain",
        round(float(method["joint"]["regain"][i, 0]), 3),
        "actual",
        t["when"][i],
        slot(t["who"][i]),
        slot(t["victim"][i]),
        "end",
        t["end"][i],
        flush=True,
    )


def calls(t, u, bank, flags, labels, rows):
    active = t["risk"][:, u]
    r = t["r"]
    age = AGES[u]
    for key, cuts in dict(
        regain=(0.4, 0.6), intervene=(0.2, 0.4), actor=(0.3, 0.5), late=(0.1, 0.2), late_name=(0.1, 0.2)
    ).items():
        for name in ("joint", "static", "stale", "direct_joint", "both_joint"):
            if name not in bank or key not in bank[name]:
                continue
            p = bank[name][key]
            order = np.lexsort((t["b"], -p.max(1), t["tick"], r))
            pred = p.argmax(1)
            for cut in cuts:
                cand = order[active[order] & (p[order].max(1) >= cut)]
                if not len(cand):
                    continue
                q = cand[np.unique(r[cand], return_index=True)[1]]
                right = labels[key][q, pred[q]]
                hits = q[right]
                late = hits[t["when"][hits] - age > 64]
                survived = t["lead"][hits] == t["end"][hits]
                pwin = pred[hits] // 5
                if key in ("late", "regain"):
                    pwin = np.where(pred[hits] == 0, t["a"][hits] // 5, t["b"][hits] // 5)
                won = t["frame"].win.to_numpy()[hits] == (pwin == 0)
                rows.append(
                    dict(
                        task="call",
                        scope="first",
                        split="strict",
                        age=age,
                        label=key,
                        cut=cut,
                        model=name,
                        n=len(q),
                        events=len(hits),
                        wrong=len(q) - len(hits),
                        rate=right.mean(),
                        forecast=p[q].max(1).mean(),
                        late=len(late),
                        lead=(t["when"][hits] - age).mean() / 64 if len(hits) else np.nan,
                        retained=survived.sum(),
                        round_won=won.sum(),
                    )
                )
                if key == "intervene" and name == "joint" and cut == 0.4:
                    for tag, ids in (("late", late), ("correct", hits), ("miss", q[~right])):
                        if not len(ids):
                            continue
                        gain = p[ids, pred[ids]] - bank["static"][key][ids, pred[ids]]
                        for i in ids[np.argsort(-gain)[:2]]:
                            inspect(t, i, u, bank, flags, tag)


def comparisons(t, u, split, held, bank, labels, rows):
    age = AGES[u]
    for key in ("side", "regain", "actor", "intervene"):
        target = labels[key]
        p = bank["both_joint"][key]
        for ref in ("static", "joint", "both_static", "shooter_joint", "victim_joint"):
            base = bank[ref][key]
            new = brier(p[held], target[held])
            old = brier(base[held], target[held])
            truth = target[held]
            top = truth[np.arange(len(truth)), p[held].argmax(1)]
            bins = np.searchsorted([0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70], p[held].max(1))
            ece = np.abs(np.bincount(bins, weights=top - p[held].max(1))).sum() / len(top)
            rows.append(
                dict(
                    task="assignment",
                    age=age,
                    split=split,
                    scope="all",
                    label=key,
                    model="both_joint",
                    ref=ref,
                    n=held.sum(),
                    events=truth.sum(),
                    correct=top.sum(),
                    rate=top.mean(),
                    forecast=p[held].max(1).mean(),
                    ece=ece,
                    score=new.mean(),
                    base=old.mean(),
                    gain=(old - new).mean(),
                    **stats(t["frame"].iloc[held], old - new),
                )
            )
    if split != "strict":
        return
    methods = ("static", "joint", "both_joint")
    key = "intervene"
    r = t["r"]
    peak = np.max([bank[m][key].max(1) for m in methods], axis=0)
    order = np.lexsort((t["b"], -peak, t["tick"], r))
    q = order[(peak[order] >= 0.4) & held[order]]
    use = q[np.unique(r[q], return_index=True)[1]]
    for m in methods:
        p = bank[m][key][use]
        correct = labels[key][use, p.argmax(1)]
        when = t["when"][use][correct] - age
        rows.append(
            dict(
                task="shared",
                scope="first",
                split=split,
                age=age,
                label=key,
                cut=0.4,
                model=m,
                n=len(use),
                events=correct.sum(),
                rate=correct.mean(),
                forecast=p.max(1).mean(),
                wrong=(~correct).sum(),
                lead=when.mean() / 64,
                late=(when > 64).sum(),
            )
        )


def evaluate(z, t, u, fields, flags, live, rows):
    age = AGES[u]
    sides = t["lead"][:, None] == np.arange(2)
    actual = t["who"][:, None] == SLOT
    labels = dict(
        side=sides,
        regain=sides[:, :1],
        actor=actual,
        intervene=actual & sides[:, :1],
        late_name=actual & sides[:, :1] & (t["when"][:, None] > age + 64),
        late=sides & (t["when"][:, None] > age + 64),
        retained=sides & (t["lead"] == t["end"])[:, None],
    )
    first = ~t["frame"].duplicated(["series", "demo", "round"]).to_numpy()
    for tag, scope in dict(all=t["risk"][:, u], **flags).items():
        q = t["risk"][:, u] & scope
        rows.append(
            dict(
                task="cohort",
                age=age,
                scope=tag,
                n=q.sum(),
                rounds=np.unique(t["r"][q]).size,
                events=sides[q, 0].sum(),
                swing=sides[q, 1].sum(),
                hold=(~sides[q].any(1)).sum(),
                retained=labels["retained"][q, 0].sum(),
                late=labels["late"][q, 0].sum(),
                named=labels["intervene"][q].sum(),
                trade=(t["trade"][q] > 0).sum(),
            )
        )
    for split in ("strict", "maps", "teams", "extra"):
        held, bank = fits(z, t, u, fields, live, split)
        allocation(z, t, u, fields, live, split, bank)
        comparisons(t, u, split, held, bank, labels, rows)
        if split == "strict":
            assert np.array_equal(held, t["risk"][:, u])
            calls(t, u, bank, flags, labels, rows)
        for key, y in labels.items():
            model = bank["joint"][key]
            for ref, info in bank.items():
                if key not in info or ref == "joint":
                    continue
                scopes = {"all": held}
                if split == "strict" and ref == "static" and key in ("side", "regain", "intervene"):
                    scopes.update(first=first & held, **{k: v & held for k, v in flags.items()})
                for label, q in scopes.items():
                    if not q.any():
                        continue
                    p = model[q]
                    truth = y[q]
                    base = info[key][q]
                    loss = brier(p, truth)
                    old = brier(base, truth)
                    delta = old - loss
                    top = p.argmax(1)
                    actor = truth[np.arange(q.sum()), top]
                    bins = np.searchsorted([0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70], p.max(1))
                    ece = np.abs(np.bincount(bins, weights=actor - p.max(1))).sum() / len(p)
                    rows.append(
                        dict(
                            task="score",
                            split=split,
                            age=age,
                            scope=label,
                            label=key,
                            ref=ref,
                            model="joint",
                            n=q.sum(),
                            events=truth.sum(),
                            correct=actor.sum(),
                            prior=truth[np.arange(q.sum()), base.argmax(1)].sum(),
                            forecast=p.max(1).mean(),
                            rate=actor.mean(),
                            ece=ece,
                            score=loss.mean(),
                            base=old.mean(),
                            gain=delta.mean(),
                            **stats(t["frame"].iloc[q], delta),
                        )
                    )
                    if label == "all" and key == "side" and (split == "strict" or ref == "static"):
                        print(
                            "score",
                            age,
                            split,
                            ref,
                            *(round(float(rows[-1][k]), 6) for k in ("score", "gain", "series_low", "series_high")),
                            flush=True,
                        )


def main():
    z, t = data()
    bank = paths(z, t)
    rows = []
    for u in range(2):
        fields, flags, live = design(z, t, bank, u)
        if u == 0:
            stale = fields["joint"]
        else:
            fields["stale"] = stale
        evaluate(z, t, u, fields, flags, live, rows)
    # Keep the original equalizer schema and rows, including numeric precision.
    del z, t, bank, fields, flags, live, stale
    original = pd.DataFrame(rows)
    added = pd.DataFrame(audio_study())
    assert set(added) <= set(original)
    csv_text = original.to_csv(index=False, float_format="%.9f")
    csv_text += added.reindex(columns=original.columns).to_csv(index=False, float_format="%.9f", header=False)
    (OUT / "quartzcue.csv").write_text(csv_text)


def audio_emissions(z):
    """Anonymous post-impact cues at exact source and listener poses.

    At positive ticks use a fixed frame centered on the helper's impact
    yaw. Quantize gun and step events to 30 degree sectors within 2000
    and 1100 units respectively. Mask a channel in each eight-tick bin if
    another friendly source is in range. Final bin ends at +38 and all
    forecast ages are bin endpoints. No use of later steps for masking.
    Source identity, nominal unmasked emissions, estimated lines to the
    real attacker and post-event poses outside the cutoff are diagnostic.
    """
    from epidotecue16 import angle, norm
    from labradoritecue16 import wrap

    with np.load(OUT / "onyxcue-local.npz") as a:
        match = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "k", "v")]).get_indexer(
            pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "attacker", "ally")])
        )
        assert match.min() >= 0
        x = a["x"]
    np.testing.assert_array_equal(z["face"], x[match, :, z["actor"]])
    with np.load(OUT / "popfire-local.npz") as a:
        events = a["events"]
    events = events[(events[:, 2] >= 0) & (((events[:, 5] == 2) & (events[:, 4] == 1)) | (events[:, 5] == 3))]
    steps = np.isin(z["r"], events[events[:, 5] == 3, 0])
    supported = np.isin(z["group"], z["group"][steps])
    r = z["r"]
    l, h = np.searchsorted(events[:, 0], [r, r + 1])
    size = h - l
    row = np.repeat(np.arange(len(r)), size)
    index = np.arange(len(row)) + (l - size.cumsum() + size)[row]
    when = events[index, 1] - z["tick"][row]
    near = (when >= 0) & (when <= 38)
    row, when, index = row[near], when[near], index[near]
    actor = events[index, 2]
    gun = events[index, 5] == 2
    eye = z["face"][row, when, :3]
    place = x[match[row], when, actor, :3]
    hear = (z["actor"][row] != actor) & (norm(eye - place) <= np.where(gun, 2000, 1100))
    hear &= (z["face"][row, when, 5] > 0) & np.any(place != 0, axis=1)
    friendly = actor // 5 == z["actor"][row] // 5
    src = actor == z["attacker"][row]
    bin_id = row * 12 + ((when + 7) // 8) * 2 + gun
    hidden = np.bincount(bin_id[hear & friendly], minlength=len(r) * 12) > 0
    keep = hear & ~friendly & ~hidden[bin_id]

    def encode(v):
        return wrap(30 * np.floor((angle(v) - z["face"][row, 0, 3] + 15) / 30))

    orientation = encode(place - eye)
    at = keep & gun & (when == 0)
    assert np.unique(row[at]).size == len(r)
    np.testing.assert_array_equal(orientation[at], z["cue"][row[at]])
    return dict(
        u=row,
        dt=when,
        gun=gun,
        hear=hear,
        friend=friendly,
        source=src,
        keep=keep,
        bearing=orientation,
        no_listener=encode(place - z["face"][row, 0, :3]),
        no_source=encode(x[match[row], 0, actor, :3] - eye),
        anchor=encode(x[match[row], 0, actor, :3] - z["face"][row, 0, :3]),
        supported=supported,
    )


def audio_view(z, a, age, gun):
    from labradoritecue16 import cosine, sine, wrap

    n = len(z["r"])
    k = a["keep"] & (a["dt"] > 0) & (a["dt"] <= age) & (a["gun"] == gun)
    u = a["u"][k]
    dt = a["dt"][k]
    cue = z["cue"][u]

    def total(v):
        return np.bincount(u, weights=v, minlength=n)

    n_events = total(np.ones(len(u)))
    first = np.full(n, 99)
    last = np.zeros(n)
    np.minimum.at(first, u, dt)
    np.maximum.at(last, u, dt)
    refresh = np.exp((dt - age) / 12)
    constant = total(refresh).clip(min=0.001)
    bins = np.column_stack([total(((dt - 1) // 8) == v) > 0 for v in range((age + 7) // 8)])
    found = n_events > 0
    stamp = np.c_[
        found,
        n_events.clip(max=8) / 8,
        first.clip(max=age) / age,
        last / age,
        (last - first).clip(min=0) / age,
        constant.clip(max=4) / 4,
        bins,
    ]
    turn = wrap(z["face"][:, age, 3] - z["face"][:, 0, 3])
    speed = np.linalg.norm(z["face"][:, age, :2] - z["face"][:, 0, :2], axis=1) / 125

    def evidence(bearing):
        gap = abs(wrap(turn[u] - bearing))
        fresh = np.exp(-gap / 25)
        shift = wrap(bearing - cue)
        strength = total(fresh * refresh) / constant
        # Preserve ties within a tick. The number of emitters is not
        # supplied, only the event count and angles in this channel.
        near = total((gap <= 25) * refresh) / constant
        far = total((gap >= 90) * refresh) / constant
        last_align = total(fresh * (dt == last[u])) / total(dt == last[u]).clip(min=1)
        return np.c_[
            strength,
            near,
            far,
            last_align,
            strength * z["near"],
            strength * speed,
            near * speed,
            near * z["near"],
            found & (near == 0),
            total(cosine(shift) * refresh) / constant,
            total(sine(shift) * refresh) / constant,
            total(cosine(bearing) * refresh) / constant,
            total(sine(bearing) * refresh) / constant,
            total((abs(shift) > 15) * refresh) / constant,
            total((abs(shift) > 60) * refresh) / constant,
        ]

    rate = a["bearing"][k]
    reverse = np.empty_like(rate)
    # Within this helper and channel, reverse the list of directions
    # among observed events, preserving the event clock sequence.
    starts = np.cumsum(n_events.astype(int)) - n_events.astype(int)
    reverse[:] = rate[2 * starts[u] + n_events[u].astype(int) - 1 - np.arange(len(u))]
    return dict(
        stamp=stamp,
        actual=evidence(rate),
        fixed=evidence(cue),
        mirror=evidence(wrap(cue - (rate - cue))),
        reverse=evidence(reverse),
        no_source=evidence(a["no_source"][k]),
        no_listener=evidence(a["no_listener"][k]),
        anchor=evidence(a["anchor"][k]),
    )


def audio_forms(z, a, age):
    from onyxcue16 import design as source

    x = source(z, age)
    guns = audio_view(z, a, age, True)
    steps = audio_view(z, a, age, False)
    timed = np.c_[x["lock"], guns["stamp"], steps["stamp"]]
    sure = np.c_[timed, guns["fixed"], steps["fixed"]]
    models = dict(
        lock=x["lock"],
        timing=timed,
        repeat=sure,
        shot=np.c_[timed, guns["actual"], steps["fixed"]],
        step=np.c_[timed, guns["fixed"], steps["actual"]],
    )
    for mode in ("actual", "mirror", "reverse", "no_source", "no_listener", "anchor"):
        models[mode] = np.c_[timed, guns[mode], steps[mode]]

    # Include unmasked ambient cadence. No speaker identity or range
    # enters these bins. Known nearby friendly shots are listed separately.
    def pulses(ids):
        k = ids & a["hear"] & (a["dt"] > 0) & (a["dt"] <= age)
        loc = a["u"][k]
        dt = a["dt"][k]
        recent = np.zeros(len(z["r"]))
        np.maximum.at(recent, loc, dt)
        count = np.bincount(loc, minlength=len(recent))
        return np.c_[
            count > 0,
            count > 1,
            count.clip(max=8) / 8,
            recent / age,
            recent <= age - 12,
            np.exp(-abs(age - recent) / 8) * (count > 0),
            np.bincount(loc[dt > age - 8], minlength=len(count)).clip(max=4) / 4,
        ]

    raw = pulses(a["gun"])
    ally = pulses(a["gun"] & a["friend"])
    heels = pulses(~a["gun"])
    models["ambient"] = np.c_[x["lock"], raw, ally, heels]
    models["cadence"] = np.c_[sure, raw, ally, heels]
    models["full"] = np.c_[models["actual"], raw, ally, heels]
    models["unseen"] = np.c_[x["plus"], guns["stamp"], steps["stamp"], guns["actual"], steps["actual"]]
    return models


def audio_audit(z, a, eligible, rows):
    from garnetcue16 import stats as interval
    from labradoritecue16 import wrap

    gun = a["gun"]
    u = a["u"]
    tick = a["dt"]
    age = tick > 0
    shift = abs(wrap(a["bearing"] - z["cue"][u]))

    def any_record(q):
        return np.bincount(u[q], minlength=len(z["r"])) > 0

    heard = age & a["hear"]
    heard_gun = heard & gun
    heard_step = heard & ~gun
    same = heard_gun & a["source"]
    other = heard_gun & ~a["source"]
    keep = age & a["keep"]
    moved = any_record(keep & gun & (shift >= 30))
    moving_step = any_record(keep & ~gun & (shift >= 30))
    quiet = ~any_record(heard_gun)
    clean = quiet & ~any_record(heard_step) & a["supported"]
    health = z["face"][:, :, 5]
    no_personal = (health == health[:, :1]).all(1)
    no_line = ~z["permitted"].any(1)
    alone = any_record(a["source"] & a["hear"] & gun & ~age) & ~any_record(~a["source"] & a["hear"] & gun & ~age)
    peer_only = any_record(same) & ~any_record(other)
    theta = z["face"][:, :, 3]
    spin = wrap(theta - theta[:, :1])
    sign = np.sign(z["cue"])
    speed = wrap(np.diff(theta.astype(float), axis=1)).clip(-10, 10) * sign[:, None]
    early = speed[:, :16].mean(1)
    later = speed[:, 16:].mean(1)
    fresh = (abs(spin[:, 1:17]) <= 5).all(1)
    first = np.where(abs(spin) >= 25, np.arange(39), 999).min(1)
    rotation = np.sign(spin[np.arange(len(spin)), first.clip(max=38)]) * sign
    towards = (first <= 38) & (rotation > 0)
    away = (first <= 38) & (rotation < 0)
    oppose = (z["rel"] * sign < 0) & (abs(z["rel"]) >= 15) & (abs(z["rel"]) <= 165)
    changed = any_record(keep & gun & (shift >= 30) & a["source"])
    static = any_record(keep & gun & (shift >= 30) & a["source"] & (a["no_source"] == a["bearing"]))
    groups = dict(
        all=np.ones(len(clean), bool),
        without_gun=quiet,
        without_step=~any_record(heard_step) & a["supported"],
        alone=clean,
        isolated=clean & no_line & no_personal & alone,
        opposite=clean & no_line & no_personal & alone & oppose,
        repeat=peer_only,
        other=any_record(other),
        gun_update=moved,
        step_update=moving_step,
        same_shooter=changed,
        stationary_source=static,
        step_present=any_record(keep & ~gun),
        steps_only=quiet & any_record(keep & ~gun),
        one_burst=peer_only & ~any_record(heard_step) & a["supported"],
    )
    groups.update(
        no_gun_alive=quiet & (z["source"][:, 38, 5] > 0),
        isolated_alive=groups["isolated"] & (z["source"][:, 38, 5] > 0),
        alive=z["source"][:, 38, 5] > 0,
    )
    for name, ok in groups.items():
        for tag, m in [("all", eligible & ok), ("still", eligible & ok & fresh)]:
            if not m.any():
                continue
            v = (later - early)[m]
            rows.append(
                dict(
                    task="audio_turn",
                    scope=name,
                    age=38,
                    label=tag,
                    n=m.sum(),
                    rounds=np.unique(z["r"][m]).size,
                    named=(z["source"][m, 38, 5] > 0).sum(),
                    events=towards[m].sum(),
                    wrong=away[m].sum(),
                    retained=(z["hit"][m] <= 128).sum(),
                    trade=z["trade"][m].sum(),
                    score=later[m].mean(),
                    base=early[m].mean(),
                    gain=v.mean(),
                    **interval(z["f"].iloc[m], v),
                )
            )
    # Movement after a potentially new direction. If multiple first
    # sectors disagree at a tick, do not select one by source identity.
    for channel, v in [("gun", gun), ("step", ~gun)]:
        altered = keep & v & (tick <= 16) & (shift >= 30)
        first_tick = np.full(len(sign), 999)
        np.minimum.at(first_tick, u[altered], tick[altered])
        candidate = altered & (tick == first_tick[u])
        low = np.full(len(sign), 999)
        high = np.full(len(sign), -999)
        np.minimum.at(low, u[candidate], a["bearing"][candidate])
        np.maximum.at(high, u[candidate], a["bearing"][candidate])
        present = eligible & (low == high)
        original = abs(wrap(spin - z["cue"][:, None]))
        updated = abs(wrap(spin - low[:, None]))
        for tag, m in dict(
            any=present,
            still=present & fresh,
            exclusive=present & ~any_record(keep & ~v),
            disagree=present & (np.sign(low) * sign < 0),
            source=present & any_record(candidate & a["source"]),
            alternate=present & ~any_record(candidate & a["source"]),
        ).items():
            if not m.any():
                continue
            for phase, start, end in [("pre", 0, 16), ("post", 16, 38)]:
                old = (original[:, start] - original[:, end])[m]
                new = (updated[:, start] - updated[:, end])[m]
                delta = new - old
                rows.append(
                    dict(
                        task="audio_shift",
                        age=end,
                        label=channel,
                        model=phase,
                        scope=tag,
                        n=m.sum(),
                        events=(delta > 1).sum(),
                        wrong=(delta < -1).sum(),
                        retained=(z["hit"][m] <= 128).sum(),
                        score=new.mean(),
                        base=old.mean(),
                        gain=delta.mean(),
                        **interval(z["f"].iloc[m], delta),
                    )
                )
    return groups


def audio_eval(z, a, age, rows):
    from garnetcue16 import stats as interval
    from onyxcue16 import alerts
    from varisciteview16 import ridge

    q = (z["lost"] > age) & (z["shot"] > age) & (z["face"][:, age, 5] > 0) & ~z["screen"][:, : age + 1].any(1)
    assert (z["hit"][q] > age).all()
    hit = z["hit"] <= 128
    causal = (z["shot"] <= z["hit"]) & hit
    outcomes = dict(
        late=causal & (z["shot"] >= age + 16),
        hit=hit,
        half=causal & (z["shot"] >= age + 32),
        long=causal & (z["shot"] >= age + 64),
        trade=z["trade"],
        firing=z["shot"] <= 128,
    )
    y = np.column_stack(list(outcomes.values())).astype(float)
    forms = audio_forms(z, a, age)
    pred = {s: {} for s in z["folds"]}
    for key, x in forms.items():
        assert np.isfinite(x).all()
        p = ridge(x, y, q, z["group"], z["folds"], 95, True)
        for split, val in p.items():
            pred[split][key] = val.clip(0, 1)
    comparisons = [
        ("actual", k)
        for k in ("repeat", "timing", "lock", "shot", "step", "no_source", "no_listener", "mirror", "anchor", "reverse")
    ]
    comparisons.extend(
        [("timing", "lock"), ("repeat", "lock"), ("unseen", "actual"), ("shot", "repeat"), ("step", "repeat")]
    )
    comparisons.extend([("ambient", "lock"), ("cadence", "repeat"), ("full", "cadence"), ("full", "lock")])
    for split, bank in pred.items():
        for name, base in comparisons:
            for j, (task, target) in enumerate(outcomes.items()):
                main = (name == "actual" and base in ("lock", "repeat")) or (
                    name in ("cadence", "full") and base in ("repeat", "lock", "cadence")
                )
                if not main and (split != "strict" or task not in ("late", "hit")):
                    continue
                if age != 38 and (not main or task not in ("late", "long", "hit")):
                    continue
                p = bank[name][:, j]
                err = (p[q] - target[q]) ** 2
                prev = (bank[base][q, j] - target[q]) ** 2
                rows.append(
                    dict(
                        task="audio_score",
                        split=split,
                        age=age,
                        scope="all",
                        label=task,
                        model=name,
                        ref=base,
                        n=q.sum(),
                        events=target[q].sum(),
                        forecast=p[q].mean(),
                        rate=target[q].mean(),
                        score=err.mean(),
                        base=prev.mean(),
                        gain=(prev - err).mean(),
                        **interval(z["f"].iloc[q], prev - err),
                    )
                )
    bank = pred["strict"]
    for key in ("actual", "repeat", "lock", "full"):
        for j, task in enumerate(outcomes):
            if task not in ("late", "hit"):
                continue
            p = bank[key][:, j]
            for threshold in (0.10, 0.15):
                idx = alerts(z, age, q & (p >= threshold), p)
                if not len(idx):
                    continue
                good = idx[outcomes[task][idx]]
                rows.append(
                    dict(
                        task="audio_calls",
                        label=task,
                        age=age,
                        n=len(idx),
                        events=len(good),
                        wrong=len(idx) - len(good),
                        model=key,
                        split="strict",
                        cut=threshold,
                        forecast=p[idx].mean(),
                        rate=len(good) / len(idx),
                        retained=hit[idx].sum(),
                        trade=z["trade"][idx].sum(),
                        late=outcomes["long"][idx].sum(),
                        lead=(z["shot"][good] - age).mean() / 64 if len(good) else np.nan,
                        prior=(z["hit"][good] - age).mean() / 64 if len(good) else np.nan,
                    )
                )
    return q, bank


def audio_examples(z, a, use, bank, group):
    p = bank["actual"][:, 0]
    old = bank["repeat"][:, 0]
    hit = (z["hit"] <= 128) & (z["shot"] >= 54) & (z["shot"] <= z["hit"])
    for tag, m in dict(
        moved=group["gun_update"] & hit,
        steps=group["steps_only"] & hit,
        alone=group["isolated"] & ((abs(z["face"][:, 38, 3] - z["face"][:, 0, 3])) > 25),
        trade=group["gun_update"] & hit & z["trade"],
        miss=group["gun_update"] & (z["hit"] > 128),
        too_late=group["gun_update"] & ~hit & (z["hit"] <= 128),
        down=group["gun_update"] & hit,
    ).items():
        ids = np.flatnonzero(m & use)
        if not len(ids):
            continue
        score = old - p if tag == "down" else p - old + 0.1 * p
        k = ids[np.argmax(score[ids])]
        sub = z["f"].iloc[k]
        sel = (a["u"] == k) & a["keep"]
        print(
            "audio_example",
            tag,
            sub.demo,
            sub["round"],
            z["r"][k],
            z["tick"][k],
            "helper victim attacker",
            *[slot(z[h][k]) for h in ("actor", "ally", "attacker")],
            "gun initial",
            z["cue"][k],
            "yaw",
            z["face"][k, [0, 8, 16, 24, 32, 38], 3].round(1),
            "tick sector gun same",
            np.column_stack([a[h][sel] for h in ("dt", "bearing", "gun", "source")]).astype(int).tolist(),
            "lock repeat actual",
            np.round([bank["lock"][k, 0], old[k], p[k]], 4),
            "fire hit kill allyloss ownlost",
            *[int(z[h][k]) for h in ("shot", "hit", "killed", "victim_fell", "lost")],
            flush=True,
        )


def audio_study():
    """Supplement the original equalizer study with a separate experiment.

    Development only. Use Onyx and Malachite quiet Initial helpers.
    Each has one nearby estimated gun sector 30..150 degrees off yaw at
    the wound, none in 31 prior ticks. At each update require no personal
    shot or potential enemy screen from impact through that tick, alive
    at update. Final return horizon is +128 ticks or round end.

    Primary before scoring is strict Brier at +38 for personal firearm
    damage to the original shooter with the helper's first discharge at
    least 16 ticks after forecast and no later than that damage. All
    other cases stay as negatives. Compare Actual vs Repeat which leaves
    every later impulse pointing to the anonymous original gun sector
    while preserving counts and time. Lock is the unchanged Onyx baseline.
    Timing adds emission cadence. Shot or Step updates one channel.
    No_source and No_listener freeze the corresponding position at impact.
    Anchor freezes both. Mirror reflects the shift about the first sector.
    Reverse reverses sector order within each event stream. Unseen is a
    diagnostic with privileged shooter geometry. Ambient adds unmasked
    nearby gun and step cadence and friendly shots to Lock. Cadence and
    Full add these same cues to Repeat and Actual. Regularization, cutoff,
    controls and folds follow Onyx. Whole series intervals fix fits.

    Extra rows are exploratory. Audio_turn compares mean signed yaw
    change in degrees per tick on +17..38 vs +1..16 clipped to +/-10.
    Events and wrong count the first 25 degree excursion toward or away
    from the initial report. Still requires <=5 degrees drift through
    +16. Alone means no new gun or step in range from any other player
    including friendly sources and requires some archived steps in that
    demo. Isolated also requires no helper HP change, no unblocked line
    to the shooter through +38, and no other gun at impact. Opposite
    places the victim 15..165 degrees to the other side. Audio_shift
    considers the first unambiguous sector change in ticks 1..16 relative
    to the original gun sector, comparing reduction in yaw error toward
    it versus toward the old sector. Pre is ticks 0 to 16 and post 16
    to 38. Counts use >1 degree net change. These descriptions condition
    on later exposure and survival. They cannot identify hearing,
    communication, reactions to a particular shot or causal help.

    Audio_calls uses one strict call per round at each age and cutoff.
    Lead and prior give mean seconds to helper's first discharge and
    damage on correct calls. Late requires one full second before the
    first discharge. Trade is a surviving trade as in Onyx. Retained
    counts any matching damage by +128 in alerts and movement slices.
    Named is the number of true wound shooters still alive at +38 for
    diagnostic comparison. These later identities never define a call.
    """
    from onyxcue16 import prepare

    z = prepare()
    a = audio_emissions(z)
    rows = []
    for age in (16, 24, 38):
        use, bank = audio_eval(z, a, age, rows)
    assert use.sum() == 3194
    masks = audio_audit(z, a, use, rows)
    audio_examples(z, a, use, bank, masks)
    return rows


if __name__ == "__main__":
    main()
