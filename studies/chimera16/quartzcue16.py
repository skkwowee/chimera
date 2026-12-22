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
    pd.DataFrame(rows).to_csv(OUT / "quartzcue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
