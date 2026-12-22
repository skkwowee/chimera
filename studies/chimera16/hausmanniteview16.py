"""Hausmannite. Who picks up a new line after a nearby shooter falls?

Development-only offline spectator cohort from Goethite. At a fresh
impact take responders quiet for half a second with no estimated enemy
on screen now or 16 ticks earlier. Their nearest recent friendly shooter
within 750 must see a single estimated opponent at impact and fall to
that rival by 32 ticks. Keep only impacts covered by Yarrowbay. Use the
first regular four-tick sample at or after the death as the checkpoint
(0-3 ticks late). Use one impact per death and responder, earliest first.
Require both responder and killer still alive then and round open.
The identity and sight checks define a spectator study, never a trigger
for player advice. No rival state or identity enters friendly features.

Pre indicates same-rival sight strictly before ally death. Crossing
means first sampled sight at death or the checkpoint, leaving temporal
order unresolved. New indicates no earlier sight with a measured
negative checkpoint. Refit at +16 ticks among still open, living pairs
with no observed onset through that reading. Require standard Goethite
framed and clear sight, accounting for smoke, scope and flash. All
sight estimates are on the four-tick grid, except Hidden sensitivity
also drops those with a prior sight on irregular extra snapshots.
Missed transients and differences from perception are possible.

Line means first sight within 64 ticks after the reading. Early uses
32. Stable needs two consecutive strong samples. Fire is any responder
gunshot by 64 ticks. Ordered additionally requires Line and first
post-reading shot strictly after sight by at most 32 ticks. This need
not target that rival. Trade, hit and survival extend to 96 ticks
from ally death or earlier round end. Trade requires a return gun kill
on the same rival. Safe is Ordered and survival. Counts record timing
medians in ticks from ally death to first positive or gunshot through
impact +128, and trade if observed. Aligned_shot records shot minus
first sight if both sampled. Other outcomes count on all eligible rows.
First uses the earliest eligible death per round. No causal inference.

Base uses current responder and latest still living ally state, impact
gear, team counts, public clock and friendly activity. Moving adds
changes in motion and orientation. Static adds Columbite map probes on
the ally's final sampled aim through smoke. Full adds a half second
of horizontal velocity projection from the last exact position at
least 12 ticks earlier. Back reverses movement. Prior substitutes
ally gaze 32 ticks before impact. Borrow uses a different friendly aim
from impact if available. Frozen uses all probe states from impact.
Sound appends coarse anonymous sectors over the last half second from
the Scorodite renderer, suppressing friendly activity in the same
channel and time bin. Sector angles use 30-degree bins. Old_sound
uses impact reports. Step and gun use a single current channel.
All sound interpolation ends by the corresponding reading.

Primary Brier compares Full against Moving on Line. Tantalite logistic
fits with double standardized inputs, 22 steps. Strict excludes both
teams, event and map. Teams permits map. Maps excludes just map.
Stage integrates Line and its complement on training-only branches,
or predicts Ordered given Line then multiplies by forecast Line.
Calibration and calls use strict folds. Calls take the first crossing
per round, highest value then first row. Median hit lead in seconds.
Examples use one-based team slots, absolute impact tick and offsets
from impact at 64 Hz. All secondary comparisons exploratory.

Exploratory follow-up after the first fits. Carry re-fits using the
initial checkpoint features on the same +16 survivors and outcomes
as the refreshed model. Path adds changes in geometry since the initial
checkpoint to Full. The +16 forecasts still span the next 64 ticks.
For Win, Value tests a smaller update to Moving. Within training
folds, regress victory on Moving and an indicator for the named
future outcome. Multiply the held difference in predicted wins for
the two possible outcomes by the change in that outcome's probability
from Moving to Full. Add only this increment to the direct Moving
win prediction. This diagnostic does not identify a causal effect.

Matched contrasts weight each death equally. Project contrasts a newly
projected shared point against none among pairs neither already aligned
on a shared point (cosine above .70). Aligned and control contrasts
include all differing pairs. Adjusted uses regression of matched
differences on spacing, speed, facing, health, equipment and activity
if at least 80 deaths. Resample series with fixed forecasts 5,000 times
or refit matched regression in 2,000 draws. Intervals are pointwise.

"""

from itertools import pairwise

import numpy as np
import pandas as pd
from aragonitebank16 import window
from brauniteview16 import anchor
from columbiteview16 import cohort, dot, norm, probe, ray, unit, wrap
from goethiteview16 import OUT, bootstrap, first, folds, load, logits, read, sight
from irokocue16 import logistic
from perception16 import frame
from scipy.special import expit

FILE = OUT / "hausmanniteview.csv"


def subset(t, mask):
    return {k: a[mask] for k, a in t.items()}


def design(ds, z):
    d, _, b, raw, fall = ds
    t = cohort(z)
    eligible = t["age"] == 0
    for a in (0, 1):
        x = z["x"][:, a]
        vis = z["seen"][:, a] & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0)
        eligible &= ~vis[t["u"], t["i"]].any(1)
    t = subset(t, eligible)
    valid, foe = anchor(t, z)
    t = subset(t, valid)
    r, tick, i, j = t["r"], t["tick"], t["i"], t["j"]
    gun = (raw[:, 5] == 1) & (raw[:, 4] == 1) & (raw[:, 2] >= 0) & (raw[:, 3] >= 0) & (raw[:, 2] // 5 != raw[:, 3] // 5)
    by = np.full_like(fall, -1)
    rr, _, killer, dead = raw[gun, :4].T
    by[rr, dead] = killer
    death = fall[r, j] - tick
    assert (death > 0).all()
    clock = ((death + 3) // 4) * 4
    ix = z["ix"][t["u"]]
    with np.load(OUT / "yarrowbaygrid-local.npz") as f:
        ids = np.full(len(b["r"]), -1)
        ids[f["e"]] = np.arange(len(f["e"]))
    candidate = (ids[ix] >= 0) & (death <= 32) & (by[r, j] == foe)
    print("initial", len(r), "deaths", candidate.sum(), flush=True)
    group = (r * 10 + j) * 10 + i
    order = np.flatnonzero(candidate)
    order = order[np.argsort(tick[order], kind="stable")]
    idx = order[np.unique(group[order], return_index=True)[1]]
    t.update(
        death=death,
        clock=clock,
        loss=fall[r, i] - tick,
        foe_loss=fall[r, foe] - tick,
        opponent=foe,
        grid=ids[ix],
        remaining=b["remaining"][ix],
        returner=by[r, foe] == i,
    )
    t = subset(t, idx)
    alive = (t["loss"] > t["clock"]) & (t["foe_loss"] > t["clock"]) & (t["remaining"] > t["clock"])
    print("dedup", len(idx), "alive", alive.sum(), flush=True)
    t = subset(t, alive)
    seen, strong, weak, avail = sight(d, t, z, ds, t["opponent"])
    at = np.arange(129)

    def onset(mask):
        return np.where(mask & (at % 4 == 0), at, 999).min(1)

    line = onset(seen)
    t.update(
        measured=avail[np.arange(len(line)), t["clock"]],
        later=avail[np.arange(len(line)), t["clock"] + 16],
        line=line,
        stable=onset(strong & np.roll(strong, 4, axis=1)),
        weak=onset(weak),
        dense=np.where(seen, at, 999).min(1),
        pre=line < t["death"],
        crossing=(line >= t["death"]) & (line <= t["clock"]),
        new=line > t["clock"],
    )
    print("phases", {k: int(t[k].sum()) for k in ("pre", "crossing", "new")}, flush=True)
    return t


def history(t, z):
    with np.load(OUT / "yarrowbaygrid-local.npz") as f:
        off = f["off"]
        grid = f["x"][t["grid"]]
    old = z["x"][t["u"]]
    np.testing.assert_array_equal(grid[:, 0], old[:, 0])
    return dict(
        x=np.concatenate([old[:, [3, 2, 1]], grid], axis=1),
        off=np.r_[-64, -32, -16, off],
        r=t["r"],
        tick=t["tick"],
        j=t["i"],
    )


def pose(bank, t, offset, who):
    row = np.arange(len(offset))
    col = bank["off"].searchsorted(offset)
    np.testing.assert_array_equal(bank["off"][col], offset)
    return bank["x"][row, col, who].astype(float)


def events(ds, t):
    """Exact events with timing relative to impact. Cutoffs are applied separately."""
    d, _, _, raw, _ = ds
    r, now, i, j = t["r"], t["tick"], t["i"], t["j"]
    n = len(r)
    a, e = window(raw, r, now, 128)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = tick - now[a]
    who = t["opponent"]
    shot = (src == i[a]) & (gun == 1) & (kind == 2)
    harm = (src == i[a]) & (dst == who[a]) & (gun == 1) & (kind == 0) & (hp > 0)
    active = (src == j[a]) & (gun == 1) & (kind == 2)

    def earliest(mask):
        v = np.full(n, 999)
        np.minimum.at(v, a[mask], lag[mask])
        return v

    # Freeze exactly at each landmark. The update's answering shot can be a later shot.
    post = t["when"]
    after = lag > post[a]
    t.update(first_fire=earliest(shot), answer=earliest(shot & after), damage=earliest(harm & after))
    t.update(volley=t["first_fire"] <= post, again=earliest(active) <= post)
    t["active_count"] = np.bincount(a[shot & ~after], minlength=n)
    kill = t["foe_loss"]
    trade = t["returner"] & (kill <= t["death"] + 96) & (kill > post)
    line = (t["line"] > post) & (t["line"] <= post + 64)
    fire = t["answer"] <= post + 64
    ordered = line & fire & (t["answer"] > t["line"]) & (t["answer"] <= t["line"] + 32)
    live = t["loss"] > t["death"] + 96
    y = dict(
        line=line,
        early=line & (t["line"] <= post + 32),
        stable=(t["stable"] <= post + 64) & (t["stable"] > post),
        trade=trade,
        fire=fire,
        ordered=ordered,
        safe=ordered & live,
        survive=live,
        hit=t["damage"] <= t["death"] + 96,
        after_trade=trade & line,
        safe_trade=trade & live,
        win=d.win.to_numpy()[r] != t["side"],
    )
    assert not (trade & ~y["hit"]).any()
    return y


def sound(bank, raw, t, at, actor, prior, goal):
    """Return occupancy and coarse sound alignments, never source slots."""
    from orpimentview16 import signals

    raw = raw[(raw[:, 2] >= 0) & ((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1)))]
    n = len(at)
    heard = np.zeros((n, 8), bool)
    bearing = np.zeros((n, 8))
    for k in np.unique(at):
        ix = np.flatnonzero(at == k)
        q = dict(ids=ix, valid=np.ones((len(ix), 5), bool))
        yaw = np.repeat(actor[ix, 3, None], 5, axis=1)
        active, az = signals(bank, raw, q, k, yaw)
        sel = np.arange(len(ix)), t["i"][ix] % 5
        heard[ix], bearing[ix] = active[sel], az[sel]
    az = np.rad2deg(np.arctan2(goal[:, 1], goal[:, 0]))

    def close(angle):
        return np.cos(np.deg2rad(bearing - angle[:, None]))

    ons = heard.reshape(n, 2, 4)

    def match(angle):
        return (heard * np.exp(6 * (close(angle) - 1))).reshape(n, 2, 4).max(2)

    return np.c_[ons[:, :, :2].sum(2), ons[:, :, 2:].sum(2), match(actor[:, 3]), match(prior[:, 3]), match(az)], ons


def features(ds, t, z, bank):
    d, _, _, raw, fall = ds
    r, i, j, k, u = [t[a] for a in ("r", "i", "j", "k", "u")]
    at = t["when"]
    lag = t["clock"] - 4
    n = len(at)
    row = np.arange(n)
    actor = pose(bank, t, at, i)
    shooter = pose(bank, t, lag, j)
    assert (lag < t["death"]).all()
    assert (actor[:, 5] > 0).all() and (shooter[:, 5] > 0).all()
    # Use the most recent available exact position at least 12 ticks old.
    old = np.where(at >= 12, at - 12, -16)
    past = pose(bank, t, old, i)
    move = (actor[:, :3] - past[:, :3]) * 16 / (at - old)[:, None]
    estimated = actor.copy()
    estimated[:, :2] -= move[:, :2]
    heading = ray(shooter)
    facing = ray(actor)
    start = z["x"][u, 0, i].astype(float)
    o = z["x"][u, 1, i].astype(float)
    aim0 = ray(start)
    turn = abs(wrap(actor[:, 3] - past[:, 3]))
    offset = shooter[:, :3] - actor[:, :3]
    distance = norm(offset)
    gap = unit(offset)
    kit = z["kit"][u, i]
    own = t["side"][:, None] == np.arange(10) // 5
    live = fall[r] > t["tick"][:, None] + at[:, None]
    friend = (own & live).sum(1)
    enemy = (~own & live).sum(1)
    basic = np.c_[
        t["side"],
        friend,
        enemy,
        friend - enemy,
        z["sec"][u] + at / 64,
        t["recent"],
        t["death"],
        at - t["death"],
        t["again"],
        t["volley"],
        t["active_count"],
        actor[:, 5],
        actor[:, 6],
        actor[:, 7],
        actor[:, 8] > 0,
        actor[:, 9] > 0,
        actor[:, 10] > 0,
        actor[:, 11],
        actor[:, 14] > 0,
        actor[:, 5] < start[:, 5],
        kit[:, 12] == 5,
        kit[:, 12] == 4,
        kit[:, 12] == 6,
        kit[:, 0],
        kit[:, 11],
        t["dist"],
        distance,
        distance**2 / 1e4,
        offset[:, 2],
        dot(facing, gap),
        dot(facing, heading),
        dot(gap, heading),
        dot(heading, ray(z["x"][u, 0, j])),
    ]
    velocity = np.c_[
        norm(move),
        dot(move, facing),
        dot(move, heading),
        dot(move, gap),
        turn,
        dot(aim0, heading),
        dot(aim0, facing),
        norm(start[:, :2] - o[:, :2]),
        abs(wrap(start[:, 3] - o[:, 3])),
        dot(facing, heading) - dot(ray(past), heading),
    ]
    moving = np.c_[basic, velocity]
    # Reuse Columbite geometry with current responder and last sampled living teammate.
    view = z["x"][u, :3].copy()
    view[row, 0, i] = actor
    view[row, 1, i] = estimated
    view[row, 0, j] = shooter
    # Run both geometry controls in a single traversal of the map meshes.
    state = dict(x=np.concatenate([view, z["x"][u, :3]]), sec=np.r_[z["sec"][u] + at / 64, z["sec"][u]])
    doubled = dict(u=np.arange(2 * n), i=np.tile(i, 2), j=np.tile(j, 2), k=np.tile(k, 2), r=np.tile(r, 2))
    geo = probe(d, doubled, state)
    fresh = {key: a[:n] for key, a in geo.items()}
    frozen = {key: a[n:] for key, a in geo.items()}
    static = fresh["static"]
    complete = np.c_[moving, fresh["ray"]]
    t.update(
        speed=norm(move),
        facing=dot(facing, heading),
        changed=j != k,
        shared=static[:, 4] > 0,
        aligned=static[:, 6] > 0,
        projects=fresh["ray"][:, -2] > 0,
        blocked=static[:, 4] == 0,
        flash=actor[:, 14] > 0,
    )
    audio, pulses = sound(bank, raw, t, at, actor, past, heading)
    muted, _ = sound(bank, raw, t, np.zeros(n, int), start, o, ray(z["x"][u, 0, j]))
    t.update(step=pulses[:, 0].any(1), gun=pulses[:, 1].any(1))
    design = dict(
        base=basic,
        moving=moving,
        static=np.c_[moving, static],
        full=complete,
        frozen=np.c_[moving, frozen["ray"]],
        sound=np.c_[complete, audio],
        old_sound=np.c_[complete, muted],
    )
    for key in ("borrow", "back", "prior"):
        design[key] = np.c_[moving, fresh[key]]
    for channel, key in enumerate(("step", "gun")):
        design[key] = np.c_[complete, audio[:, channel::2]]
    assert all(np.isfinite(x).all() for x in design.values())
    return design


def aggregate(d, q, y, rows, age, name, mask):
    if not mask.any():
        return
    r = q["r"]

    def med(v, cond):
        return np.median(v[mask & cond]) if (mask & cond).any() else np.nan

    before = q["line"] <= 128
    shot = q["answer"] <= 128
    co = before & shot
    gap = q["answer"] - q["line"]
    rows.append(
        dict(
            kind="counts",
            age=age,
            scope=name,
            n=mask.sum(),
            rounds=len(np.unique(r[mask])),
            deaths=len(np.unique(10 * r[mask] + q["j"][mask])),
            **{k: v[mask].sum() for k, v in y.items()},
            sight=before[mask].sum(),
            co=co[mask].sum(),
            before_shot=(gap[mask & co] > 0).sum(),
            same_shot=(gap[mask & co] == 0).sum(),
            aligned_shot=med(gap, co),
            to_line=med(q["line"] - q["death"], before),
            to_trade=med(q["foe_loss"] - q["death"], y["trade"]),
            to_shot=med(q["answer"] - q["death"], shot),
            to_trade_from_line=med(q["foe_loss"] - q["line"], before & y["trade"]),
        )
    )


def prepare(rows):
    ds = load()
    d = ds[0]
    z = read()
    t = design(ds, z)
    pieces = []
    for delay in (0, 16):
        at = t["clock"] + delay
        valid = (t["loss"] > at) & (t["foe_loss"] > at) & (t["remaining"] > at)
        q = subset(dict(t, when=at), valid)
        y = events(ds, q)
        eligible = (q["line"] > q["when"]) & q["later" if delay else "measured"]
        for name, m in dict(
            all=q["r"] >= 0,
            pre=q["pre"],
            crossing=q["crossing"],
            new=eligible,
            acquired=eligible & y["line"],
            traded=eligible & y["trade"],
            ordered=eligible & y["ordered"],
            early_trade=eligible & y["after_trade"],
            acquired_no_trade=eligible & y["line"] & ~y["trade"],
            unobserved_trade=eligible & y["trade"] & (q["line"] > 128),
        ).items():
            aggregate(d, q, y, rows, delay, name, m)
        pieces.append(subset(q, eligible))
    t = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    bank = history(t, z)
    x = features(ds, t, z, bank)
    y = events(ds, t)
    code = (t["r"] * 10 + t["j"]) * 10 + t["i"]
    opening = t["when"] == t["clock"]
    first_ix = np.flatnonzero(opening)
    assert np.isin(code, code[first_ix]).all()
    order = first_ix[np.argsort(code[first_ix])]
    borrow = order[np.searchsorted(code[order], code)]
    np.testing.assert_array_equal(t["clock"][borrow], t["clock"])
    x["carry"] = x["full"][borrow]
    x["path"] = np.c_[x["full"], x["full"][:, -18:] - x["carry"][:, -18:]]
    assert (t["line"] > t["when"]).all()
    return d, t, x, y


KEYS = ("line", "early", "stable", "fire", "ordered", "trade", "safe", "hit", "win")
SECONDARY = ("line", "early", "stable", "ordered", "trade")
ROUTE = ("fire", "trade", "hit", "win")


def estimate(d, t, x, y, delay):
    group, splits = folds(d, t["r"])
    p = {s: {} for s in splits}
    for mode, data in x.items():
        if mode in ("carry", "path") and delay == 0:
            continue
        main = mode in ("moving", "static", "full", "sound", "carry", "path")
        keys = KEYS if main else SECONDARY
        full = np.column_stack([y[k] for k in keys]).astype(float)
        for split, parts in splits.items():
            if split != "strict" and not main:
                continue
            res = {}
            for a, b in parts:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()

                def put(k, q, res=res, te=te):
                    res.setdefault(k, np.full(len(group), np.nan))[te] = q

                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), 2 * ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), 2 * ((data[te] - mu) / sd).clip(-5, 5)]
                beta = logits(v, full[tr], steps=22)
                direct = dict(zip(keys, expit(w @ beta).T, strict=True))
                for k, q in direct.items():
                    put(k, q)
                if mode != "full":
                    continue
                # Branches are future outcomes in training only. Held predictions use both.
                train = np.column_stack([y[k][tr] for k in ROUTE]).astype(float)
                beta = logits(np.c_[v, 8 * y["line"][tr]], np.c_[train, y["safe"][tr]], steps=22)[:, : len(ROUTE)]
                lo = w @ beta[:-1]
                prob = expit(lo) * (1 - direct["line"][:, None]) + expit(lo + 8 * beta[-1]) * direct["line"][:, None]
                for k, q in zip(ROUTE, prob.T, strict=True):
                    put("stage_" + k, q)
                mask = y["line"][tr]
                coef = logistic(v[mask], y["ordered"][tr][mask], penalty=300)
                put("stage_ordered", direct["line"] * expit(w @ coef))
            assert all(np.isfinite(q).all() for q in res.values())
            p[split][mode] = res
        print(
            "strict Brier",
            delay,
            mode,
            round(float(((p["strict"][mode]["line"] - y["line"]) ** 2).mean()), 6),
            flush=True,
        )
    data = x["moving"]
    for split, parts in splits.items():
        ref = p[split]["moving"]
        full_pred = p[split]["full"]
        for a, b in parts:
            tr = a[group]
            te = b[group]
            mu = data[tr].mean(0)
            sd = data[tr].std(0).clip(0.05)
            v = np.c_[np.ones(tr.sum()), 2 * ((data[tr] - mu) / sd).clip(-5, 5)]
            w = np.c_[np.ones(te.sum()), 2 * ((data[te] - mu) / sd).clip(-5, 5)]
            for k in ("line", "trade", "ordered", "hit"):
                beta = logistic(np.c_[v, 8 * y[k][tr]], y["win"][tr], penalty=300)
                score = w @ beta[:-1]
                contrast = expit(score + 8 * beta[-1]) - expit(score)
                delta = (full_pred[k][te] - ref[k][te]) * contrast
                values = p[split].setdefault("value_" + k, dict(win=np.full(len(group), np.nan)))
                values["win"][te] = (ref["win"][te] + delta).clip(0, 1)
        assert all(np.isfinite(q["win"]).all() for k, q in p[split].items() if k.startswith("value_"))
    return p


def summarize(d, t, y, pred, age, rows):
    r = t["r"]
    index = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[index] + t["j"][index])
    groups = dict(
        primary=r >= 0,
        first=fst,
        hidden=t["dense"] > t["when"],
        unfired=~t["volley"],
        moving=t["speed"] >= 12,
        ct=t["side"] == 1,
        t=t["side"] == 0,
        changed=t["changed"],
        aligned=t["aligned"],
        newly_projected=t["projects"] & ~t["aligned"],
        neither=~(t["projects"] | t["aligned"]),
        steps=t["step"],
        guns=t["gun"],
        quiet=~(t["step"] | t["gun"]),
    )
    for name, m in groups.items():
        aggregate(d, t, y, rows, age, name, m)
        ci = bootstrap(d, r[m])
        for s, p in pred.items():
            if s != "strict" and name not in ("primary", "first"):
                continue
            for key in KEYS:
                if name not in ("primary", "first") and key not in ("line", "trade"):
                    continue
                models = {k: q[key] for k, q in p.items() if key in q}
                refs = [("full", "moving"), ("full", "static"), ("sound", "full")]
                if key == "win":
                    refs.extend((k, "moving") for k in models if k.startswith("value_"))
                if age == 16:
                    refs.extend([("full", "carry"), ("path", "full")])
                if "stage_" + key in p["full"]:
                    models["stage"] = p["full"]["stage_" + key]
                    refs.append(("stage", "full"))
                if s == "strict" and key in SECONDARY:
                    refs += [("full", k) for k in ("base", "frozen", "back", "prior", "borrow")]
                    refs += [("sound", k) for k in ("old_sound", "step", "gun")]
                    refs += [("gun", "full"), ("step", "full")]
                    refs += [("moving", "base"), ("static", "moving")]
                for tag, ref in refs:
                    f = models[tag][m]
                    label = y[key][m]
                    one = (f - label) ** 2
                    other = (models[ref][m] - label) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            age=age,
                            target=key,
                            scope=name,
                            split=s,
                            model=tag,
                            ref=ref,
                            n=len(label),
                            score=one.mean(),
                            base=other.mean(),
                            hits=label.sum(),
                            pred=f.mean(),
                            observed=label.mean(),
                            **ci(other - one),
                        )
                    )


def matches(d, t, y, x, age, rows):
    """Pairs within the same death. Compare teammates with and without a new projected lane."""
    from pyrolusiteview16 import regression

    group = t["r"] * 10 + t["j"]
    a, b = np.where(np.triu(group[:, None] == group, 1))
    assert (t["i"][a] != t["i"][b]).all()
    labels = ("line", "early", "ordered", "trade", "safe", "hit")
    outcome = np.column_stack([y[k] for k in labels]).astype(float)
    for what, flag in dict(
        project=t["projects"],
        aligned=t["aligned"],
        back=x["back"][:, -2] > 0,
        prior=x["prior"][:, -2] > 0,
        borrow=x["borrow"][:, -2] > 0,
    ).items():
        keep = flag[a] != flag[b]
        if what == "project":
            keep &= ~(t["aligned"][a] | t["aligned"][b])
        hi = np.where(flag[a], a, b)[keep]
        lo = np.where(flag[a], b, a)[keep]
        if not len(hi):
            continue
        _, ix, g, n = np.unique(group[hi], return_index=True, return_inverse=True, return_counts=True)
        r = t["r"][hi[ix]]
        ci = bootstrap(d, r)

        def avg(values, g=g, n=n):
            agg = np.zeros((len(n), values.shape[1]))
            np.add.at(agg, g, values)
            return agg / n[:, None]

        one = avg(outcome[hi])
        two = avg(outcome[lo])
        delta = one - two
        common = dict(kind="matched", scope=what, age=age, n=len(r), pairs=len(hi))
        for key, k in enumerate(labels):
            rows.append(
                dict(
                    **common,
                    model="raw",
                    target=k,
                    score=one[:, key].mean(),
                    base=two[:, key].mean(),
                    **ci(delta[:, key]),
                )
            )
        if len(r) < 80:
            continue
        adjust = np.c_[
            t["dist"],
            t["speed"],
            t["facing"],
            t["volley"],
            t["flash"],
            t["death"],
            t["shared"],
            t["step"],
            t["gun"],
            x["base"][:, 11:14],
            x["base"][:, 19:22],
        ]
        gain, low, high = regression(d, r, avg(adjust[hi] - adjust[lo]), delta)
        for key, k in enumerate(labels):
            rows.append(dict(**common, model="adjusted", target=k, gain=gain[key], low=low[key], high=high[key]))


def alerts(d, t, y, p, age, rows):
    r = t["r"]
    for key, cuts, event in (
        ("line", (0.2, 0.3, 0.4, 0.5), "line"),
        ("ordered", (0.15, 0.25, 0.35), "answer"),
        ("trade", (0.15, 0.25, 0.35), "foe_loss"),
    ):
        for name in ("full", "sound"):
            pred = p[name][key]
            for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.01)):
                m = (pred >= lo) & (pred < hi)
                if m.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope="primary",
                            age=age,
                            split="strict",
                            model=name,
                            target=key,
                            cut=lo,
                            n=m.sum(),
                            hits=y[key][m].sum(),
                            pred=pred[m].mean(),
                            observed=y[key][m].mean(),
                        )
                    )
            for cut in cuts:
                idx = first(r, t["tick"] + t["when"], pred, pred >= cut)
                if not len(idx):
                    continue
                hits = idx[y[key][idx]]
                lead = (t[event][hits] - t["when"][hits]) / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="primary",
                        age=age,
                        split="strict",
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=pred[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        steady=y["stable"][hits].sum(),
                        support=y["safe"][hits].sum(),
                        hit_same=y["hit"][hits].sum(),
                        trade_hits=y["trade"][hits].sum(),
                    )
                )
                if (key, name, cut) != ("line", "full", 0.3):
                    continue
                for side in (0, 1):
                    ids = idx[t["side"][idx] == side]
                    for label, good in dict(
                        trade=y["trade"] & y["ordered"],
                        help=y["safe"] & y["hit"] & ~y["trade"],
                        miss=~y["line"],
                        silent=y["line"] & ~y["fire"],
                    ).items():
                        sub = ids[good[ids] & ~t["volley"][ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(pred[sub])]
                        desc = d.iloc[r[a]]
                        print(
                            "example",
                            age,
                            label,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "p",
                            round(float(pred[a]), 4),
                            {
                                k: int(t[k][a])
                                for k in (
                                    "death",
                                    "when",
                                    "line",
                                    "answer",
                                    "foe_loss",
                                    "loss",
                                    "step",
                                    "gun",
                                    "aligned",
                                    "projects",
                                )
                            },
                            "trade",
                            y["trade"][a],
                            "safe",
                            y["safe"][a],
                            "win",
                            y["win"][a],
                            flush=True,
                        )


def main():
    rows = []
    d, t, x, y = prepare(rows)
    for age in (0, 16):
        m = t["when"] == t["clock"] + age
        q, w, v = [subset(obj, m) for obj in (t, x, y)]
        print("forecast", age, m.sum(), {k: int(a.sum()) for k, a in v.items()}, flush=True)
        matches(d, q, v, w, age, rows)
        p = estimate(d, q, w, v, age)
        summarize(d, q, v, p, age, rows)
        alerts(d, q, v, p["strict"], age, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "age", "scope", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and split=='strict' and scope=='primary' and target=='line'")[
            ["age", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
