"""Unakite. Whose movements reveal the return frag after an equalizer?

Development only. Preserve Topaz's observed-equalizer subset, training on
all 940 qualifying linked injuries and testing once per unique equalizer,
using its most recent qualifying nonfatal impact, lower slots breaking ties.
At the equalizer, predict which ordered pair of slots gives the original
leaders their numerical lead back by firearm at the first subsequent
imbalance or null. Keep the original impact +192 tick deadline, including
any earlier end. A new lead for the other team, tied multi-kill tick
with no later imbalance, non-gun decisive tick or no death also scores
null. A trade means the identified victim is the equalizer. Any other
victim means a separate target, not necessarily a distant engagement.

Primary fixed before scoring. Strict summed Brier across all 25 possible
pairs and null, comparing Full versus Frozen. Keep timing, fresh status,
shots, steps, damage and the original impact-time features constant.
Replace positions, past 16-tick velocity, facing and stance of both sides
at impact with those at the known equalizer. Use current smoke and the
same fresh readiness on both. Frozen and Full add equal-dimensional sight
summaries to the original Topaz motion design. Use wall-clipped movement
through four quarter-second steps while freezing aim and smoke. All models
know the dead player and killer, and allow only living slots. Neither
estimated sight nor a recorded sound demonstrates awareness or intention.
This is a spectator test of information at the equalizer, not causality.

Other comparisons are exploratory. Topaz exactly refits its activated
model on the earlier pose and actual first pair. Clock adds elapsed
time and read-state timing. State adds fresh health, clip and flash.
Cue adds recent fire, steps and hits to State without refreshing poses.
Helper refreshes the original leader side only and Foe the side that
equalized. Killer refreshes the equalizing shooter alone. Travel replaces
positions and their last movement, holding prior facing. Turn replaces
facing only. Sight uses current geometry without forward projection.
Reverse reverses both sides' projected velocity. Wrong rotates geometry
assignments within sides. Fire and Hit use only the corresponding recent
events with all fresh poses, No_cue uses no such update. Shift uses an
equal-length period before the impact. The new cue window is the lesser
of the gap and 32 ticks, ending on the kill and excluding impact.
Choice substitutes only Full's pair assignments for Frozen's. Chance
substitutes only the occurrence estimate. Late forecasts the same exact
pair with at least 64 ticks from equalization to reply. An earlier answer
is a miss. At less than one second left in the original horizon, force
zero delayed probability using known elapsed time alone.

Train logistic occurrence and masked softmax identities with training-only
scaling and ridge 80, then integrate held probabilities. Conditional scores
are restricted to actual regains and normalize away occurrence. Strict
excludes event, teams and map. Transfer refits overlap. Series intervals
hold predictions fixed, positive gain lowers loss. Quiet means no surviving helper has fired since impact in the capped
cue window. Focus scores the exact Full top pair as a binary event
under both Full and Frozen. Opens means no instantaneous ray but a
projected one, Blocked neither. New and Retained count projected rays
with and without a previous projection, New lacking the previous one.
These rows select by Full's own choice and are descriptive only.
Calls prefer the first
qualifying equalizer in a round. Matched compares top pairs at the same
earliest crossing by either Full or Frozen. Lead is in seconds from that
equalizer on correct forecasts. Slots in examples are one-based.
Only for outcome diagnostics, check the named pair's actual gun HP
damage between the tie and the earlier of decisive imbalance and
deadline, including the end tick. Fight means either direction, Out
the predicted attack direction, Within the first half second in
either direction. Miss_fight and Miss_out restrict to incorrect calls.
Opposite means the predicted target gets the decisive kill on that
predicted shooter. These do not count as correct kill forecasts.
"""

import numpy as np
import pandas as pd
from camelliacue16 import read as poses
from quartzcue16 import SLOT, paths, slot
from quincecue16 import odds
from redbudcue16 import identity
from sapphirecue16 import OUT, cohort, outcomes, stats
from topazcue16 import TRADE, loss, matrix, prepare, sight


def setup():
    t = cohort()
    outcomes(t)
    g = prepare(t)
    ids = np.flatnonzero(t["tie"])
    n = len(ids)
    r = np.arange(n)
    a = t["src"][ids]
    b = t["dst"][ids]
    tick = t["tick"][ids] + t["first"][ids]
    keys = t["group"][ids]
    order = np.lexsort((t["j"][ids], t["i"][ids], -t["tick"][ids], tick, keys))
    final = order[np.unique(np.stack([keys, tick], 1)[order], axis=0, return_index=True)[1]]
    unique = np.zeros(n, bool)
    unique[final] = True
    assert unique.sum() == 879
    lookup = np.flatnonzero(t["tie"][t["q"]] & (t["ev"][t["q"]] == t["pair"]))
    np.testing.assert_array_equal(t["q"][lookup], ids)
    # All prior choices equal those in Topaz when the first edge becomes known.
    old = matrix(t, g, "motion")[1][lookup]
    ok = t["after"][lookup]
    src = t["H"][ids]
    dst = t["W"][ids]
    event = t["both"][ids]
    assert event[unique].sum() == 255
    same = TRADE[t["ev"][ids]]
    z = poses()
    index = {tuple(v): k for k, v in enumerate(z["kills"])}
    k = np.array([index[v] for v in zip(t["r"][ids], tick, a, b, strict=True)])
    f = z["x"][k]
    base = t["x"][ids][:, [2, 5]]
    live = t["live"][ids].copy()
    live[r, b] = False
    np.testing.assert_array_equal(f[:, 1, :, 5] > 0, live)
    assert (f[:, 0, :, 5][live] > 0).all()
    frame = t["frame"].iloc[ids].reset_index(drop=True)
    delta = t["first"][ids]
    frame["seconds"] += delta / 64
    np.testing.assert_allclose(frame.seconds, z["seconds"][k])
    d = dict(
        ids=ids,
        frame=frame,
        unique=unique,
        group=keys,
        tick=tick,
        delta=delta,
        live=live,
        a=a,
        b=b,
        src=src,
        dst=dst,
        ok=ok,
        same=same,
        old=old,
        event=event,
        role=t["reply"][ids],
        actual=t["hw"][ids],
        when=t["second"][ids] - delta,
        base=base,
        fresh=f,
        folds={s: (u[:, ids], v[:, ids]) for s, (u, v) in t["folds"].items()},
    )
    new, prior, hits = cues(t, d)
    d["new"], d["prior"] = new, prior
    # Rebuild the original Topaz activation features on its exact training subset.
    rr = r[:, None]
    raw = ids[:, None]
    near = t["near"][raw, src, dst]
    hp = t["x"][raw, 5, dst, 5] / 100
    prefix = np.stack([near, hp, t["base2"][ids, :, 2], hits[rr, src, dst], hits[rr, dst, src]], 2)
    block = np.concatenate([prefix, g["static"][raw, src, dst], g["motion"][raw, src, dst]], 2)
    d["topaz"] = np.c_[
        (block * (ok & same)[:, :, None]).max(1),
        (block * (ok & ~same)[:, :, None]).max(1),
        t["i"][ids] == a,
        t["j"][ids] == b,
        t["live"][ids].sum(1),
        hits[r, a, b],
        hits[r, b, a],
        t["dmg"][ids],
    ].astype(float)
    return t, d


def cues(t, d):
    ids = d["ids"]
    n = len(ids)
    all_events = np.load(OUT / "popfire-local.npz")["events"]
    hits = np.zeros((n, 10, 10), "f")
    player = np.zeros((n, 2, 10, 5), "f")
    duel = np.zeros((n, 2, 10, 10), "f")
    for k, row in enumerate(ids):
        m = t["r"][row]
        low, high = np.searchsorted(all_events[:, 0], [m, m + 1])
        _, tick, i, j, gun, kind, hp = all_events[low:high].T
        hurt = (gun == 1) & (kind == 0) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        start = t["tick"][row]
        old = hurt & (tick <= start) & (tick > start - 32)
        hits[k, i[old], j[old]] = 1
        for u, clock in enumerate((d["tick"][k], start)):
            on = (tick <= clock) & (tick > clock - min(d["delta"][k], 32))
            gunfire = (gun == 1) & (kind == 2) & (i >= 0)
            step = (kind == 3) & (i >= 0)
            for l, (select, who) in enumerate(
                [(gunfire, i), (step, i), (gunfire & (tick > clock - 8), i), (hurt, i), (hurt, j)]
            ):
                player[k, u, :, l] = np.bincount(who[on & select], minlength=10)
            duel[k, u, i[on & hurt], j[on & hurt]] = 1

    def pair(u):
        r = np.arange(n)[:, None]
        a, b = d["src"], d["dst"]
        q = player[:, u]
        return np.concatenate(
            [q[r, a, :3], q[r, b, :3], q[r, a, 3:], q[r, b, 3:], np.stack([duel[r, u, a, b], duel[r, u, b, a]], 2)], 2
        )

    return pair(0), pair(1), hits


def geometry(d):
    f = d["fresh"]
    before = d["base"]
    live = d["live"]
    original = d["b"][:, None] // 5 == SLOT // 5
    variants = {
        "frozen": np.zeros_like(live),
        "helper": original,
        "foe": ~original,
        "killer": d["a"][:, None] == SLOT,
        "travel": live,
        "turn": live,
        "full": live,
    }
    surfaces = []
    for label, refresh in variants.items():
        x = f.copy()
        old = before[:, :, :, :5]
        x[:, :, :, :5] = np.where(refresh[:, None, :, None], f[:, :, :, :5], old)
        x[:, :, :, 11] = np.where(refresh[:, None, :], f[:, :, :, 11], before[:, :, :, 11])
        if label == "turn":
            x[:, :, :, :3] = before[:, :, :, :3]
            x[:, :, :, 11] = before[:, :, :, 11]
        if label == "travel":
            x[:, :, :, 3:5] = before[:, :, :, 3:5]
        surfaces.append(x[:, [0, 0, 1, 1]])
    grid = np.concatenate(surfaces)
    frame = pd.concat([d["frame"]] * len(variants), ignore_index=True)
    bank = paths(dict(grid=grid), dict(frame=frame, h=np.arange(len(frame)), risk=np.ones((len(frame), 1), bool)))[:, 0]
    pieces = dict(zip(variants, np.split(bank, len(variants)), strict=True))
    full = pieces["full"]
    n = len(f)
    r = np.arange(n)[:, None]
    a = d["src"]
    b = d["dst"]

    def collect(ray, x, y):
        v = sight(ray)
        fire = v[:, :, :, 1]
        return np.concatenate(
            [
                v[r, x, y],
                np.stack(
                    [
                        fire.sum(1)[r, y] - fire[r, x, y],
                        fire.sum(1)[r, x] - fire[r, y, x],
                        fire[r, x, d["a"][:, None]],
                        fire[r, d["a"][:, None], x],
                    ],
                    2,
                ),
            ],
            2,
        )

    view = {key: np.concatenate([collect(v[:, :1], a, b), collect(v[:, 1:5], a, b)], 2) for key, v in pieces.items()}
    view["sight"] = view["full"][:, :, :10]
    view["reverse"] = np.concatenate([view["sight"], collect(full[:, 5:], a, b)], 2)
    peer = np.broadcast_to(SLOT, live.shape).copy()
    for side in (original, ~original):
        valid = side & live
        i, j = np.where(valid)
        m = valid.sum(1)
        peer[i, j] = j[m.cumsum()[i] - m[i] + valid.cumsum(1)[i, j] % m[i]]
    pp = peer[r, a]
    qq = peer[r, b]
    view["wrong"] = np.concatenate([collect(full[:, :1], pp, qq), collect(full[:, 1:5], pp, qq)], 2)
    d["visible"] = view["sight"][:, :, 0] > 0
    d["projected"] = view["full"][:, :, 10] > 0
    d["initial"] = view["frozen"][:, :, 10] > 0
    print("rays", len(grid), "clocks", d["unique"].sum(), flush=True)
    return view


def design(d, view):
    r = np.arange(len(d["a"]))[:, None]
    x = d["fresh"][:, 1]
    p = d["base"][:, 1]
    src, dst = d["src"], d["dst"]

    def status(which):
        cur = x[r, which]
        old = p[r, which]
        return np.stack([cur[:, :, 5], cur[:, :, 5] - old[:, :, 5], cur[:, :, 8], cur[:, :, 9], cur[:, :, 14]], 2)

    life = np.concatenate([status(src), status(dst)], 2)
    age = d["delta"]
    elapsed = np.c_[age, np.log1p(age), age <= 16, age > 64, d["frame"].seconds.to_numpy(), (x[:, :, 13] > 0).any(1)]
    old = d["old"].astype(float)
    base = d["topaz"]
    new = d["new"]

    def make(*updates, clock=True):
        prefix = np.c_[base, elapsed] if clock else base
        if not updates:
            return prefix, old
        v = np.concatenate(updates, 2)
        mask = d["ok"]
        first = (v * (mask & d["same"])[:, :, None]).max(1)
        other = (v * (mask & ~d["same"])[:, :, None]).max(1)
        return np.c_[prefix, first, other], np.concatenate([old, v], 2)

    bank = dict(topaz=make(clock=False), clock=make(), state=make(life), cue=make(life, new))
    bank.update({name: make(life, new, v) for name, v in view.items()})
    bank.update(
        no_cue=make(life, view["full"]),
        fire=make(life, new[:, :, :6], view["full"]),
        hit=make(life, new[:, :, 6:], view["full"]),
        shift=make(life, d["prior"], view["full"]),
    )
    return bank


def predict(d, mat, split):
    train, test = d["folds"][split]
    target = d["event"]
    assert test.sum() == test.any(0).sum()
    held = test.any(0) & d["unique"]
    options = dict(ok=d["ok"], yes=target, outcome=d["actual"])
    chance = {}
    choice = {}
    bank = {}
    for key, (clock, actor) in mat.items():
        if split != "strict" and key not in (
            "topaz",
            "frozen",
            "full",
            "foe",
            "helper",
            "turn",
            "travel",
            "no_cue",
            "sight",
        ):
            continue
        prob = np.zeros(len(target))
        role = np.zeros(d["ok"].shape)
        delay = np.zeros_like(prob)
        for a, b in zip(train, test, strict=True):
            b = b & d["unique"]
            if not b.any():
                continue
            assert not (a & b).any()
            prob[b] = odds(clock, a, b, target)
            if key == "clock":
                role[b] = choice["topaz"][b]
            else:
                role[b] = identity(actor, a, b, options)
            if key in ("full", "topaz", "frozen"):
                enough = d["delta"] <= 128
                soon = b & enough
                if soon.any():
                    delay[soon] = odds(clock, a & target & enough, soon, d["when"] >= 64)
        chance[key] = prob[:, None]
        choice[key] = role
        bank[key] = prob[:, None] * role
        if key in ("full", "topaz", "frozen"):
            bank[key + "_late"] = bank[key] * delay[:, None]
    bank["choice"] = chance["frozen"] * choice["full"]
    bank["chance"] = chance["full"] * choice["frozen"]
    return held, bank


def measure(d, bank, held, split, rows):
    def metrics(p, yes):
        outcome = d["actual"]
        valid = loss(p, yes, outcome)
        mass = p.sum(1)
        prob = p / mass[:, None].clip(min=1e-14)
        without = loss(prob, yes, outcome)
        trade = (p * d["same"]).sum(1)
        lead = loss(p.reshape(-1, 5, 5).sum(2), yes, outcome // 5)
        victim = loss(p.reshape(-1, 5, 5).sum(1), yes, outcome % 5)
        other = mass - trade
        likelihood = np.where(yes, p[np.arange(len(p)), outcome], 1 - mass)
        return dict(
            pair=valid,
            conditional=without,
            regainer=lead,
            target=victim,
            event=((yes - mass) ** 2, None),
            trade=((trade - yes * d["role"]) ** 2, None),
            separate=((other - yes * (1 - d["role"])) ** 2, None),
            nll=(-np.log(likelihood.clip(min=1e-12)), None),
        )

    for horizon, post in [("all", ""), ("late", "_late")]:
        y = d["event"] & ((d["when"] >= 64) if post else True)
        model = "full" + post
        test = metrics(bank[model], y)
        for key, p in bank.items():
            if key == model or key.endswith("_late") != bool(post):
                continue
            ref = key.removesuffix("_late")
            control = metrics(p, y)
            for task, (before, correct) in control.items():
                if task not in ("pair", "event", "conditional") and (post or ref not in ("topaz", "frozen")):
                    continue
                if post and task == "conditional":
                    continue
                if split != "strict" and task != "pair":
                    continue
                after, latest = test[task]
                for scope, filter_ in [
                    ("all", held),
                    ("fast", d["delta"] <= 16),
                    ("long", d["delta"] > 16),
                    ("quiet", (d["new"][:, :, 0] * d["ok"]).max(1) == 0),
                ]:
                    if scope != "all" and (
                        task != "pair" or ref not in ("frozen", "topaz") or post or split != "strict"
                    ):
                        continue
                    m = held & filter_ & (y if task == "conditional" else True)
                    if not m.any():
                        continue
                    a, b = before[m], after[m]
                    rec = dict(
                        task=task,
                        model="full",
                        ref=ref,
                        split=split,
                        horizon=horizon,
                        scope=scope,
                        n=m.sum(),
                        events=(y[m] & d["role"][m].astype(bool)).sum()
                        if task == "trade"
                        else (y[m] & ~d["role"][m].astype(bool)).sum()
                        if task == "separate"
                        else y[m].sum(),
                        base=a.mean(),
                        score=b.mean(),
                        gain=(a - b).mean(),
                        **stats(d["frame"].loc[m], a - b),
                    )
                    if correct is not None:
                        rec.update(old=correct[m].sum(), correct=latest[m].sum())
                    rows.append(rec)
                    if scope == "all" and task == "pair" and (split == "strict" or ref == "frozen"):
                        print(
                            "score",
                            horizon,
                            split,
                            ref,
                            m.sum(),
                            rec["old"],
                            rec["correct"],
                            *[round(rec[k], 7) for k in ("base", "score", "gain", "series_low", "series_high")],
                            flush=True,
                        )
                        if split == "strict" and ref == "topaz" and not post:
                            assert abs(a.mean() - 0.410951) < 1e-6


def contacts(t, d):
    """Outcome audit only. Keep separate from all model features."""
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 2] >= 0) & (ev[:, 3] >= 0) & (ev[:, 4] == 1) & (ev[:, 5] == 0) & (ev[:, 6] > 0)]
    when = np.full((len(d["ids"]), 10, 10), 999)
    for k, index in enumerate(d["ids"]):
        r = t["r"][index]
        a, b = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, i, j, *_ = ev[a:b].T
        dt = tick - d["tick"][k]
        horizon = min(192, t["remaining"][index], t["second"][index]) - d["delta"][k]
        use = (dt > 0) & (dt <= horizon)
        np.minimum.at(when[k], (i[use], j[use]), dt[use])
    r = np.arange(len(when))[:, None]
    d["out"] = when[r, d["src"], d["dst"]]
    d["incoming"] = when[r, d["dst"], d["src"]]


def compare(d, bank, held, split, rows):
    checks = [
        ("frozen", "helper"),
        ("frozen", "foe"),
        ("foe", "helper"),
        ("turn", "travel"),
        ("frozen", "travel"),
        ("frozen", "turn"),
        ("frozen", "killer"),
        ("frozen", "sight"),
        ("sight", "reverse"),
        ("no_cue", "fire"),
        ("no_cue", "hit"),
        ("clock", "state"),
        ("state", "cue"),
        ("topaz", "clock"),
    ]
    y = d["event"]
    for ref, key in checks:
        if ref not in bank or key not in bank:
            continue
        a, old = loss(bank[ref], y, d["actual"])
        b, correct = loss(bank[key], y, d["actual"])
        rows.append(
            dict(
                task="contrast",
                model=key,
                ref=ref,
                split=split,
                scope="all",
                horizon="all",
                n=held.sum(),
                events=(y & held).sum(),
                old=old[held].sum(),
                correct=correct[held].sum(),
                base=a[held].mean(),
                score=b[held].mean(),
                gain=(a - b)[held].mean(),
                **stats(d["frame"].loc[held], (a - b)[held]),
            )
        )
    row = np.arange(len(y))
    # Conditions involve only the Full name and geometric estimates frozen
    # at forecast time. Current refers to the fresh instantaneous ray.
    pred = bank["full"].argmax(1)
    now = d["visible"][row, pred]
    future = d["projected"][row, pred]
    hidden = ~now
    old = d["initial"][row, pred]
    for scope, flag in [
        ("visible", now),
        ("opens", hidden & future),
        ("blocked", hidden & ~future),
        ("new", future & ~old),
        ("retained", future & old),
    ]:
        chosen = held & flag
        if not chosen.any():
            continue
        actual = y & (pred == d["actual"])
        a = bank["frozen"][row, pred]
        b = bank["full"][row, pred]
        pre = (a - actual) ** 2
        after = (b - actual) ** 2
        rows.append(
            dict(
                task="focus",
                model="full",
                ref="frozen",
                split=split,
                horizon="all",
                scope=scope,
                n=chosen.sum(),
                events=actual[chosen].sum(),
                forecast=b[chosen].mean(),
                rate=actual[chosen].mean(),
                prior=a[chosen].mean(),
                base=pre[chosen].mean(),
                score=after[chosen].mean(),
                gain=(pre - after)[chosen].mean(),
                **stats(d["frame"].loc[chosen], (pre - after)[chosen]),
            )
        )


def alerts(t, d, bank, held, split, rows):
    group = d["group"]
    row = np.arange(len(group))
    when = d["when"]

    def earliest(q, c):
        hot = np.flatnonzero(held & (q >= c))
        order = hot[np.lexsort((d["tick"][hot], group[hot]))]
        return order[np.unique(group[order], return_index=True)[1]]

    def example(k, top, q, why):
        ix = d["ids"][k]
        pair = top[k]
        event = d["event"][k]
        rec = d["frame"].iloc[k]
        print(
            "example",
            why,
            rec.demo,
            rec["round"],
            t["r"][ix],
            t["tick"][ix],
            slot(t["i"][ix]),
            slot(t["j"][ix]),
            "tie",
            d["tick"][k],
            slot(d["a"][k]),
            slot(d["b"][k]),
            rec.seconds,
            "call",
            slot(d["src"][k, pair]),
            slot(d["dst"][k, pair]),
            round(q[k], 4),
            "frozen",
            round(bank["frozen"][k, pair], 4),
            "vis",
            bool(d["visible"][k, pair]),
            "response",
            when[k] if event else None,
            slot(t["who"][ix]),
            slot(t["lost"][ix]),
            "actual",
            t["result"][ix],
            t["won"][ix],
            flush=True,
        )

    for horizon, post in [("all", ""), ("late", "_late")]:
        y = d["event"] & ((when >= 64) if post else True)
        shared = np.maximum(bank["full" + post].max(1), bank["frozen" + post].max(1))
        for name in ("full", "frozen", "topaz"):
            p = bank[name + post]
            q = p.max(1)
            top = p.argmax(1)
            hit = y & (d["actual"] == top)
            out = d["out"][row, top]
            inc = d["incoming"][row, top]
            fight = np.minimum(out, inc)
            opposite = (
                (t["result"][d["ids"]] == 3)
                & (t["who"][d["ids"]] == d["dst"][row, top])
                & (t["lost"][d["ids"]] == d["src"][row, top])
            )
            visible = d["visible"][row, top]
            if split == "strict":
                bins = np.digitize(q, [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
                for k in np.unique(bins):
                    sel = held & (bins == k)
                    rows.append(
                        dict(
                            task="calibration",
                            split=split,
                            horizon=horizon,
                            model=name,
                            scope="all",
                            n=sel.sum(),
                            threshold=[0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7][k],
                            events=hit[sel].sum(),
                            forecast=q[sel].mean(),
                            rate=hit[sel].mean(),
                        )
                    )
            peaks = np.zeros(group.max() + 1)
            np.maximum.at(peaks, group[held], q[held])
            cut = np.sort(peaks)[-100]
            probes = [("volume", cut, earliest(q, cut))]
            levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] if not post else [0.05, 0.10, 0.15, 0.2, 0.3]
            if split != "strict":
                levels = [0.2] if not post else [0.1]
            for level in levels:
                probes.extend([("alert", level, earliest(q, level)), ("matched", level, earliest(shared, level))])
            for task, threshold, ids in probes:
                if not len(ids):
                    continue
                good = ids[hit[ids]]
                rows.append(
                    dict(
                        task=task,
                        horizon=horizon,
                        threshold=threshold,
                        model=name,
                        scope="all",
                        split=split,
                        n=len(ids),
                        events=len(good),
                        false=len(ids) - len(good),
                        rate=hit[ids].mean(),
                        forecast=q[ids].mean(),
                        inside=visible[ids].sum(),
                        seen=visible[good].sum(),
                        lead=when[good].mean() / 64 if len(good) else np.nan,
                        late=(when[good] >= 64).sum(),
                        wrong=(y[ids] & ~hit[ids]).sum(),
                        absent=(~d["event"][ids]).sum(),
                        fight=(fight[ids] < 999).sum(),
                        out=(out[ids] < 999).sum(),
                        within=(fight[ids] <= 32).sum(),
                        miss_fight=((fight[ids] < 999) & ~hit[ids]).sum(),
                        miss_out=((out[ids] < 999) & ~hit[ids]).sum(),
                        opposite=opposite[ids].sum(),
                        trades=d["role"][good].sum(),
                        wins=t["won"][d["ids"][good]].sum(),
                    )
                )
                if name == "full" and task == "alert" and split == "strict" and threshold == 0.2 and not post:
                    rank = ids[np.argsort(-q[ids])]
                    for reason, mask in [
                        ("late", hit & (when >= 64)),
                        ("hidden", hit & ~visible),
                        ("false", ~hit & ~y),
                        ("other", hit & (d["role"] == 0)),
                        ("wrong", ~hit & y),
                    ]:
                        chosen = rank[mask[rank]]
                        if len(chosen):
                            example(chosen[0], top, q, reason)


def main():
    t, d = setup()
    mat = design(d, geometry(d))
    rows = []
    contacts(t, d)
    for split in d["folds"]:
        held, bank = predict(d, mat, split)
        measure(d, bank, held, split, rows)
        compare(d, bank, held, split, rows)
        alerts(t, d, bank, held, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "unakitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
