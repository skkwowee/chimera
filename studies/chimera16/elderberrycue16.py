"""Elderberry. Does one teammate's posture forecast the other's movement?

Development only. At a Dahlia gun death, select the surviving opponent
nearest the killer in 3D (A). Select the surviving teammate nearest A on
the victim's side (B). Break ties by slot. Keep these specific players.
At the kill and again 16 ticks later, require A, B and the killer to be
alive, with the round still running. They can die subsequently. No future
survival, position, assistance or realized engagement selects an example.

Fixed primary comparison is held strict Brier for Advance at +16, New
versus Own. In eight samples at 8-tick intervals over the next second,
does B displace at least 80 horizontal units along the direction from B
at forecast time to the killer's position at the original death? Count
the first crossing while B lives. Retreat uses the reverse direction.
Turn requires at least 15 degrees of yaw improvement toward that fixed
direction and final error no larger than 20 degrees. Skipped poses,
earlier death and round end cannot create a hit. In each sample set two
clocks have a missing position followed by a live one. Score the actual
available samples without dropping those episodes. Exchange means later
opposing firearm HP damage in either direction between B and the killer
through tick 128 from the kill. Death is any subsequent death of B by
that limit. Neither tactical outcome implies an intentional response.

Own includes current B and killer posture, aim and movement, sight, roster,
resources, bilateral navigation opening estimates from the kill, emitted
firearm and footstep and recorded damage features for all three in the
past quarter second, current A health, reload and flash and the earlier
state of A. New adds A's current displacement, its projection onto B's
motion and the common target, stance and facing, and A-killer updated
sight proxies. All models at the original kill use A's then-current
position and sight, so the incremental motion terms refer to the quarter
second ending at that kill. Only +16 measures a post-kill update.

Move and Look separately add the movement and orientation/sight features.
Other substitutes another teammate for the added terms, Target substitutes
another enemy where possible. Spare and Alternate restrict to clocks with
such live substitutions. Lag adds only historical motion. Whole pools
movement and facing of all living teammates except B weighted by proximity,
Rival substitutes surviving enemies except the killer and Prior_team uses
the preceding interval for the same teammates. Stale uses only the kill
state in a refit on the same +16 eligible training sample and predicts
the identical +16 endpoint. It is a timing diagnostic, not an alert at +0.

Close is A and B within 450 units at kill. Local also requires A within
900 units of the killer. Opening is a newly available screen from A to
the killer. Features estimate opportunities, not attention or intent.
Map, team and extra development refits overlap. Strict excludes teams,
event and map. Logistic fits with ridge 80 scale on each training fold.
Positive gains lower loss. Intervals resample series at fixed forecasts.
First uses the earliest qualifying clock per round with higher score on
a tie. Budget chooses cutoffs retrospectively from held round peaks. Lead
is median seconds from forecast on successful calls. Lost, Exchange and
Dual count successful calls where B dies, exchanges with the killer, or
both A and B damage the killer, respectively, by tick 128. Examples are
diagnostics selected for large probability changes after scoring.

Residual rows show observed Advance minus Own probability in subsets.
Push and Pull indicate A moving at least 25 units toward or away from
the frozen killer location in the first quarter second. Neutral lies in
between. Started requires a push after less than 12 units before death.
Braked requires at most 12 after a previous push. Seen requires B's
nominal screen covering A at update. Still requires B having moved less
than 18 units. Outcome rows retrospectively split by B's subsequent
advance. After counts contacts strictly after that threshold. These
descriptive comparisons are affected by earlier death, distance and
momentum and must not be read as effects of a choice.
"""

import numpy as np
import pandas as pd
from dahliacue16 import OUT, samples
from dahliagrid16 import OFF, grid
from quincecue16 import odds
from teakcue16 import stats


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v)[..., None].clip(min=1)


def dot(a, b):
    return (a * b).sum(-1)


def heading(x):
    angle = x[..., 3] * np.pi / 180
    return np.stack([np.cos(angle), np.sin(angle)], -1)


def deviation(x, direction):
    return np.degrees(np.arccos(dot(heading(x), direction).clip(-1, 1)))


def inputs():
    z = samples()
    x = grid(z)
    kill = z["i"]
    row = np.arange(len(kill))
    at = x[:, 3]
    opposing = z["ok"]
    # Select roles only once at the kill, including ties by player slot.
    gap = norm(at[:, :, :3] - at[row, kill, None, :3])
    a = np.where(opposing, gap, np.inf).argmin(1)
    available = opposing & (np.arange(10) != a[:, None])
    spacing = norm(at[:, :, :3] - at[row, a, None, :3])
    b = np.where(available, spacing, np.inf).argmin(1)
    extra = available & (np.arange(10) != b[:, None])
    c = np.where(extra, spacing, np.inf).argmin(1)
    c = np.where(extra.any(1), c, a)
    rival = (at[:, :, 5] > 0) & ~opposing & (np.arange(10) != kill[:, None])
    enemy = np.where(rival, spacing, np.inf).argmin(1)
    enemy = np.where(rival.any(1), enemy, kill)
    ix = z["active"] & available.any(1)
    assert (a[ix] != b[ix]).all()
    with np.load(OUT / "dahliaframe-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        updated = f["h"][:, 0]
    with np.load(OUT / "dahliabank-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        paths = f["routes"][(row, b * 5 + kill % 5)]
    cxt = dict(
        x=x,
        a=a,
        b=b,
        c=c,
        enemy=enemy,
        kill=kill,
        row=row,
        initial=ix,
        updated=updated,
        close=spacing[row, b] <= 450,
        local=(spacing[row, b] <= 450) & (gap[row, a] <= 900),
        routes=paths,
    )
    return z, cxt


def events(z, t, age):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(t["row"])
    packet = np.zeros((n, 3, 4))
    contact = np.full(n, 999)
    lost = np.full(n, 999)
    tag = np.full(n, 999)
    own = np.full(n, 999)
    for k in np.flatnonzero(t["initial"]):
        lo, hi = np.searchsorted(events[:, 0], [z["r"][k], z["r"][k] + 1])
        _, tick, src, dst, gun, kind, damage = events[lo:hi].T
        dt = tick - z["tick"][k] - age
        opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        hp = opp & (kind == 0) & (damage > 0)
        fire = (src >= 0) & (gun == 1) & (kind == 2)
        step = (src >= 0) & (kind == 3)
        observed = (dt <= 0) & (dt > -16)
        a, b, c = t["a"][k], t["b"][k], t["kill"][k]
        for j, p in enumerate((a, b, c)):
            packet[k, j] = [
                (observed & fire & (src == p)).sum(),
                (observed & step & (src == p)).any(),
                (observed & hp & (src == p)).any(),
                (observed & hp & (dst == p)).any(),
            ]
        later = (dt > 0) & (dt <= 128 - age)
        mutual = ((src == b) & (dst == c)) | ((src == c) & (dst == b))
        contact[k] = dt[hp & later & mutual].min(initial=999)
        own[k] = dt[hp & later & (src == b) & (dst == c)].min(initial=999)
        lost[k] = dt[(kind == 1) & later & (dst == b)].min(initial=999)
        tag[k] = dt[hp & later & (src == a) & (dst == c)].min(initial=999)
    return packet, dict(exchange=contact, death=lost, lead_hit=tag, deal=own)


def labels(z, t, age):
    packet, values = events(z, t, age)
    a, b, k, row = t["a"], t["b"], t["kill"], t["row"]
    u = OFF.searchsorted(age)
    x = t["x"]
    now = x[:, u]
    ok = t["initial"] & (z["remaining"] > age) & (now[row, a, 5] > 0) & (now[row, b, 5] > 0) & (now[row, k, 5] > 0)
    origin = now[row, b]
    aim = unit(x[row, 3, k, :2] - origin[:, :2])
    y = x[row[:, None], u + np.arange(1, 9), b[:, None]]
    alive = y[:, :, 5] > 0
    print("pose reappears", age, ((alive[:, 1:] & ~alive[:, :-1])[ok]).any(1).sum(), flush=True)
    progress = dot(y[:, :, :2] - origin[:, None, :2], aim[:, None])
    angle = deviation(origin, aim)
    turn = deviation(y, aim[:, None])
    when = np.arange(8, 65, 8)

    def crossing(mask):
        return np.where(mask & alive, when, 999).min(1)

    values.update(
        advance=crossing(progress >= 80),
        retreat=crossing(progress <= -80),
        turn=crossing((angle[:, None] - turn >= 15) & (turn <= 20)),
    )
    return ok, packet, values


def design(z, t, age, packet):
    a, b, k, c, row = t["a"], t["b"], t["kill"], t["c"], t["row"]
    u = OFF.searchsorted(age)
    x = t["x"]
    old = x[:, OFF.searchsorted(age - 16)]
    now = x[:, u]
    ky = now[row, k]
    origin = x[row, 3, k, :2]
    g = t["updated"] if age else z["geom"][:, 1]
    pose = now[row, b]
    delta = pose[:, :2] - old[row, b, :2]
    speed = norm(delta)
    to = unit(origin - pose[:, :2])
    before = x[row, OFF.searchsorted(age - 8), b, :2] - old[row, b, :2]
    route = t["routes"]
    advance = dot(delta, to)
    local = g[row, b, k]
    reverse = g[row, k, b]
    # B and killer state, including B's recent acceleration and focus.
    alt = (now[:, :, 5] > 0) & (np.arange(10) // 5 == k[:, None] // 5) & (np.arange(10) != k[:, None])
    threat = (alt * g[row, :, b, 6]).max(1)
    busy = (alt * g[row, b, :, 6]).max(1)
    team = (now[:, :, 5] > 0) & (np.arange(10) // 5 == a[:, None] // 5)
    other = (now[:, :, 5] > 0) & ~team
    memory = x[row, 3, a]
    hist = memory[:, :2] - x[row, 1, a, :2]
    history = x[row, 1, a, :2] - x[row, 0, a, :2]
    old_g = z["geom"][:, 1]
    ag = old_g[row, a, k]
    ka = old_g[row, k, a]
    relative = memory[:, :2] - pose[:, :2]
    nearby = np.exp(-norm(relative) / 400)
    toward = unit(origin - memory[:, :2])
    kd = ky[:, :2] - old[row, k, :2]
    base = np.c_[
        k < 5,
        z["seconds"],
        team.sum(1),
        other.sum(1),
        ky[:, 13],
        ky[:, 5],
        ky[:, 7],
        norm(kd),
        dot(kd, to),
        pose[:, 5],
        pose[:, 7],
        pose[:, 9],
        pose[:, 10],
        pose[:, 11],
        pose[:, 14] > 0,
        speed,
        advance,
        np.abs(advance),
        dot(before, to),
        dot(delta - before, to),
        dot(heading(pose), to),
        np.exp(-deviation(pose, to) / 22),
        dot(heading(pose), unit(delta)),
        norm(delta - before * 2),
        dot(unit(delta), to),
        local[:, [0, 1, 2, 3, 4, 6]],
        reverse[:, [3, 4, 6]],
        busy,
        threat,
        route[:, 0, [0, 1, 3, 7, 9]],
        route[:, 1, [0, 7]],
        nearby,
        dot(unit(relative), unit(delta)),
        dot(unit(relative), to),
        dot(heading(pose), unit(relative)),
        memory[:, 5],
        memory[:, 7],
        ag[:, [0, 3, 4, 6]],
        ka[:, [3, 6]],
        packet.reshape(len(k), -1),
    ]

    def dynamic(w, who, g0, mover):
        loc = now[row, w]
        v = loc[:, :2] - old[row, w, :2] if mover is None else mover
        gap = unit(x[row, 3, who, :2] - loc[:, :2])
        align = dot(v, gap)
        separ = loc[:, :2] - pose[:, :2]
        sync = dot(unit(v), unit(delta))
        here = g0[row, w, who]
        opp = g0[row, who, w]
        body = np.c_[
            norm(v), align, np.abs(align), dot(v, unit(separ)), sync, dot(v, to), nearby * align, nearby * sync
        ]
        angle = np.c_[
            dot(heading(loc), gap), dot(heading(loc), heading(pose)), loc[:, 11], here[:, [3, 4, 6]], opp[:, [3, 6]]
        ]
        return body, angle

    move, angle = dynamic(a, k, g, None)
    alternate = dynamic(np.where(now[row, c, 5] > 0, c, a), k, g, None)
    wrong = t["enemy"]
    shifted = dynamic(a, np.where(now[row, wrong, 5] > 0, wrong, k), g, None)
    stale = np.c_[
        norm(hist),
        dot(hist, toward),
        dot(unit(hist), unit(delta)),
        dot(heading(memory), toward),
        dot(heading(memory), heading(pose)),
        memory[:, 11],
    ]
    earlier = np.c_[
        norm(history), dot(history, toward), dot(unit(history), unit(delta)), dot(heading(x[row, 1, a]), toward)
    ]
    shared = np.c_[base, stale] if age else np.c_[base, earlier]
    lag = np.c_[earlier, norm(hist), dot(hist, toward), nearby * dot(hist, toward)] if age else earlier
    trigger = np.c_[now[row, a, 5], now[row, a, 14] > 0, now[row, a, 9]]
    shared = np.c_[shared, trigger]
    sets = {
        "own": shared,
        "new": np.c_[shared, move, angle],
        "move": np.c_[shared, move],
        "look": np.c_[shared, angle],
        "other": np.c_[shared, *alternate],
        "target": np.c_[shared, *shifted],
        "lag": np.c_[shared, lag],
    }

    # Pool evidence across a full team in B-centred coordinates.
    def collective(group, snapshot, start):
        p = snapshot[:, :, :2]
        direction = unit(origin[:, None] - p)
        v = p - start[:, :, :2]
        distance = norm(p - pose[:, None, :2])
        w = np.exp(-distance / 650) * group
        gain = dot(v, direction).clip(-65, 65)
        projected = dot(v, to[:, None]).clip(-65, 65)

        def mean(q):
            return (q * w).sum(1) / w.sum(1).clip(min=0.15)

        return np.c_[
            mean(gain),
            mean(projected),
            mean(dot(v, unit(delta)[:, None])),
            mean(dot(heading(snapshot), direction)),
            mean(gain > 20),
            mean(gain < -20),
            mean(norm(v).clip(max=65)),
            mean(dot(heading(snapshot), to[:, None])),
        ]

    friends = team & (np.arange(10) != b[:, None])
    enemies = other & (np.arange(10) != k[:, None])
    partners = collective(friends, now, old)
    previous = collective(friends, old, x[:, OFF.searchsorted(age - 32)])
    sets["whole"] = np.c_[shared, partners]
    sets["rival"] = np.c_[shared, collective(enemies, now, old)]
    sets["prior_team"] = np.c_[shared, previous]
    flags = dict(
        close=t["close"],
        local=t["local"],
        distant=~t["close"],
        spare=(a != c) & (now[row, c, 5] > 0),
        alternate=(k != t["enemy"]) & (now[row, t["enemy"], 5] > 0),
        quiet=~packet[:, :, 0].any(1),
        still=speed < 18,
        approach=move[:, 1] > 25,
        opening=(ag[:, 3] == 0) & (g[row, a, k, 3] > 0),
        falling=move[:, 1] < -25,
        ready=advance > 22,
        seen=g[row, b, a, 3] > 0,
        step=packet[:, 0, 1] > 0,
        shoot=packet[:, 0, 0] > 0,
        no_view=local[:, 3] == 0,
        moving=speed >= 18,
        shared=partners[:, 0] >= 20,
        pulling=partners[:, 0] <= -20,
        ground=speed < 5,
    )
    return sets, flags


def estimate(z, split, valid, features, y):
    train = z["train"][split]
    held = z["test"][split]
    mask = valid & held.any(0)
    p = {key: np.zeros(len(mask)) for key in features}
    # One vote per opportunity. Same training and held clocks for all comparisons.
    seen = np.zeros_like(valid)
    for tr, te in zip(train, held, strict=True):
        basis = tr & valid
        query = te & valid
        if not query.any():
            continue
        assert not (basis & query).any() and not (query & seen).any()
        seen |= query
        for key, x in features.items():
            p[key][query] = odds(x, basis, query, y)
    np.testing.assert_array_equal(mask, seen)
    return mask, p


def compare(z, age, task, split, y, score, groups, rows):
    test, bank = score
    main = bank["new"]
    for ref, base in bank.items():
        if ref == "new":
            continue
        for scope, ix in [("all", test), *groups.items()]:
            if scope != "all" and (age != 16 or split != "strict" or task != "advance"):
                continue
            if scope != "all" and ref != "own" and scope not in ("spare", "alternate", "local"):
                continue
            take = test & ix
            if not take.any():
                continue
            old = (y[take] - base[take]) ** 2
            new = (y[take] - main[take]) ** 2
            diff = old - new
            rows.append(
                dict(
                    task=task,
                    split=split,
                    scope=scope,
                    age=age,
                    model="new",
                    ref=ref,
                    n=take.sum(),
                    hits=y[take].sum(),
                    rate=y[take].mean(),
                    forecast=main[take].mean(),
                    prior=base[take].mean(),
                    score=new.mean(),
                    base=old.mean(),
                    gain=diff.mean(),
                    **stats(z["frame"].iloc[take], diff),
                )
            )
            if scope == "all" and (split == "strict" or ref == "own"):
                print(
                    "score",
                    age,
                    split,
                    task,
                    ref,
                    take.sum(),
                    y[take].sum(),
                    round(old.mean(), 6),
                    round(new.mean(), 6),
                    round(rows[-1]["series_low"], 6),
                    round(rows[-1]["series_high"], 6),
                    flush=True,
                )

    if "whole" in bank:
        for ref in ("own", "rival", "prior_team", "new"):
            if ref not in bank:
                continue
            a = (bank[ref][test] - y[test]) ** 2
            b = (bank["whole"][test] - y[test]) ** 2
            rows.append(
                dict(
                    task=task,
                    split=split,
                    scope="all",
                    age=age,
                    model="whole",
                    ref=ref,
                    n=test.sum(),
                    hits=y[test].sum(),
                    rate=y[test].mean(),
                    forecast=bank["whole"][test].mean(),
                    prior=bank[ref][test].mean(),
                    score=b.mean(),
                    base=a.mean(),
                    gain=(a - b).mean(),
                    **stats(z["frame"].iloc[test], a - b),
                )
            )
            if ref == "own" and split == "strict":
                print(
                    "collective",
                    task,
                    age,
                    round(a.mean(), 6),
                    round(b.mean(), 6),
                    round(rows[-1]["series_low"], 6),
                    round(rows[-1]["series_high"], 6),
                    flush=True,
                )


def alerts(z, t, age, task, values, score, rows):
    test, bank = score
    delta = values[task]
    success = delta < 999
    r = z["r"]
    tick = z["tick"] + age
    for model in ("new", "own", "whole"):
        if model not in bank:
            continue
        p = bank[model]
        peak = np.zeros(r.max() + 1)
        np.maximum.at(peak, r[test], p[test])
        for scope, level in [("first", v) for v in (0.3, 0.5, 0.7)] + [("budget", np.sort(peak)[-250])]:
            q = np.flatnonzero(test & (p >= level))
            if not len(q):
                continue
            order = q[np.lexsort((t["a"][q], -p[q], tick[q], r[q]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            hit = ix[success[ix]]
            lead = delta[hit] / 64
            rows.append(
                dict(
                    task=task,
                    scope=scope,
                    model=model,
                    split="strict",
                    threshold=level,
                    age=age,
                    n=len(ix),
                    hits=len(hit),
                    rate=success[ix].mean(),
                    forecast=p[ix].mean(),
                    lead=np.median(lead) if len(lead) else np.nan,
                    second=(lead >= 1).sum(),
                    lost=(values["death"][hit] < 999).sum(),
                    exchange=(values["exchange"][hit] < 999).sum(),
                    dual=((values["lead_hit"][hit] < 999) & (values["deal"][hit] < 999)).sum(),
                )
            )
        if model == "new" and task == "advance" and age == 16:
            change = p - bank["own"]
            for axis in (change, -change):
                chosen = np.flatnonzero(test & t["close"])
                rank = chosen[np.argsort(-axis[chosen])]
                for indicator in (success, ~success):
                    for h in rank[indicator[rank]][:1]:
                        print(
                            "example",
                            r[h],
                            z["tick"][h],
                            t["kill"][h],
                            t["a"][h],
                            t["b"][h],
                            round(p[h], 4),
                            round(bank["own"][h], 4),
                            delta[h],
                            values["exchange"][h],
                            values["death"][h],
                            flush=True,
                        )


def audit(t, z, valid, flags, score, values, rows):
    test, p = score
    k = t["kill"]
    row = t["row"]
    a = t["a"]
    t["b"]
    x = t["x"]
    death = x[:, 3]
    curr = x[:, 5]
    path = unit(death[row, k, :2] - death[row, a, :2])
    steps = dot(curr[row, a, :2] - death[row, a, :2], path)
    earlier = dot(death[row, a, :2] - x[row, 1, a, :2], path)
    advance = values["advance"] < 999
    faster = (steps >= 25) & (earlier < 12)
    braked = (steps <= 12) & (earlier >= 25)
    blocks = {
        "push": steps >= 25,
        "neutral": abs(steps) < 25,
        "pull": steps <= -25,
        "started": faster,
        "braked": braked,
    }
    for suffix, group in [
        ("", valid),
        ("_close", flags["close"]),
        ("_still", flags["still"]),
        ("_seen", flags["seen"]),
    ]:
        for tag, category in blocks.items():
            take = test & category & group
            if not take.any():
                continue
            residual = advance[take] - p["own"][take]
            rows.append(
                dict(
                    task="residual",
                    split="strict",
                    age=16,
                    model="own",
                    scope=tag + suffix,
                    n=take.sum(),
                    hits=advance[take].sum(),
                    rate=advance[take].mean(),
                    forecast=p["own"][take].mean(),
                    gain=residual.mean(),
                    **stats(z["frame"].iloc[take], residual),
                )
            )
    for label, group in [
        ("advance", advance),
        ("not_advance", ~advance),
        ("close_advance", advance & flags["close"]),
        ("close_other", ~advance & flags["close"]),
    ]:
        take = test & group
        when = values["advance"][take]
        contact = values["exchange"][take]
        rows.append(
            dict(
                task="outcomes",
                age=16,
                scope=label,
                split="strict",
                n=take.sum(),
                hits=(when < 999).sum(),
                exchange=(contact < 999).sum(),
                after=((when < contact) & (contact < 999)).sum(),
                lost=(values["death"][take] < 999).sum(),
                dual=((values["lead_hit"][take] < 999) & (values["deal"][take] < 999)).sum(),
            )
        )


def main():
    z, t = inputs()
    rows = []
    prior = None
    for age in (0, 16):
        valid, packet, values = labels(z, t, age)
        x, flags = design(z, t, age, packet)
        if age == 0:
            prior = x["new"]
        else:
            x["stale"] = prior
        tasks = ("advance",) if age == 0 else ("advance", "retreat", "turn", "exchange", "death")
        for task in tasks:
            observed = values[task] < 999
            for split in z["train"] if task == "advance" and age else ("strict",):
                if split == "strict" and task == "advance" and age:
                    include = tuple(x)
                elif task == "advance":
                    include = ("new", "own", "whole", "move")
                else:
                    include = ("new", "own", "whole", "stale")
                score = estimate(z, split, valid, {k: x[k] for k in include}, observed)
                compare(z, age, task, split, observed, score, flags, rows)
                if split == "strict" and task == "advance" and age:
                    audit(t, z, valid, flags, score, values, rows)
                if split == "strict":
                    alerts(z, t, age, task, values, score, rows)
    pd.DataFrame(rows).to_csv(OUT / "elderberrycue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
