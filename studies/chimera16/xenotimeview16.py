"""Xenotime. Friendly turns relative to estimated reports.

Primary at +64 ticks. Variscite development clocks one second after a
single opposing gun kill. Unchanged roster and active round at decision,
at least two living friends. Forecast the first friendly gun discharger
within five seconds with at least one second before any shot or opposing
gun HP (Clean). Earlier events, ties, no action and short rounds remain
negatives. No selection on later survival or activity. Compare Update
to Control with event rate fixed, using six-class summed Brier incl none.

Control has friendly equipment, exposure, motion, reports and screens
through decision, including lateral cue signs estimated at tick +32,
absolute facing, yaw history, prior turn relative to reports and relative
sideways motion. Update adds signed change +32 to +64 toward or away
from a sole lateral quadrant in a channel, never a real target location.
Prior removes the relative earlier turn. Timing also adds subdivisions.
Wrong cycles the entire reaction block within team. Other_turn or
Other_report moves only one component. Earlier and later angular signs
are associations with report side. They cannot identify a response cause.

Unakite and Sapphire estimated screen uses static walls, field of view,
scope, smoke and flash. Anonymous player_sound step reports within 1100
units and weapon_fire guns within 2000 at interpolated positions. Suppress
self and any same-channel in-range ally contamination in the same eight
tick bin. Assume sharing of friendly information. No unseen locations
or emitter identities in predictors. Hearing and attention unknown.

Clean probability multiplies fitted Wait and conditional friendly first
discharge given Wait. Both are logistic models on compact team inputs,
penalty 10. Conditional assignment ridge on centered friendly features
targets indicator minus uniform, penalty 45, floor .005 then normalize.
Soft uses conditional softmax penalty 10 instead. Training only selects
positive cases. Any drops the lead requirement. Survive requires Clean
plus gun HP dealt to an opponent and no death of shooter from discharge
through one second later or earlier round end. Follow names the next
unique other friendly discharger within two seconds of Clean, Answer
additionally requires this helper deal opposing gun HP and stay alive
over the analogous one second. These four event rates use clipped ridge
penalty 48. Shared flags overlap in enemies dealt gun HP by both within
their respective windows. Contact need not involve the same opponent.

Secondary at +32 ticks. Rebuild eligible risk set a half second after
the kill, without conditioning on later survival, deaths, round length
or observations through +64. Regress three classes, yaw increases or
decreases 12 to 150 degrees or neither by +64, relative to +32. Dead or
missing later poses count as neither. Clip two ridge estimates, normalize
if over one, penalty 40. Control includes yaw and movement over ticks 0
to +32, ally bearing and distance, screen, own activity, channel timing
and unsigned flags of a sole lateral sector per channel. Actual adds
both signs, Wrong uses other teammates, Stale uses ticks 1 to 16 only,
Step or Gun adds one sign. Sector is relative to yaw at +32. The turn
may reflect preexisting attention, a common target or map geometry.

Raw turn counts hits toward and count away, early and false are analogous
pretrend counts. Trend compares signed excess from +32 to +48 with the
equal-duration 0 to +16 pretrend. Fresh means reports in +17..32 but
none earlier since kill for that channel. Quiet requires no current
estimated sight and no own gunfire since kill. Isolated additionally
excludes other channel. Opposite requires quiet and nearest ally across
the other side. Only fresh scopes precede the report for pretrend.

Strict excludes event, teams and map, Teams permits same map, Maps holds
out map alone. Gains are Brier reductions, intervals resample series at
fixed fits. First calls earliest threshold per round and side. Switch
takes first positive-score name disagreement. Alert_turned restricts to
a selected player turning toward with no screen at either endpoint or
own fire during update. Alert_changed requires a switch too. Gains on
calls are observed minus predicted, on Switch accuracy difference. Lead
is median seconds to named shot among hits. Ticks 64 Hz. Anonymous slots
one-based in print, zero missing, 999 absent time. Secondary contrasts
exploratory, no adjustment for multiple tests.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from salalbank16 import geometry
from sapphireview16 import signals
from unakiteview16 import design
from varisciteview16 import dataset, logistic, ridge, softmax


def outcomes(y):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [y["r"], y["r"] + 1])
    n = len(lo)
    alternate = np.full(n, -1)
    delay, hit, death = np.full((3, n), 999)
    assist = np.zeros(n, bool)
    for j in np.flatnonzero(y["clean"]):
        _, tick, i, k, gun, kind, dmg = raw[lo[j] : hi[j]].T
        dt = tick - y["tick"][j]
        later = dt - y["shoot"][j]
        other = (i >= 0) & (i // 5 == y["side"][j]) & (i != y["actor"][j])
        nearby = (later > 0) & (later <= 128) & (gun == 1)
        shot = nearby & other & (kind == 2)
        if not shot.any():
            continue
        fire = dt[shot].min()
        who = np.unique(i[shot & (dt == fire)])
        if len(who) != 1:
            continue
        u = who[0]
        alternate[j] = u
        delay[j] = fire
        window = (dt >= fire) & (dt <= fire + 64)
        hp = (i >= 0) & (k >= 0) & (i // 5 != k // 5) & (kind == 0) & (gun == 1) & (dmg > 0)
        hit[j] = dt[hp & window & (i == u)].min(initial=999)
        death[j] = dt[window & (kind == 1) & (k == u)].min(initial=999)
        hero = hp & (i == y["actor"][j]) & (later >= 0) & (later <= 64)
        assist[j] = np.isin(k[hp & window & (i == u)], k[hero]).any()
    y.update(alternate=alternate, delay=delay, other_hit=hit, other_death=death, assist=assist)
    y["labels"] = dict(
        clean=np.where(y["clean"], y["actor"], -1),
        any=y["actor"],
        survive=np.where(y["clean"] & y["hit_survived"], y["actor"], -1),
        follow=alternate,
        answer=np.where((hit < 999) & (death == 999), alternate, -1),
    )
    print("named", {k: (v >= 0).sum() for k, v in y["labels"].items()}, "shared", assist.sum(), flush=True)


def inputs(t, bank, frames, y):
    pool, act = design(t, bank, frames, y)
    rate = np.c_[pool["compact"], y["enemy_size"] / 5, y["size"] > y["enemy_size"]]
    g, i, n = y["group"], y["slots"], y["size"]
    a = y["pos"][g]
    hist = bank[a, :, i]
    start = n.cumsum() - n
    peer = start[g] + (np.arange(len(g)) - start[g] + 1) % n[g]

    def center(x):
        return x - (np.add.reduceat(x.astype(float), start, axis=0) / n[:, None])[g]

    notes = t["earlier"][a, i]
    sector = notes.any(2)
    sign = (sector[:, :, 1].astype(float) - sector[:, :, 3]) * (sector.sum(2) == 1)
    clear = sign != 0
    new = clear & ~notes[:, :, 2:].any((2, 3))
    yaw = np.deg2rad(hist[:, :, 3])
    movement = hist[:, 8, :2] - hist[:, 4, :2]
    face = np.stack([np.cos(yaw[:, 4]), np.sin(yaw[:, 4])], 1)
    lateral = (movement[:, 1] * face[:, 0] - movement[:, 0] * face[:, 1]) / 115

    def delta(k, l):
        z = yaw[:, l] - yaw[:, k]
        return np.rad2deg(np.arctan2(np.sin(z), np.cos(z)))

    pre, post = delta(0, 4), delta(4, 8)
    prior = delta(0, 2)
    early = delta(4, 6)
    late = delta(6, 8)
    own = t["history"][a, i, 1, :4].any(1)
    moving = np.linalg.norm(movement, axis=1)
    screen = frames[a, :, i, :, 3].astype(bool) & (np.arange(10)[None, None, :] // 5 != i[:, None, None] // 5)
    assert np.array_equal(screen[:, 1].any(1), y["signals"][g, i, 2])
    unseen = ~screen.any((1, 2)) & ~own
    nearest = np.arange(10)[None, :]
    alive = (nearest // 5 == i[:, None] // 5) & (nearest != i[:, None]) & t["live"][a]
    vec = bank[a, 4, :, :2] - hist[:, 4, None, :2]
    best = np.argmin(np.where(alive, np.linalg.norm(vec, axis=-1), np.inf), axis=1)
    dest = vec[np.arange(len(i)), best]
    opposite = np.sin(np.arctan2(dest[:, 1], dest[:, 0]) - yaw[:, 4])[:, None] * sign < -0.7
    y.update(
        opposite=opposite,
        now_sight=screen[:, 1].any(1),
        prior_sight=screen[:, 0].any(1),
        fired=own,
        path=np.c_[delta(0, 2), delta(2, 4), delta(4, 6), delta(6, 8)],
        sign=sign,
        new=new,
        pre=pre,
        post=post,
        prior=prior,
        early_turn=early,
        unseen=unseen,
        isolated=(sector.sum((1, 2)) == 1),
        moving=moving,
    )
    for j, key in enumerate(["step", "gun"]):
        print("channel", key, clear[:, j].sum(), new[:, j].sum(), (clear[:, j] & unseen).sum())

    def angular(d):
        return np.sin(np.deg2rad(d))[:, None]

    def cue_features(s, d):
        return np.c_[
            s * angular(d),
            s * np.clip(d[:, None] / 35, -1, 1),
            (s * d[:, None] >= 12) & (np.abs(d[:, None]) <= 150),
            (s * d[:, None] <= -12) & (np.abs(d[:, None]) <= 150),
        ]

    past = cue_features(sign, pre)
    reaction = cue_features(sign, post)
    timing = np.c_[
        sign * angular(early), sign * angular(late), sign * angular(delta(4, 5)), sign * angular(delta(4, 7))
    ]
    body = np.c_[
        np.sin(yaw[:, 8]),
        np.cos(yaw[:, 8]),
        lateral,
        sign * lateral[:, None],
        np.abs(angular(post)),
        angular(post),
        angular(pre),
        np.abs(angular(pre)),
        angular(early),
        angular(late),
    ]
    frozen = np.c_[
        act["full"], center(np.c_[clear, sign, new, notes[:, :, :, 1].sum(2) / 4, notes[:, :, :, 3].sum(2) / 4, body])
    ]
    base = np.c_[frozen, center(past)]
    out = dict(
        control=base,
        update=np.c_[base, center(reaction)],
        prior=frozen,
        timing=np.c_[base, center(reaction), center(timing)],
        step=np.c_[base, center(reaction[:, ::2])],
        gun=np.c_[base, center(reaction[:, 1::2])],
        wrong=np.c_[base, center(reaction[peer])],
        other_turn=np.c_[base, center(cue_features(sign, post[peer]))],
        other_report=np.c_[base, center(cue_features(sign[peer], post))],
    )
    return rate, out


def predict(d, y, rate, actor):
    r, g, i = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for lst in folds.values():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
    # Shared events and assignment, conditional training sets only.
    labels = y["labels"]
    target = np.column_stack([u >= 0 for u in labels.values()]).astype(float)
    pooled = ridge(rate, target, r >= 0, b, folds, 48, True)
    for col, (task, who) in enumerate(labels.items()):
        shares = {k: {} for k in folds}
        onehot = who[g] == i
        unif = 1 / y["size"][g]
        train = who[g] >= 0
        for key, x in actor.items():
            if task != "clean" and key not in ("control", "update", "wrong", "timing"):
                continue
            fits = ridge(x, (onehot - unif)[:, None], train, b[g], folds, 45)
            for split, v in fits.items():
                z = (v[:, 0] + unif).clip(0.005, 1)
                shares[split][key] = z / np.bincount(g, z)[g]
        for split, lst in folds.items():
            mass = pooled[split][:, col].clip(0, 1)
            if task == "clean":
                mass = np.zeros(len(r))
                for tr, te in lst:
                    test = te[b]
                    mass[test] = logistic(rate, tr[b], y["wait"], test) * logistic(
                        rate, tr[b] & y["wait"], who >= 0, test
                    )
                if split == "strict":
                    for k in ["control", "update"]:
                        x = actor[k]
                        value = np.zeros(len(i))
                        for tr, te in lst:
                            fit = softmax(x, g, onehot, tr[b[g]] & train)
                            test = te[b[g]]
                            value[test] = x[test] @ fit
                        z = np.exp(value.clip(-20, 20))
                        shares[split]["soft_" + k] = z / np.bincount(g, z)[g]
            probs = {name: q * mass[g] for name, q in shares[split].items()}
            yield split, task, probs


def score(d, y, split, task, p, rows):
    g, r, i = y["group"], y["r"], y["slots"]
    who = y["labels"][task]
    event = who >= 0
    truth = who[g] == i
    losses = {}
    choices = {}
    for key, z in p.items():
        mat = np.full((len(r), 5), -1.0)
        mat[g, i % 5] = z
        mass = np.bincount(g, z)
        assert mass.max() <= 1.000001
        losses[key] = np.bincount(g, (z - truth) ** 2) + (mass - event) ** 2
        choices[key] = mat.argmax(1) + 5 * y["side"], mat.max(1)
    masks = {"all": r >= 0}
    if split == "strict":
        for col, name in enumerate(["step", "gun"]):
            masks[name] = np.bincount(g, y["sign"][:, col] != 0) > 0
            if task == "clean":
                masks["new_" + name] = np.bincount(g, y["new"][:, col] & y["unseen"]) > 0
    for scope, mask in masks.items():
        ci = bootstrap(d, r[mask])
        for key, (choice, value) in choices.items():
            ref = "soft_control" if key.startswith("soft") else "control"
            hit = choice == who
            rows.append(
                dict(
                    split=split,
                    test="forecast",
                    scope=scope,
                    task=task,
                    model=key,
                    ref=ref,
                    n=mask.sum(),
                    count=event[mask].sum(),
                    hits=hit[mask].sum(),
                    obs=hit[mask].mean(),
                    pred=value[mask].mean(),
                    loss=losses[key][mask].mean(),
                    **ci((losses[ref] - losses[key])[mask]),
                )
            )
        for ref in ["timing", "wrong", "other_turn", "other_report"]:
            if ref not in p:
                continue
            rows.append(
                dict(
                    split=split,
                    test="contrast",
                    scope=scope,
                    task=task,
                    model="update",
                    ref=ref,
                    n=mask.sum(),
                    **ci((losses[ref] - losses["update"])[mask]),
                )
            )
    if split != "strict":
        return
    for key in ["update", "control", "soft_update"]:
        if key not in p:
            continue
        choice, value = choices[key]
        role = choice == who
        leader = 2 * r + y["side"]
        cutoffs = dict(clean=[0.15, 0.25], survive=[0.12], follow=[0.06], answer=[0.04], any=[0.35])
        for cut in cutoffs[task]:
            ids = first(leader, y["tick"], value, value >= cut)
            if len(ids) < 10:
                continue
            hit = ids[role[ids]]
            helper = task in ("follow", "answer")
            time = y["delay"] if helper else y["shoot"]
            successful = (y["other_hit"] < 999) & (y["other_death"] == 999) if helper else y["hit_survived"]
            rows.append(
                dict(
                    split=split,
                    test="first",
                    scope="all",
                    task=task,
                    model=key,
                    cut=cut,
                    n=len(ids),
                    hits=len(hit),
                    false=len(ids) - len(hit),
                    early=(~y["wait"][ids]).sum(),
                    obs=role[ids].mean(),
                    pred=value[ids].mean(),
                    lead=np.median(time[hit]) / 64 if len(hit) else None,
                    global_lead=np.median(y["early"][hit]) / 64 if len(hit) else None,
                    won=y["win"][hit].sum(),
                    conversion=successful[hit].sum(),
                    shared=y["assist"][hit].sum(),
                    **bootstrap(d, r[ids])(role[ids] - value[ids]),
                )
            )
    if task == "clean":
        before = choices["control"][0]
        after, value = choices["update"]
        changed = before != after
        changed = changed & (value > 0) & (choices["control"][1] > 0)
        ids = first(leader, y["tick"], value, changed)
        rows.append(
            dict(
                split=split,
                test="switch",
                scope="all",
                task=task,
                model="update",
                ref="control",
                n=len(ids),
                hits=(after[ids] == who[ids]).sum(),
                count=(before[ids] == who[ids]).sum(),
                **bootstrap(d, r[ids])((after[ids] == who[ids]).astype(float) - (before[ids] == who[ids])),
            )
        )
        lookup = np.zeros((len(r), 10), int)
        lookup[g, i] = np.arange(len(i))
        actual = lookup[np.arange(len(r)), after]
        for col, channel in enumerate(("step", "gun")):
            lateral = y["sign"][actual, col] * y["post"][actual]
            toward = (value > 0) & (lateral >= 12) & (lateral <= 150) & y["unseen"][actual]
            for scope, mask in [("turned", toward), ("changed", toward & changed)]:
                ids = first(leader, y["tick"], value, mask)
                if len(ids) < 10:
                    continue
                good = after[ids] == who[ids]
                hit = ids[good]
                rows.append(
                    dict(
                        split=split,
                        test="alert_" + scope,
                        scope=channel,
                        task=task,
                        model="update",
                        n=len(ids),
                        hits=len(hit),
                        count=(before[ids] == who[ids]).sum(),
                        obs=good.mean(),
                        pred=value[ids].mean(),
                        lead=np.median(y["shoot"][hit]) / 64 if len(hit) else None,
                        conversion=y["hit_survived"][hit].sum(),
                        **bootstrap(d, r[ids])(good - value[ids]),
                    )
                )
                if scope != "turned":
                    continue
                for pool in (hit[y["hit_survived"][hit]], ids[~good]):
                    for q in pool[np.argsort(-value[pool])[:1]]:
                        z = actual[q]
                        m = d.iloc[r[q]]
                        print(
                            "example",
                            channel,
                            m["map"],
                            m["round"],
                            r[q],
                            y["tick"][q],
                            after[q] + 1,
                            value[q],
                            "turn",
                            lateral[q],
                            "pre",
                            y["sign"][z, col] * y["pre"][z],
                            "truth",
                            y["actor"][q] + 1,
                            y["early"][q],
                            y["shoot"][q],
                            y["hit"][q],
                            y["death"][q],
                            y["win"][q],
                        )


def clock32(d):
    old, raw = load()
    pieces = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as u:
            np.testing.assert_array_equal(f["ix"], u["ix"])
            pieces.append((f["ix"], f["x"][:, 3:12], u["remaining"]))
    order = np.concatenate([x[0] for x in pieces]).argsort()[old["idx"]]
    bank = np.concatenate([x[1] for x in pieces])[order]
    left = np.concatenate([x[2] for x in pieces])[order]
    np.testing.assert_array_equal(bank[:, 0], old["x"][:, 1])
    live = old["live"]
    n = np.maximum(live[:, :5].sum(1), live[:, 5:].sum(1))
    deaths = raw[raw[:, 5] == 1]
    lo, hi = np.searchsorted(deaths[:, 0], [old["r"], old["r"] + 1])
    unique = np.array(
        [
            ((deaths[u:v, 1] >= q) & (deaths[u:v, 1] <= q + 32)).sum() == 1
            for u, v, q in zip(lo, hi, old["tick"], strict=True)
        ]
    )
    keep = unique & (n >= 2) & (left > 32) & (live == (bank[:, 4, :, 5] > 0)).all(1)
    t = {k: old[k][keep] for k in ("r", "tick", "seconds", "i", "j", "live")}
    bank = bank[keep]
    t.update(tick=t["tick"] + 32, seconds=t["seconds"] + 0.5, age=np.full(keep.sum(), 32))
    frame = geometry(d, bank[:, 4:5], t["r"], t["seconds"][:, None])[:, 0]
    signals(t, raw, np.concatenate([bank[:, :4], bank[:, :5]], axis=1))
    a, i = np.where(t["live"])
    p = 2 * a + i // 5
    hist = bank[a, :5, i]
    bad = (
        (hist[:, :, 5] <= 0).any(1)
        | (norm(hist[:, :, :3]) < 1).any(1)
        | (norm(np.diff(hist[:, :, :3], axis=1)).max(1) > 100)
    )
    ok = (np.bincount(p, bad) == 0) & (np.bincount(p) >= 2)
    take = ok[p]
    a, i = a[take], i[take]
    _, g = np.unique(p[take], return_inverse=True)
    size = np.bincount(g)
    start = size.cumsum() - size
    peer = start[g] + (np.arange(len(g)) - start[g] + 1) % size[g]
    # The +64 pose enters only this outcome. A dead or unavailable
    # actor and a round ended before +64 cannot produce a credited turn.
    yaw = np.deg2rad(bank[a, :5, i, 3])
    delta = np.deg2rad(bank[a, 8, i, 3]) - yaw[:, 4]
    later = left[keep][a] >= 64
    end = bank[a, 8, i]
    valid = later & (end[:, 5] > 0) & (norm(end[:, :3]) > 1)
    turn = np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta)))
    new_side = np.sign(turn) * valid * (np.abs(turn) >= 12) * (np.abs(turn) <= 150)
    mid = bank[a, 6, i]
    ok16 = (left[keep][a] >= 48) & (mid[:, 5] > 0) & (norm(mid[:, :3]) > 1)
    diff = np.deg2rad(mid[:, 3]) - yaw[:, 4]
    short = np.rad2deg(np.arctan2(np.sin(diff), np.cos(diff)))
    short_side = np.sign(short) * ok16 * (np.abs(short) >= 12) * (np.abs(short) <= 150)
    x = bank[a, 4, i]
    prev = bank[a, 0, i]
    own = t["history"][a, i, :, :4]
    notes = t["notes"][a, i, :, :4]

    def cue(bits):
        flags = bits.any(2)
        return (flags[:, :, 1].astype(float) - flags[:, :, 3]) * (flags.sum(2) == 1)

    sign = cue(notes)
    fresh = (sign != 0) & ~notes[:, :, 2:].any((2, 3))
    enemies = np.arange(10)[None, :] // 5 != i[:, None] // 5
    screen = frame[a, i, :, 3].astype(bool) & enemies
    visible = screen.any(1)
    friend = ~enemies & t["live"][a] & (np.arange(10)[None, :] != i[:, None])
    vec = bank[a, 4, :, :2] - x[:, None, :2]
    dist = norm(vec)
    bearing = np.arctan2(vec[:, :, 1], vec[:, :, 0]) - yaw[:, 4, None]
    nearest = np.argmin(np.where(friend, dist, np.inf), axis=1)
    row = np.arange(len(i))
    near = np.sin(bearing[row, nearest])
    move = bank[a, 4, i, :2] - bank[a, 0, i, :2]
    theta = np.arctan2(move[:, 1], move[:, 0]) - yaw[:, 4]
    prior = np.rad2deg(np.arctan2(np.sin(yaw[:, 2] - yaw[:, 0]), np.cos(yaw[:, 2] - yaw[:, 0])))
    pre = np.sign(prior) * (np.abs(prior) >= 12) * (np.abs(prior) <= 150)
    dyaw = yaw[:, 1:] - yaw[:, :-1]
    heard = notes.any(-1)
    base = np.c_[
        np.ones(len(i)),
        size[g] / 5,
        i < 5,
        t["i"][a] == i,
        t["seconds"][a] / 90,
        x[:, 5] / 100,
        (prev[:, 5] - x[:, 5]) / 100,
        x[:, 7] / 5000,
        x[:, 8] > 0,
        x[:, 9:11],
        x[:, 14] > 0,
        own.any(2),
        np.sin(yaw[:, 4]),
        np.cos(yaw[:, 4]),
        np.sin(dyaw),
        np.cos(dyaw),
        near,
        np.cos(bearing[row, nearest]),
        dist[row, nearest] / 1000,
        visible,
        (np.sin(bearing) * friend * np.exp(-dist / 650)).sum(1),
        (np.sin(bearing) * screen).sum(1),
        norm(move) / 115,
        np.sin(theta) * norm(move) / 115,
        np.cos(theta) * norm(move) / 115,
        heard.reshape(len(i), -1),
        np.abs(sign),
        fresh,
    ]
    other = sign[peer]
    # Conditional on a single lateral report, magnitude and timing
    # already in control. Left versus right is the new information.
    forms = dict(
        control=base,
        actual=np.c_[base, sign],
        wrong=np.c_[base, other],
        stale=np.c_[base, cue(notes[:, :, 2:])],
        step=np.c_[base, sign[:, 0]],
        gun=np.c_[base, sign[:, 1]],
    )
    print("at32", len(a), "later missing/dead", (~valid).sum(), flush=True)
    return dict(
        a=a,
        r=t["r"][a],
        tick=t["tick"][a],
        i=i,
        side=new_side,
        short=short_side,
        prior=pre,
        sign=sign,
        fresh=fresh,
        near=near,
        visible=visible,
        fire=own[:, 1].any(1),
        isolated=notes.any(2).sum((1, 2)) == 1,
        valid=valid,
    ), forms


def behavior(d, rows):
    b, forms = clock32(d)
    r = b["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, g = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    target = np.c_[b["side"] < 0, b["side"] > 0].astype(float)
    truth = np.c_[target, 1 - target.sum(1)]
    losses = {}
    for name, x in forms.items():
        p = ridge(x, target, r >= 0, g, folds, 40, True)
        for split, v in p.items():
            z = v.clip(0, 1)
            z /= np.maximum(1, z.sum(1, keepdims=True))
            losses[split, name] = ((np.c_[z, 1 - z.sum(1)] - truth) ** 2).sum(1)
    for col, channel in enumerate(("step", "gun")):
        sign = b["sign"][:, col]
        pulse = sign != 0
        fresh = b["fresh"][:, col]
        quiet = ~b["visible"] & ~b["fire"]
        for scope, mask in dict(
            all=pulse,
            fresh=fresh,
            quiet=pulse & quiet,
            isolated=pulse & quiet & b["isolated"],
            new_quiet=fresh & quiet,
            opposite=pulse & quiet & (b["near"] * sign < -0.7),
        ).items():
            if mask.sum() < 20:
                continue
            ci = bootstrap(d, r[mask])
            z = sign[mask] * b["side"][mask]
            prior = sign[mask] * b["prior"][mask]
            rows.append(
                dict(
                    split="raw",
                    test="turn",
                    scope=scope,
                    task=channel,
                    n=mask.sum(),
                    hits=(z > 0).sum(),
                    count=(z < 0).sum(),
                    obs=(z > 0).mean(),
                    pred=(z < 0).mean(),
                    early=(prior > 0).sum(),
                    false=(prior < 0).sum(),
                    missing=(~b["valid"][mask]).sum(),
                    **ci(z),
                )
            )
            short = sign[mask] * b["short"][mask]
            rows.append(
                dict(
                    split="raw",
                    test="trend",
                    scope=scope,
                    task=channel,
                    n=mask.sum(),
                    hits=(short > 0).sum(),
                    count=(short < 0).sum(),
                    obs=short.mean(),
                    pred=prior.mean(),
                    **ci(short - prior),
                )
            )
            for split in folds:
                if split != "strict" and scope != "all":
                    continue
                for model, ref in [
                    ("actual", "control"),
                    ("actual", "wrong"),
                    ("actual", "stale"),
                    (channel, "control"),
                ]:
                    loss = losses[split, model]
                    rows.append(
                        dict(
                            split=split,
                            test="turn_forecast",
                            scope=scope,
                            task=channel,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            loss=loss[mask].mean(),
                            **ci((losses[split, ref] - loss)[mask]),
                        )
                    )


if __name__ == "__main__":
    d, t, bank, frames, y = dataset()
    outcomes(y)
    rate, actor = inputs(t, bank, frames, y)
    rows = []
    for split, task, p in predict(d, y, rate, actor):
        score(d, y, split, task, p, rows)
    behavior(d, rows)
    pd.DataFrame(rows).to_csv(OUT / "xenotimeview.csv", index=False, float_format="%.8f")
