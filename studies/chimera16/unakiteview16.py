"""Unakite. Where does a friendly forecast update get its value?

Development only. Forecast at one second after an equalizing opposing
gun kill. Require >=2 alive per side, single death at kill clock, no
later death through pause, stable roster and a continuing round. Reject
a perspective with broken friendly tracks. No filters on future contact,
remaining life or round length. All outcome clocks start at pause. Data
quality requires positive HP, nonzero position and no 8-tick jump over
100 units throughout the one-second friendly history.

Primary. For each team separately, forecast the friendly player dealing
or receiving the next unique opposing gun HP by five seconds, with
at least one second before any recorded gun discharge or opposing gun HP
(Clean). Compare Full minus Screen information for actor assignment
holding the pooled team rate fixed. Six-class summed Brier, including
none. Earlier events, ties and short rounds with no event remain negatives.
Contact drops the lead rule. Imminent requires HP strictly before one
second. Death names the friendly participant in a unique next death if
an opponent gun kill by five seconds. Wait is no gun discharge or opposing
gun HP before one second. Win is eventual victory for the friendly team.

Assumed shareable telemetry. Use only friendly positions, equipment,
health, movement, activity and estimates of current screens and acoustic
reports. No unseen opponent identity, aim or location enters features.
Static cover, field of view, smoke, scope and flash gate estimated
screens. Anonymous reports use player_sound steps within 1100 units and
gun weapon_fire events within 2000, interpolating positions at 8 Hz,
excluding self and masking reports in a channel with in-range friendly
emission in the same eight-tick bin. These proxies do not establish
audibility, attention, intent, team communication or causation.

Prior observes ticks +1 through +32 after the kill. State adds actions,
body, aim, resources and friendly geometry through +64. Screen refreshes
possible sight. Full adds reports during +33 through +64. Steps and Guns
restrict the new channel. Wrong cycles both new reports among teammates,
Role holds the killer fixed, Wrong_body or Wrong_view cycles those fresh
features instead. Stale repeats prior reports in place of new ones.
No_view omits current screen only. Prior's clock is frozen on this same
+64 risk set, not a prospective alert from +32.

Linear ridge fits on development training folds only. Pool means and
maxima for event probability, penalty 36 with constant unpenalized.
For Clean multiply predicted Wait by predicted contact given Wait.
Direct_rate estimates Clean directly. No_update_wait or No_update_late
omits the new reports only from that stage. Conditional actor shares
fit on training events only, centered within team, targeting deviation
from uniform, penalty 32, floor .005 before normalization. General_role
uses Contact assignment for Clean. Assignment comparisons keep Full
event rates unless prefixed both_ which changes rate and share.

Exploratory checks. Presence keeps one bit per new channel. Count adds
the number of eight-tick bins active. Nondirectional adds recency.
Swapped_count cycles count reports. Small and Compact reduce older and
newer pose and screen features, Compact adds the new counts. Rate clean
uses direct rate. Lead and lead_call refit direct rate and shares for
each required warning in ticks (64 Hz). Lead values in columns are
median time to first HP in seconds among hits. First calls use earliest
threshold per round and side. Switch uses first disagreement on actor.
Printed anonymous slots are one-based, zero if missing.

Strict holds out both teams, event and map. Teams allows map overlap.
Maps excludes map alone. Gains are Brier reductions versus ref, except
first and lead_call compare observed with predicted, switch compares
correct calls with ref. Intervals resample series at fixed predictions.
Secondary comparisons are exploratory and correlated.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from rubyview16 import outcomes
from salalbank16 import geometry
from sapphireview16 import signals
from zephyrview16 import gaze


def dataset():
    d = development()[0]
    old, raw = load()
    pieces = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as u:
            np.testing.assert_array_equal(f["ix"], u["ix"])
            pieces.append((f["ix"], f["x"][:, 3:12], u["remaining"]))
    order = np.concatenate([x[0] for x in pieces]).argsort()[old["idx"]]
    bank = np.concatenate([x[1] for x in pieces])[order]
    remaining = np.concatenate([x[2] for x in pieces])[order]
    np.testing.assert_array_equal(bank[:, 0], old["x"][:, 1])
    live = old["live"]
    n = live[:, :5].sum(1)
    deaths = raw[raw[:, 5] == 1]
    l, r = np.searchsorted(deaths[:, 0], [old["r"], old["r"] + 1])
    unique = np.array(
        [
            ((deaths[u:v, 1] >= q) & (deaths[u:v, 1] <= q + 64)).sum() == 1
            for u, v, q in zip(l, r, old["tick"], strict=True)
        ]
    )
    keep = unique & (n >= 2) & (n == live[:, 5:].sum(1)) & (remaining > 64) & (live == (bank[:, -1, :, 5] > 0)).all(1)
    t = {k: old[k][keep] for k in ("r", "tick", "seconds", "i", "j", "live")}
    bank = bank[keep]
    t.update(tick=t["tick"] + 64, seconds=t["seconds"] + 1, age=np.full(keep.sum(), 64))
    print("pauses", keep.sum(), flush=True)
    frames = geometry(d, bank[:, [4, 8]], t["r"], t["seconds"][:, None] + np.array([-0.5, 0]))
    signals(t, raw, bank)
    prior = dict(r=t["r"], tick=t["tick"] - 32, age=t["age"] - 32)
    signals(prior, raw, np.concatenate([bank[:, :4], bank[:, :5]], axis=1))
    # Only ages 0..31 in prior are used. Positions for these come from bank[:,0:5].
    t["earlier"] = prior["notes"][:, :, :, :4]
    np.testing.assert_array_equal(t["earlier"].any(-1), t["notes"][:, :, :, 4:].any(-1))
    outcomes(t, raw, d)
    a, i = np.where(t["live"])
    p = 2 * a + i // 5
    history = bank[a, :, i]
    bad = (
        (history[:, :, 5] <= 0).any(1)
        | (norm(history[:, :, :3]) < 1).any(1)
        | (norm(np.diff(history[:, :, :3], axis=1)).max(1) > 100)
    )
    ok = np.bincount(p, bad) == 0
    pick = ok[p]
    print("unusable friendly teams", (~ok).sum())
    h, group = np.unique(p[pick], return_inverse=True)
    side = h % 2
    pos = h // 2
    slots = i[pick]
    actor = np.where(t["actor"][pos] // 5 == side, t["actor"][pos], t["victim"][pos])
    death = np.where(t["drops"][pos] // 5 == side, t["drops"][pos], t["dead"][pos])
    assert np.all((actor >= 0) == (t["case"][pos] >= 1))
    wait = ~t["early_action"][pos]
    clean = t["clean"][pos]
    np.testing.assert_array_equal(clean, wait & (actor >= 0))
    victory = t["t_win"][pos] == (side == 0)
    y = dict(
        r=t["r"][pos],
        tick=t["tick"][pos],
        side=side,
        who=actor,
        lead=t["case"][pos],
        shot=t["any_shot"][pos],
        wait=wait,
        clean=clean,
        contact=actor >= 0,
        loss=(actor >= 0) & (t["victim"][pos] == actor),
        death=np.where(t["drops"][pos] >= 0, death, -1),
        win=victory,
        kill=t["i"][pos],
        size=np.bincount(group),
        slots=slots,
        group=group,
        pos=pos,
    )
    return d, t, bank, frames, y


def design(t, bank, frames, y):
    g = y["group"]
    sz = y["size"]
    i = y["slots"]
    a = y["pos"][g]
    n = np.arange(len(i))
    start = sz.cumsum() - sz
    hero = t["i"][a] == i
    swap = start[g] + (n + 1 - start[g]) % sz[g]
    role = np.where(hero, n, np.where(hero[swap], swap[swap], swap))
    assert np.all(hero == hero[role]) and np.array_equal(g, g[swap])
    ally = (np.arange(10) // 5 == i[:, None] // 5) & t["live"][a]
    peers = ally & (np.arange(10) != i[:, None])
    xyz = bank[a, :, i]

    def block(k):
        h = 4 * k
        v = xyz[:, h]
        u = xyz[:, h - 4]
        mid = xyz[:, h - 2]
        delta = v[:, :3] - u[:, :3]
        allypos = bank[a, h, :, :3] - v[:, None, :3]
        dist = norm(allypos)
        olddist = norm(bank[a, h - 4, :, :3] - u[:, None, :3])
        closest = np.where(peers, dist, np.inf).argmin(1)
        toward = (gaze(v) * delta).sum(1)
        allyview = (gaze(v)[:, None, :] * allypos).sum(2) / np.maximum(dist, 1)
        paired = (gaze(v) * gaze(bank[a, h, closest])).sum(1)
        base = frames[a, k - 1]
        screen = (base[n, i, :, 3] > 0) & ~ally
        seen = screen.any(1)
        arms = (v[:, 8] > 0) & (v[:, 9] == 0) & (v[:, 14] <= 0)
        vis = np.c_[seen, (screen.sum(1) > 1), (screen * base[n, i, :, 6]).max(1), seen & arms]
        shot = t["history"][a, i, :, 8 - h : 12 - h].any(2)
        state = np.c_[
            v[:, 5] / 100,
            v[:, 6] / 100,
            v[:, 7] / 5000,
            arms,
            v[:, 10] > 0,
            v[:, 14] > 0,
            (u[:, 5] - v[:, 5]) / 100,
            shot,
            norm(delta) / 115,
            toward / 115,
            (norm(v[:, :3] - mid[:, :3]) - norm(mid[:, :3] - u[:, :3])) / 60,
            (gaze(v) * gaze(u)).sum(1),
            dist[n, closest] / 1000,
            base[n, i, closest, 1],
            allyview[n, closest],
            paired,
            (olddist[n, closest] - dist[n, closest]) / 200,
        ]
        z = t["notes"][a, i, :, :4] if k == 2 else t["earlier"][a, i]

        def cue(c):
            b = z[:, c]
            return np.c_[
                b.any((1, 2)), b.any(2).sum(1) / 4, b[:, :2].any((1, 2)), b[:, :, 0].any(1), b[:, :, 1:].any((1, 2))
            ]

        return state, vis, cue(0), cue(1)

    state0, view0, step0, gun0 = block(1)
    state, view, step, gun = block(2)
    before = np.c_[hero, state0, view0, step0, gun0]
    refresh = np.c_[before, state]
    screen = np.c_[refresh, view]
    both = np.c_[step, gun]
    complete = np.c_[screen, both]
    quiet = ~(gun[:, 0].astype(bool) | state[:, 8].astype(bool))
    y.update(
        quiet=~np.logical_or.reduceat(~quiet, start),
        unseen=~np.logical_or.reduceat(view[:, 0].astype(bool), start),
        recent=np.logical_or.reduceat(step[:, 0].astype(bool), start),
        gun=np.logical_or.reduceat(gun[:, 0].astype(bool), start),
    )
    y["signals"] = np.zeros((len(sz), 10, 4), bool)
    y["signals"][g, i] = np.c_[step[:, 0], gun[:, 0], view[:, 0], state[:, 8]]

    def pool(x):
        return np.add.reduceat(x.astype(float), start, axis=0) / sz[:, None]

    def center(x):
        return x - pool(x)[g]

    def total(x):
        return np.c_[
            np.ones(len(sz)),
            sz / 4,
            y["side"],
            t["seconds"][y["pos"]] / 90,
            bank[y["pos"], 4, i[start], 13],
            y["kill"] // 5 == y["side"],
            pool(x),
            np.maximum.reduceat(x, start, axis=0),
        ]

    rate = dict(
        prior=total(before),
        state=total(refresh),
        screen=total(screen),
        full=total(complete),
        steps=total(np.c_[screen, step]),
        guns=total(np.c_[screen, gun]),
    )
    actor = dict(
        prior=before,
        state=refresh,
        screen=screen,
        full=complete,
        steps=np.c_[screen, step],
        guns=np.c_[screen, gun],
        stale=np.c_[screen, step0, gun0],
        wrong=np.c_[screen, both[swap]],
        role=np.c_[screen, both[role]],
        wrong_view=np.c_[refresh, view[swap], both],
        wrong_body=np.c_[before, state[swap], view, both],
        no_view=np.c_[refresh, both],
    )
    # Lower-variance opportunistic controls after initial fit. Counts
    # remove all direction and within-update timing, present uses one bit.
    presence = np.c_[step[:, 0], gun[:, 0]]
    activity = np.c_[step[:, :2], gun[:, :2]]
    swapped = activity[swap]
    alternate = np.c_[step0[:, :2], gun0[:, :2]]
    # Compact poses and sparse reports at each landmark.
    columns = [0, 2, 3, 5, 6, 7, 8, 9, 10, 13, 14]
    old = np.c_[hero, state0[:, columns], view0[:, 0], alternate]
    body = np.c_[old, state[:, columns], view[:, 0]]
    compact = np.c_[body, activity]
    for key, x in dict(
        count=np.c_[screen, activity],
        presence=np.c_[screen, presence],
        nondirectional=np.c_[screen, step[:, :3], gun[:, :3]],
        compact=compact,
        small=body,
        swapped_count=np.c_[screen, swapped],
    ).items():
        actor[key] = x
        if key != "swapped_count":
            rate[key] = total(x)
    return rate, {k: center(z) for k, z in actor.items()}


def fit(x, train, test, target, c, intercept):
    z = x[train]
    reg = np.eye(z.shape[1]) * c
    if intercept:
        reg[0, 0] = 0
    return x[test] @ np.linalg.solve(z.T @ z + reg, z.T @ target[train])


def forecast(d, y, rate, actor, split):
    r, g, i = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    if split == "maps":
        arena = d["map"].to_numpy()[r[index]]
        folds = [(arena != m, arena == m) for m in np.unique(arena)]
    else:
        folds = list(partners(d, r[index], 0, "both", split == "strict"))
    np.testing.assert_array_equal(sum(te.astype(int) for _, te in folds), np.ones(len(index)))
    imminent = (y["lead"] > 0) & (y["lead"] < 64)
    target = np.c_[y["wait"], y["clean"], y["contact"], y["death"] >= 0, y["win"], imminent].astype(float)
    weights = {k: np.zeros((len(i), 4)) for k in actor}
    freq = {k: np.zeros((len(r), 7)) for k in rate}
    base = 1 / y["size"][g]
    for train, test in folds:
        tr, te = train[b], test[b]
        for k, x in rate.items():
            freq[k][te, :6] = fit(x, tr, te, target, 36, True)
            freq[k][te, 6] = fit(x, tr & y["wait"], te, y["clean"], 36, True)
        for dim, label in enumerate((y["clean"], y["contact"], y["death"] >= 0, imminent)):
            mask = (tr & label)[g]
            truth = (i == (y["death"] if dim == 2 else y["who"])[g]) - base
            for k, x in actor.items():
                weights[k][te[g], dim] = fit(x, mask, te[g], truth, 32, False)
    shares = {}
    for key, v in weights.items():
        raw = (v + base[:, None]).clip(0.005, 1)
        mat = np.zeros((len(r), 5, 4))
        mat[g, i % 5] = raw
        shares[key] = mat / mat.sum(1, keepdims=True)
    return {k: p.clip(0, 1) for k, p in freq.items()}, shares


def score(d, y, split, rates, shares, rows):
    r = y["r"]
    all_rows = r >= 0
    groups = dict(all=all_rows)
    if split == "strict":
        groups.update(
            quiet=y["quiet"],
            quiet_no_view=y["quiet"] & y["unseen"],
            gun=y["gun"],
            steps=y["recent"] & y["quiet"],
            large=y["size"] >= 3,
            killer_side=(y["kill"] // 5 == y["side"]),
            loss_side=(y["kill"] // 5 != y["side"]),
        )
    for scope, mask in groups.items():
        ci = bootstrap(d, r[mask])
        for name, truth, col in [
            ("wait", y["wait"], 0),
            ("clean", y["clean"], 1),
            ("contact", y["contact"], 2),
            ("death", y["death"] >= 0, 3),
            ("win", y["win"], 4),
        ]:
            if scope != "all" and name not in ["wait", "clean"]:
                continue
            for model, z in rates.items():
                if model in ["small", "compact", "nondirectional", "presence", "count"] and (
                    scope != "all" or name not in ["wait", "clean"]
                ):
                    continue
                ref = dict(
                    full="screen",
                    state="prior",
                    screen="state",
                    steps="screen",
                    guns="screen",
                    compact="small",
                    count="screen",
                    presence="screen",
                    nondirectional="screen",
                ).get(model, "prior")
                loss = (z[:, col] - truth) ** 2
                delta = (rates[ref][:, col] - truth) ** 2 - loss
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="rate",
                        task=name,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        count=truth[mask].sum(),
                        obs=truth[mask].mean(),
                        pred=z[mask, col].mean(),
                        brier=loss[mask].mean(),
                        **ci(delta[mask]),
                    )
                )
    for name, truth, who, dim in [
        ("clean", y["clean"], y["who"], 0),
        ("contact", y["contact"], y["who"], 1),
        ("death", y["death"] >= 0, y["death"], 2),
        ("imminent", (y["lead"] > 0) & (y["lead"] < 64), y["who"], 3),
    ]:
        target = np.eye(6)[np.where(truth, who % 5, 5)]

        def outcome(k, conditional=True, dim=dim):
            z = rates[k]
            if dim == 0 and conditional:
                return z[:, 0] * z[:, 6]
            return z[:, dim + 1 if dim < 3 else 5]

        models = {k: (outcome("full"), v[:, :, dim]) for k, v in shares.items()}
        models.update(
            {
                "both_" + k: (outcome(k), shares[k][:, :, dim])
                for k in (
                    "prior",
                    "state",
                    "screen",
                    "steps",
                    "guns",
                    "count",
                    "presence",
                    "nondirectional",
                    "compact",
                    "small",
                )
            }
        )
        models["uniform"] = outcome("full"), np.ones_like(shares["full"][:, :, dim]) / y["size"][:, None]
        alive = np.zeros((len(r), 5), bool)
        alive[y["group"], y["slots"] % 5] = True
        if dim == 0:
            models["direct_rate"] = outcome("full", False), shares["full"][:, :, 0]
            models["general_role"] = outcome("full"), shares["full"][:, :, 1]
            models["no_update_wait"] = rates["screen"][:, 0] * rates["full"][:, 6], shares["full"][:, :, 0]
            models["no_update_late"] = rates["full"][:, 0] * rates["screen"][:, 6], shares["full"][:, :, 0]
        probs = {k: np.c_[z[:, None] * v * alive, 1 - z] for k, (z, v) in models.items()}
        for p in probs.values():
            np.testing.assert_allclose(p.sum(1), 1)
        losses = {k: ((p - target) ** 2).sum(1) for k, p in probs.items()}
        for scope, mask in groups.items():
            if scope != "all" and dim != 0:
                continue
            ci = bootstrap(d, r[mask])
            for model, p in probs.items():
                if split != "strict" and model not in (
                    "full",
                    "screen",
                    "both_screen",
                    "count",
                    "both_count",
                    "both_prior",
                    "both_state",
                ):
                    continue
                ref = dict(
                    prior="uniform",
                    state="prior",
                    screen="state",
                    both_prior="uniform",
                    both_state="both_prior",
                    both_screen="both_state",
                    both_steps="both_screen",
                    both_guns="both_screen",
                    both_compact="both_small",
                    both_count="both_screen",
                    both_presence="both_screen",
                    both_nondirectional="both_screen",
                    uniform="uniform",
                ).get(model, "screen")
                if scope != "all" and model not in ("full", "both_screen", "steps", "guns", "screen", "general_role"):
                    continue
                chosen = p[:, :5].argmax(1)
                hit = (chosen == who % 5) & truth
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="assignment",
                        task=name,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        count=truth[mask].sum(),
                        hits=hit[mask].sum(),
                        pred=p[mask, :5].max(1).mean(),
                        obs=hit[mask].mean(),
                        brier=losses[model][mask].mean(),
                        **ci((losses[ref] - losses[model])[mask]),
                    )
                )
            for ref in [
                "both_screen",
                "both_prior",
                "wrong",
                "role",
                "stale",
                "wrong_view",
                "wrong_body",
                "no_view",
                "count",
                "presence",
                "nondirectional",
                "both_count",
                "both_compact",
                "general_role",
                "direct_rate",
                "no_update_wait",
                "no_update_late",
            ]:
                if split != "strict" and ref not in ["both_screen", "wrong", "no_view", "both_prior"]:
                    continue
                if ref not in models or (scope != "all" and ref not in ["both_screen", "wrong", "stale"]):
                    continue
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="contrast",
                        task=name,
                        model="full",
                        ref=ref,
                        n=mask.sum(),
                        **ci((losses[ref] - losses["full"])[mask]),
                    )
                )
        if dim == 0:
            for ref in ["screen", "swapped_count", "stale", "wrong", "presence"]:
                rows.append(
                    dict(
                        split=split,
                        scope="all",
                        test="count_control",
                        task=name,
                        model="count",
                        ref=ref,
                        n=len(r),
                        **bootstrap(d, r)(losses[ref] - losses["count"]),
                    )
                )
        if dim == 3:
            for model in ["both_screen", "full"]:
                v = probs[model][:, :5]
                value = v.max(1)
                correct = (v.argmax(1) + 5 * y["side"] == who) & truth
                for cut in [0.3, 0.5]:
                    ids = first(2 * r + y["side"], y["tick"], value, value >= cut)
                    if len(ids) < 10:
                        continue
                    hit = ids[correct[ids]]
                    rows.append(
                        dict(
                            split=split,
                            scope="all",
                            test="first",
                            task=name,
                            model=model,
                            n=len(ids),
                            hits=len(hit),
                            cut=cut,
                            lead=np.median(y["lead"][hit]) / 64 if len(hit) else None,
                            false=len(ids) - len(hit),
                            hurt=y["loss"][hit].sum(),
                            won=y["win"][hit].sum(),
                            obs=correct[ids].mean(),
                            pred=value[ids].mean(),
                            **bootstrap(d, r[ids])(correct[ids] - value[ids]),
                        )
                    )
        if dim != 0:
            continue
        for model in ["both_prior", "both_screen", "screen", "full", "general_role", "both_compact", "both_count"]:
            p = probs[model][:, :5]
            chosen = p.argmax(1) + 5 * y["side"]
            value = p.max(1)
            correct = (chosen == who) & truth
            for cut in [0.10, 0.15, 0.20]:
                ids = first(2 * r + y["side"], y["tick"], value, value >= cut)
                if len(ids) < 5:
                    continue
                hit = ids[correct[ids]]
                rows.append(
                    dict(
                        split=split,
                        test="first",
                        task=name,
                        model=model,
                        scope="all",
                        cut=cut,
                        n=len(ids),
                        possible=len(np.unique(2 * r + y["side"])),
                        hits=len(hit),
                        false=len(ids) - len(hit),
                        early=(~y["wait"][ids]).sum(),
                        lead=np.median(y["lead"][hit]) / 64 if len(hit) else None,
                        pred=value[ids].mean(),
                        obs=correct[ids].mean(),
                        hurt=y["loss"][hit].sum(),
                        won=y["win"][hit].sum(),
                        **bootstrap(d, r[ids])(correct[ids] - value[ids]),
                    )
                )
                if model == "full" and cut == 0.15 and split == "strict":
                    changed = chosen != probs["both_screen"][:, :5].argmax(1) + 5 * y["side"]
                    for subset in (hit[changed[hit]], ids[~correct[ids] & changed[ids]], hit):
                        for j in subset[np.argsort(-value[subset])[:2]]:
                            m = d.iloc[r[j]]
                            print(
                                "example",
                                m["map"],
                                m["round"],
                                r[j],
                                y["tick"][j],
                                chosen[j] + 1,
                                value[j],
                                "before",
                                probs["both_screen"][j, :5].argmax() + 5 * y["side"][j] + 1,
                                "chosen step gun view fire",
                                y["signals"][j, chosen[j]],
                                "who,shot,hp,took,win",
                                who[j] + 1,
                                y["shot"][j],
                                y["lead"][j],
                                y["loss"][j],
                                y["win"][j],
                            )
        for ref in ["screen", "prior", "wrong", "wrong_view", "wrong_body", "stale"]:
            prev = models[ref][1].argmax(1)
            now = models["full"][1].argmax(1)
            ids = first(2 * r + y["side"], y["tick"], probs["full"][:, :5].max(1), now != prev)
            if len(ids) < 5:
                continue
            before = (prev == who % 5) & truth
            after = (now == who % 5) & truth
            rows.append(
                dict(
                    split=split,
                    scope="all",
                    test="switch",
                    task=name,
                    model="full",
                    ref=ref,
                    n=len(ids),
                    count=truth[ids].sum(),
                    hits=after[ids].sum(),
                    old_hits=before[ids].sum(),
                    **bootstrap(d, r[ids])(after[ids].astype(float) - before[ids]),
                )
            )


def curve(d, y, rate, actor, rows):
    # Secondary lead curve. Use direct event rate at each required lead,
    # including zero. Every row is kept and early shots count as misses.
    r, g, i = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    folds = list(partners(d, r[index], 0, "both", True))
    ticks = np.array([0, 8, 16, 32, 48, 64])
    eligible = np.minimum(y["lead"], y["shot"])[:, None] >= ticks
    np.testing.assert_array_equal(eligible[:, 0], y["contact"])
    np.testing.assert_array_equal(eligible[:, -1], y["clean"])
    ci = bootstrap(d, r)
    base = 1 / y["size"][g]
    adjustment = (i == y["who"][g]) - base
    for key in ["full", "screen", "count", "compact"]:
        m = rate[key]
        x = actor[key]
        f = np.zeros_like(eligible, dtype=float)
        w = np.zeros((len(g), len(ticks)))
        for train, test in folds:
            tr, te = train[b], test[b]
            f[te] = fit(m, tr, te, eligible, 36, True)
            for dim, label in enumerate(eligible.T):
                w[te[g], dim] = fit(x, (tr & label)[g], te[g], adjustment, 32, False)
        mass = f.clip(0, 1)
        shares = np.zeros((len(r), 5, len(ticks)))
        shares[g, i % 5] = (base[:, None] + w).clip(0.005, 1)
        scores = mass[:, None] * shares / shares.sum(1, keepdims=True)
        target = np.zeros_like(scores)
        idx = np.arange(len(r))
        target[idx, y["who"] % 5] = eligible
        loss = ((scores - target) ** 2).sum(1) + (mass - eligible) ** 2
        if key == "full":
            reference = loss
        for dim, cutoff in enumerate(ticks):
            label = eligible[:, dim]
            z = scores[:, :, dim]
            pick = z.argmax(1) + 5 * y["side"]
            value = z.max(1)
            ok = (pick == y["who"]) & label
            rows.append(
                dict(
                    split="strict",
                    scope="all",
                    test="lead",
                    task=str(cutoff),
                    model=key,
                    ref="full",
                    n=len(r),
                    count=label.sum(),
                    hits=ok.sum(),
                    obs=ok.mean(),
                    pred=value.mean(),
                    brier=loss[:, dim].mean(),
                    **ci(reference[:, dim] - loss[:, dim]),
                )
            )
            for cut in [0.15, 0.25]:
                ids = first(2 * r + y["side"], y["tick"], value, value >= cut)
                if len(ids) < 10:
                    continue
                h = ids[ok[ids]]
                rows.append(
                    dict(
                        split="strict",
                        scope="all",
                        test="lead_call",
                        task=str(cutoff),
                        model=key,
                        n=len(ids),
                        cut=cut,
                        hits=len(h),
                        false=len(ids) - len(h),
                        obs=ok[ids].mean(),
                        pred=value[ids].mean(),
                        lead=np.median(y["lead"][h]) / 64 if len(h) else None,
                        early=(
                            np.minimum(y["shot"][ids], np.where(y["lead"][ids] > 0, y["lead"][ids], 999)) < cutoff
                        ).sum(),
                        **bootstrap(d, r[ids])(ok[ids] - value[ids]),
                    )
                )


if __name__ == "__main__":
    d, t, bank, frames, y = dataset()
    rate, actor = design(t, bank, frames, y)
    print("quiet, unseen, recent steps", y["quiet"].sum(), y["unseen"].sum(), y["recent"].sum())
    rows = []
    for split in ["strict", "teams", "maps"]:
        hz, prob = forecast(d, y, rate, actor, split)
        score(d, y, split, hz, prob, rows)
    curve(d, y, rate, actor, rows)
    pd.DataFrame(rows).to_csv(OUT / "unakiteview.csv", index=False, float_format="%.8f")
