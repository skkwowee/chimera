"""Monazite. Did a quiet player's turn point toward an actual next fight?

Active Dahlia development gun kills. Freeze at +32 ticks after the kill.
Remove tied clocks among qualifying kills. Eligible players on either side (except the killer) have no own gunshot
or cross-side gun HP exchange in ticks 1..32, are still living with a
living enemy, a living ally and have no estimated personal enemy screen at the kill
and update. No survivor filter after update. Count overlapping clocks.

Estimate early (ticks 1..16) and late (17..32) left/right/front/back
sectors relative to kill-time yaw. Step and firearm report radii 1100/2000
units with positions interpolated from 8Hz frames. Exclude self and drop
125ms bins where an audible ally made that sound type. No actual acoustic
rendering or perception evidence. Only own observations, friendly
telemetry and public kill context are predictors. Source identity and
opponent locations outside possible cues never enter predictors.

Primary forecast at update: first unambiguous exchange over next 96 ticks,
quadrant of other player relative to kill-time yaw, or none. Event bearing
uses positions at last 8Hz frame strictly before the hit. No exchange,
cross-player ties, ambiguous and round end default to none. Compare motion
and sound counts versus adding bearings. Lead requires >=64 ticks until
first HP, earlier outcomes remain negatives. Separate incoming vs outgoing. Current uses updated compass at forecast.
Change uses agreement of the early report with the new non-front
heading. Held retains the front interaction and both main effects.
Stale uses pre-kill turns, midturn uses turns up to tick 16.
Raw and ordered rows give observed frequencies. Raw same_emitter allows
reports from the entire 32-tick window, ordered uses early only. Calls
take the first threshold crossing per round (highest score breaks ties).
Rotated names a non-front sector relative to the kill-time heading, not
necessarily behind a player at update. No_shot requires at least 1s
until either the helper's gunfire or their first exchange.

The base Count comparison includes all movement and unsigned sound activity.
Align adds personal report x turn interaction to Combine (same orientation,
same personal bearings but additive). Wrong listener uses closest ally's
own compass. Early and late alignment controls use only half the interval
for interactions, retaining all main effects. Positive gain lowers Brier
except calibration where observed minus predicted. Paired 95% series
bootstrap intervals are conditional on fits. Held Strict excludes both
teams, event and map. Team allows shared maps, Map excludes only map.

"""

import numpy as np
import pandas as pd
from allaniteview16 import sector, tracks
from bastnasiteview16 import wrap
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import geometry
from varisciteview16 import ridge


def sample():
    t, ev = load()
    d = development()[0]
    r = t["r"]
    x = tracks(t)
    at = x[:, 7]
    later = geometry(d, x[:, 7:8], r, t["seconds"][:, None] + 0.5)[:, 0]
    interim = np.zeros_like(at[:, :, 5], bool)
    for idx in [4, 5, 6]:
        tmp = geometry(d, x[:, idx : idx + 1], r, t["seconds"][:, None] + (idx - 3) / 8)[:, 0, :, :, 3] > 0
        interim |= (tmp & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)).any(2)
    live = at[:, :, 5] > 0
    slots = np.arange(10)
    enemy = slots[:, None] // 5 != slots // 5
    visible = ((later[:, :, :, 3] > 0) | (t["geom"][:, 1, :, :, 3] > 0)) & enemy
    okay = live & ~visible.any(2) & (slots != t["i"][:, None]) & (live @ enemy)
    # Exclude multi-kill clocks with no unique public side cue.
    _, idx, counts = np.unique(np.c_[r, t["tick"]], axis=0, return_inverse=True, return_counts=True)
    okay[counts[idx] > 1] = False
    count = len(r)
    report = np.zeros((count, 10, 2, 4, 4), bool)
    early_source = np.zeros((count, 10, 10, 4), bool)
    emitter = np.zeros((count, 10, 10, 4), bool)
    delay, fire, who, sector_hit, role = np.full((5, count, 10), -1)
    current = np.full((count, 10), -1)
    death = np.zeros((count, 10), bool)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for j in np.flatnonzero(okay.any(1)):
        _, tick, s, v, gun, kind, dmg = ev[lo[j] : hi[j]].T
        delta = tick - t["tick"][j]
        hp = (kind == 0) & (s >= 0) & (v >= 0) & (gun == 1) & (dmg > 0) & (s // 5 != v // 5)
        shot = (kind == 2) & (gun == 1) & (s >= 0)
        prior = (delta > 0) & (delta <= 32)
        okay[j, s[prior & (hp | shot)]] = False
        okay[j, v[prior & hp]] = False
        active = prior & (shot | ((kind == 3) & (s >= 0)))
        if active.any():
            dt = delta[active]
            emit = s[active]
            typ = shot[active].astype(int)
            bins = (dt - 1) // 8
            u = 3 + dt // 8
            ratio = ((dt % 8) / 8)[:, None, None]
            pos = x[j, u, :, :3] * (1 - ratio) + x[j, np.minimum(u + 1, 7), :, :3] * ratio
            vec = pos[np.arange(len(dt)), emit, None] - pos
            near = (norm(vec) <= np.where(typ, 2000, 1100)[:, None]) & (emit[:, None] != slots)
            key = (typ * 4 + bins)[:, None] * 10 + slots
            mask = np.bincount(key[near & ~enemy[emit]], minlength=80) > 0
            a, b = np.nonzero(near & ~mask[key] & live[j])
            q = sector(vec[a, b], x[j, 3, b, 3])
            report[j, b, typ[a], bins[a], q] = True
            emitter[j, b, emit[a], q] = True
            old = dt[a] <= 16
            early_source[j, b[old], emit[a[old]], q[old]] = True

        future = (delta > 32) & (delta <= 128)
        death[j, v[future & (kind == 1) & (v >= 0)]] = True
        for i in np.flatnonzero(okay[j]):
            fire[j, i] = delta[future & shot & (s == i)].min(initial=999) - 32
            hit = future & hp & ((s == i) | (v == i))
            lag = delta[hit].min(initial=999)
            if lag == 999:
                continue
            delay[j, i] = lag - 32
            q = hit & (delta == lag)
            if (s[q] == i).any() and (v[q] == i).any():
                continue
            rival = np.unique(np.where(s[q] == i, v[q], s[q]))
            if len(rival) != 1:
                continue
            who[j, i] = k = rival[0]
            p = x[j, 3 + (lag - 1) // 8]
            if p[k, 5] > 0 and p[i, 5] > 0:
                sector_hit[j, i] = sector(p[k, :2] - p[i, :2], x[j, 3, i, 3])
                current[j, i] = sector(p[k, :2] - p[i, :2], x[j, 7, i, 3])
                role[j, i] = int((s[q] == i).any())
    okay &= live @ (~enemy).astype(int) >= 2
    w, i = np.where(okay)
    ally = (~enemy[i]) & live[w] & (slots != i[:, None])
    dist = norm(at[w, :, :3] - at[w, i, None, :3])
    peer = np.where(ally.any(1), np.where(ally, dist, 9999).argmin(1), i)
    context = dict(
        r=r[w],
        i=i,
        tick=t["tick"][w] + 32,
        seconds=t["seconds"][w] + 0.5,
        own=x[w[:, None], [1, 3, 5, 7], i[:, None]],
        friend=x[w[:, None], [1, 3, 5, 7], peer[:, None]],
        peer=peer,
        dist=dist,
        ally=ally,
        live=live[w],
        same=i // 5 == t["i"][w] // 5,
        interim=interim[w, i],
        own_signal=report[w, i],
        wrong=report[w, peer],
        team_screen=((later[w, :, :, 3] > 0) & ally[:, :, None] & enemy[i, None, :]).any((1, 2)),
    )
    truth = dict(
        current=current[w, i],
        source=emitter[w, i],
        early_source=early_source[w, i],
        lag=delay[w, i],
        who=who[w, i],
        role=role[w, i],
        side=sector_hit[w, i],
        fire=fire[w, i],
        death=death[w, i],
        win=(i < 5) == d.win.to_numpy()[r[w]],
    )
    print(len(w), "ambiguous", ((truth["lag"] > 0) & (truth["side"] < 0)).sum(), flush=True)
    return d, context, truth


def features(t):
    i = t["i"]
    n = len(i)
    own = t["own"]
    peer = t["friend"]
    base = own[:, 1]
    now = own[:, -1]
    yaw = np.deg2rad(base[:, 3])

    def movement(old, new):
        v = new[:, :3] - old[:, :3]
        a = np.radians(new[:, 3] - old[:, 3])
        return np.c_[
            np.sin(a),
            np.cos(a),
            abs(np.sin(a)),
            norm(v) / 100,
            (np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1]) / 100,
            (np.cos(yaw) * v[:, 1] - np.sin(yaw) * v[:, 0]) / 100,
            v[:, 2] / 100,
        ]

    friend = peer[:, 3]
    delta = friend[:, :3] - now[:, :3]
    rel = np.radians(friend[:, 3] - base[:, 3])
    team = np.c_[
        np.ones(n),
        i < 5,
        t["same"],
        t["seconds"] / 90,
        t["live"].sum(1),
        t["ally"].sum(1),
        t["team_screen"],
        (np.exp(-t["dist"] / 600) * t["ally"]).sum(1),
        np.eye(4)[sector(delta, base[:, 3])],
        norm(delta) / 1000,
        np.sin(rel),
        np.cos(rel),
        now[:, 5] / 100,
        now[:, 6] / 100,
        now[:, 7] / 5000,
        now[:, 8].clip(0, 30) / 30,
        now[:, 8] <= 0,
        now[:, 9:12],
        now[:, 14] > 0,
        base[:, 14] > 0,
        base[:, 4] / 90,
        friend[:, 5] / 100,
        friend[:, 8] > 0,
        movement(own[:, 0], base),
        movement(peer[:, 1], friend),
    ]
    # No-motion ablation removes explicit listener changes. Friendly
    # proximity and role variables still reflect the update.
    delta = np.c_[movement(base, own[:, 2]), movement(own[:, 2], now), movement(base, now)]

    reports = t["own_signal"]

    def direction(q):
        return np.c_[q[:, :, :2].any(2).reshape(n, -1), q[:, :, 2:].any(2).reshape(n, -1)]

    def activity(q):
        return np.c_[q.sum(3).reshape(n, -1), q.any(2).sum(2)]

    common = np.c_[team, activity(reports)]
    motion = np.c_[common, delta]
    real = direction(reports)
    turn = wrap(now[:, 3] - base[:, 3])
    t["turn"] = turn
    # Signed agreement with personal sound sector at changed yaw.
    q = sector(np.c_[np.cos(np.radians(turn)), np.sin(np.radians(turn))], 0)
    aligns = np.eye(4)[q]
    targeted = np.c_[real, aligns, aligns * reports.any((1, 2))]

    # Did the player actually shift into the reported sector, or was
    # the signal already ahead? Keep all alignment main effects fixed.
    def changes(angle, signal):
        idx = sector(np.c_[np.cos(np.radians(angle)), np.sin(np.radians(angle))], 0)
        return np.eye(4)[idx, 1:] * signal[:, 1:]

    before = wrap(base[:, 3] - own[:, 0, 3])
    mid = wrap(own[:, 2, 3] - base[:, 3])
    left = reports[:, :, :2].any((1, 2))
    final = np.c_[motion, real, aligns, aligns[:, 0] * reports[:, :, :, 0].any((1, 2))]
    return dict(
        held=final,
        change=np.c_[final, changes(turn, left)],
        stale=np.c_[final, changes(before, left)],
        midturn=np.c_[final, changes(mid, left)],
        latechange=np.c_[final, changes(turn, reports[:, :, 2:].any((1, 2)))],
        heading=np.c_[motion, aligns],
        combine=np.c_[motion, real, aligns],
        placebo=np.c_[motion, real, aligns, aligns * t["wrong"].any((1, 2))],
        early_align=np.c_[motion, real, aligns, aligns * reports[:, :, :2].any((1, 2))],
        late_align=np.c_[motion, real, aligns, aligns * reports[:, :, 2:].any((1, 2))],
        state=np.c_[team, delta],
        counts=motion,
        raw=common,
        sound=np.c_[common, real],
        full=np.c_[motion, real],
        align=np.c_[motion, targeted],
        wrong=np.c_[motion, direction(t["wrong"])],
        step=np.c_[motion, direction(reports[:, :1])],
        gun=np.c_[motion, direction(reports[:, 1:])],
        early=np.c_[motion, reports[:, :, :2].any(2).reshape(n, -1)],
        late=np.c_[motion, reports[:, :, 2:].any(2).reshape(n, -1)],
    )


def outcomes(y):
    label = np.eye(5)[y["side"]][:, :4]
    return dict(
        any=label,
        current=np.eye(5)[y["current"]][:, :4],
        lead=label * (y["lag"] >= 64)[:, None],
        outgoing=label * (y["role"] == 1)[:, None],
        incoming=label * (y["role"] == 0)[:, None],
    )


def fit(d, t, x, q, y):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(test.astype(int) for _, test in sets) == 1).all()
    out = {split: {} for split in folds}
    binary = np.c_[y["side"] >= 0, y["death"], y["win"]]
    for key, features in x.items():
        scores = ridge(features, np.c_[np.column_stack(list(q.values())), binary], r >= 0, b, folds, 90, True)
        for split, s in scores.items():
            raw = s[:, :-3].reshape(len(r), len(q), 4).clip(0, 1)
            out[split][key] = (raw / raw.sum(2, keepdims=True).clip(min=1), s[:, -3:].clip(0, 1))
    return out


def compare(d, t, y, q, pred, rows):
    r = t["r"]
    activity = t["own_signal"]
    early = activity[:, :, :2].any((1, 2))
    direction = np.sign(t["turn"])
    valid = (abs(t["turn"]) >= 12) & (abs(t["turn"]) <= 150)
    lateral = early[:, 1].astype(int) - early[:, 3]
    scopes = dict(
        all=r >= 0,
        team_quiet=~t["team_screen"],
        no_view=~t["interim"],
        lost=~t["same"],
        gained=t["same"],
        turn=valid,
        lateral=lateral != 0,
        toward=valid & (direction * lateral > 0),
        away=valid & (direction * lateral < 0),
    )
    for split, p in pred.items():
        for name, use in scopes.items():
            if split != "strict" and name != "all":
                continue
            ci = bootstrap(d, r[use])
            for j, (label, target) in enumerate(q.items()):
                if name != "all" and label not in ("any", "current"):
                    continue
                err = {}
                for key, (prob, _) in p.items():
                    delta = prob[use, j] - target[use]
                    err[key] = (delta**2).sum(1) + delta.sum(1) ** 2
                contrasts = [("full", "counts"), ("align", "combine"), ("align", "heading")]
                if name in ("all", "no_view"):
                    contrasts.extend([("change", ref) for ref in ["held", "stale", "midturn", "latechange"]])
                if name == "all":
                    contrasts.extend([("full", "wrong"), ("align", "placebo")])
                    if split == "strict":
                        contrasts.extend([("full", ref) for ref in ["sound", "state", "step", "gun", "early", "late"]])
                        contrasts.extend([("align", ref) for ref in ["early_align", "late_align", "full"]])
                for model, ref in contrasts:
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            endpoint=label,
                            model=model,
                            ref=ref,
                            n=use.sum(),
                            events=target[use].sum(),
                            base=err[ref].mean(),
                            brier=err[model].mean(),
                            **ci(err[ref] - err[model]),
                        )
                    )
            if name == "all" and split == "strict":
                for j, (label, truth) in enumerate(dict(occurs=y["side"] >= 0, death=y["death"], win=y["win"]).items()):
                    for model, ref in [("full", "counts"), ("align", "combine"), ("align", "heading")]:
                        a = (p[model][1][:, j] - truth) ** 2
                        b = (p[ref][1][:, j] - truth) ** 2
                        rows.append(
                            dict(
                                split=split,
                                scope=name,
                                endpoint=label,
                                model=model,
                                ref=ref,
                                n=len(r),
                                events=truth.sum(),
                                base=b.mean(),
                                brier=a.mean(),
                                **ci(b - a),
                            )
                        )


def follow(d, t, y, rows):
    # Raw association of post-report turn with involvement. Keep no action
    # and avoid selecting on any outcome after the pause.
    activity = t["own_signal"]
    early = activity[:, :, :2].any((1, 2))
    direction = np.sign(t["turn"])
    valid = (abs(t["turn"]) >= 12) & (abs(t["turn"]) <= 150)
    prior = wrap(t["own"][:, 1, 3] - t["own"][:, 0, 3])
    stable = abs(prior) < 12
    lateral = early[:, 1].astype(int) - early[:, 3]
    side = np.where(lateral > 0, 1, 3)
    match = y["side"] == side
    same = match & y["source"][np.arange(len(side)), y["who"], side]
    for scope, use in dict(all=lateral != 0, stable=(lateral != 0) & stable).items():
        for name, test in dict(
            toward=valid & (direction * lateral > 0), away=valid & (direction * lateral < 0), still=abs(t["turn"]) < 12
        ).items():
            mask = use & test
            ci = bootstrap(d, t["r"][mask])
            for key, v in dict(
                same_sector=match,
                same_emitter=same,
                dealt=match & (y["role"] == 1),
                took=match & (y["role"] == 0),
                late=match & (y["lag"] >= 64),
                death=y["death"],
                win=y["win"],
            ).items():
                rows.append(
                    dict(
                        split="raw",
                        scope=scope,
                        endpoint=key,
                        model=name,
                        n=mask.sum(),
                        events=v[mask].sum(),
                        **ci(v[mask]),
                    )
                )


def alerts(d, t, y, q, pred, rows):
    r = t["r"]
    ix = np.arange(len(r))
    p = pred["strict"]
    for name in ["any", "lead"]:
        j = list(q).index(name)
        for model in ["align", "heading", "combine"]:
            prob = p[model][0][:, j]
            for scope, off in [("rotated", 1), ("any", 0)]:
                side = prob[:, off:].argmax(1) + off
                score = prob[ix, side]
                hit = q[name][ix, side] > 0
                for threshold in [0.06, 0.10, 0.15, 0.2] if name == "any" else [0.04, 0.06, 0.08]:
                    idx = first(r, t["tick"], score, score >= threshold)
                    if len(idx) < 10:
                        continue
                    good = idx[hit[idx]]
                    match = hit & y["source"][ix, y["who"], side]
                    rows.append(
                        dict(
                            split="calls",
                            scope=scope,
                            endpoint=name,
                            model=model,
                            n=len(idx),
                            rounds=len(np.unique(r)),
                            threshold=threshold,
                            events=len(good),
                            pred=score[idx].mean(),
                            rate=hit[idx].mean(),
                            one=(y["lag"][good] >= 64).sum(),
                            same=match[idx].sum(),
                            outgoing=(y["role"][good] == 1).sum(),
                            median=np.median(y["lag"][good]) / 64 if len(good) else np.nan,
                            no_shot=((y["lag"][good] >= 64) & (y["fire"][good] >= 64)).sum(),
                            **bootstrap(d, r[idx])(hit[idx] - score[idx]),
                        )
                    )
                    if name == "any" and model == "align" and scope == "rotated" and threshold == 0.1:
                        for test in [match & (y["lag"] >= 64) & (y["fire"] >= 64), match, ~hit]:
                            a = idx[test[idx]]
                            if not len(a):
                                continue
                            k = a[score[a].argmax()]
                            event = d.iloc[r[k]]
                            print(
                                event.pair,
                                event["map"],
                                event["round"],
                                "pause",
                                t["tick"][k],
                                "player",
                                t["i"][k] + 1,
                                "turn",
                                t["turn"][k],
                                "reports",
                                t["own_signal"][k].nonzero(),
                                "q",
                                side[k],
                                "score",
                                score[k],
                                "actual sector",
                                y["side"][k],
                                "rival",
                                y["who"][k] + 1,
                                "role",
                                y["role"][k],
                                "lead",
                                y["lag"][k],
                                "fire",
                                y["fire"][k],
                                "dead",
                                y["death"][k],
                                "win",
                                y["win"][k],
                                flush=True,
                            )


def main():
    d, t, y = sample()
    x = features(t)
    q = outcomes(y)
    pred = fit(d, t, x, q, y)
    rows = []
    compare(d, t, y, q, pred, rows)
    follow(d, t, y, rows)
    alerts(d, t, y, q, pred, rows)
    ordered(d, t, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "monaziteview.csv", index=False, float_format="%.8f")


def ordered(d, t, y, rows):
    """Review rule. Estimate a unilateral early lateral sector with no
    estimated opposing screen at any sampled frame from kill to pause.
    Keep initial yaw stable (<=12 degrees) through +16, then compare the
    observed shift into the report side vs holding. This stratifies
    behavior, not the counterfactual effect of turning.
    """
    r = t["r"]
    idx = np.arange(len(r))
    prior = wrap(t["own"][:, 1, 3] - t["own"][:, 0, 3])
    mid = wrap(t["own"][:, 2, 3] - t["own"][:, 1, 3])
    signal = t["own_signal"][:, :, :2].any((1, 2))
    side = np.where(signal[:, 1], 1, 3)
    moved = sector(np.c_[np.cos(np.radians(t["turn"])), np.sin(np.radians(t["turn"]))], 0)
    active = (signal[:, 1] ^ signal[:, 3]) & ~t["interim"] & (abs(mid) < 12) & (abs(prior) < 12)
    hit = y["side"] == side
    same = hit & y["early_source"][idx, y["who"], side]
    chosen = {}
    for key, use in dict(
        toward=active & (moved == side),
        away=active & (moved == 4 - side),
        held=active & (abs(t["turn"]) < 12),
        partial=active & (moved == 0) & (abs(t["turn"]) >= 12),
    ).items():
        for tag, a in dict(all=np.flatnonzero(use), first=first(r, t["tick"], abs(t["turn"]), use)).items():
            if len(a) < 10:
                continue
            if tag == "first":
                chosen[key] = a
            ci = bootstrap(d, r[a])
            for endpoint, flag in dict(
                matching=hit,
                same=same,
                lead=hit & (y["lag"] >= 64),
                dealt=hit & (y["role"] == 1),
                took=hit & (y["role"] == 0),
                win=y["win"],
            ).items():
                rows.append(
                    dict(
                        scope=tag,
                        split="ordered",
                        endpoint=endpoint,
                        model=key,
                        n=len(a),
                        events=flag[a].sum(),
                        **ci(flag[a]),
                    )
                )
            if key == "toward" and tag == "first":
                for case in (same & (y["lag"] >= 64), same, ~hit):
                    subset = a[case[a]]
                    if len(subset):
                        k = subset[0]
                        g = d.iloc[r[k]]
                        print(
                            "Ordered",
                            g.pair,
                            g["map"],
                            g["round"],
                            t["tick"][k],
                            t["i"][k] + 1,
                            "yaw",
                            t["own"][k, :, 3],
                            "reports",
                            t["own_signal"][k].nonzero(),
                            "rival",
                            y["who"][k] + 1,
                            "lead",
                            y["lag"][k],
                            "shot",
                            y["fire"][k],
                            "role",
                            y["role"][k],
                            "won",
                            y["win"][k],
                            flush=True,
                        )

    # The two first-call cohorts can overlap within a round or series.
    # Paired series resampling preserves that overlap. Comparisons are
    # descriptive and do not hold threat proximity or intent fixed.
    a, b = chosen["toward"], chosen["held"]
    grp = pd.factorize(d.series.iloc[r])[0]
    size = grp.max() + 1
    weights = np.random.default_rng(34).multinomial(size, np.ones(size) / size, size=5000)

    def avg(v, idx):
        return (weights @ np.bincount(grp[idx], v[idx], minlength=size)) / (
            weights @ np.bincount(grp[idx], minlength=size)
        )

    for name, val in dict(matching=hit, same=same, lead=hit & (y["lag"] >= 64), win=y["win"]).items():
        lo, hi = np.quantile(avg(val, a) - avg(val, b), [0.025, 0.975])
        rows.append(
            dict(
                split="ordered",
                scope="contrast",
                endpoint=name,
                model="toward",
                ref="held",
                n=len(a),
                events=val[a].sum(),
                rate=val[a].mean(),
                base=val[b].mean(),
                gain=val[a].mean() - val[b].mean(),
                low=lo,
                high=hi,
                series=size,
            )
        )


if __name__ == "__main__":
    main()
