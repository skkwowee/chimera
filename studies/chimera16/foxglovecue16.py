"""Foxglove. Does a teammate slowing down to shoot predict a follow-up?

Development only. Forecast at the kill plus 32 ticks, while the round
is running. Choose the closest pair of living opponents in 3D. For each
side use A as this side's participant, E the opposing participant. Pick
B as A's nearest living teammate, with ties to smaller slot. Skip that
direction if B has discharged any firearm from the original kill tick
through the update inclusive, or no teammate remains. Collapse multiple
kills at the same clock to one forecast per A. Overlapping windows remain.
Do not condition on any future contact, shot, survival or round duration.

Fixed primary Fire: predict a firearm discharge by B over the next
64 ticks, strict Brier, All versus Own. Own shares current player state,
B's prior movement, B and E's cues, A and E sight and aim, navigation
probes at the kill, other threats to B, economic resources and roster.
All adds A's speed changes, shot and step counts, recorded HP exchanges
and their timing. A Brake means horizontal displacement decreased from
at least 16 units to at most 8 units in two consecutive eight-tick bins.
The four candidate braking endpoints are 0, 8, 16 and 24 ticks after
the original kill. Snap requires A to discharge a firearm in the eight
ticks strictly after such a slowdown. No part of a brake uses samples
after its candidate endpoint. Brake_fire allows any order of braking
and firing. Slowing can reflect moving, aiming, obstacles or a counter-
strafe. A gun discharge does not identify its target or prove intention.

Additional exploratory controls: Cues uses only counts of current shots,
any-shot flag and current step count. Without_step removes step count
from Action. Before adds only A's preceding gunfire count through the
original kill. Swap uses the same alternate actor but adds only Action.
Motion retains only the movement terms, Action only counts and HP,
Simple both without the sequence terms. Wrong uses another live teammate
in the additional role when possible. Spare restricts to this case.
Past uses preceding movement and emissions ending at the original kill.
Near is A and B within 450 units, Seen requires nominal B coverage of A,
Shared requires B and A both have a clear nominal view of E, Hidden
means B has no current such line to any opponent. Hurt means A damaged
E after the original kill through update. Engaged also counts E hitting A.

Chain is the joint event that B starts firing in the next second and
deals opposing gun damage to E between the first discharge and 32 ticks
later, inclusive. It need not be one bullet or a response. Multiply Fire
by conditional probability of damage given firing, scoring every clock.
Only training shots inform that conditional fit. Conditional scores
the latter model on actual discharges. Direct variants fit Chain in one
step. Both return fixed forecasts before any of those events happen.
All scoring uses equal opportunity weight, training-only standardization
and logistic ridge 80. Strict excludes teams, event and map. Maps, teams
and extra development refits overlap. Positive gain means lower Brier.
Intervals bootstrap whole series with fixed predictions.

First alerts select the earliest threshold crossing per round, then
highest score and lower slot on a tie. Volume sets use held maxima to
match budgets retrospectively. Lead in seconds is among true calls.
Fire is the fixed primary comparison. Initiate checks the alternative
Action model on the same target. Residual gain is observed frequency
minus Own probability in each group, with the same series resampling.
Outcomes rows count the entire cohort and labeled subsets. Any_damage
uses the same window as Chain on any opponent. Killed requires B to kill
E within that window. Lost means B died through tick 128. While_alive
and After_dead count Chain outcomes relative to A's subsequent death,
excluding exact ties. After_loss restricts to E having killed A first.
Also records cases with post-origin A damage to E before B's hit.
Clock and participant selection are spectator-only. Map, timing, range
and continuing fights may confound apparent coordination.
"""

import numpy as np
import pandas as pd
from dahliacue16 import OUT, samples
from dahliagrid16 import OFF, grid
from elderberrycue16 import dot, heading, norm, unit
from quincecue16 import odds
from salalbank16 import geometry
from teakcue16 import stats


def cohort():
    z = samples()
    x = grid(z)
    assert OFF[7] == 32
    now = x[:, 7]
    live = now[:, :, 5] > 0
    valid = z["active"] & (z["remaining"] > 32) & live[:, :5].any(1) & live[:, 5:].any(1)
    candidates = live & (live.reshape(-1, 2, 5).sum(-1).repeat(5, 1) >= 2)
    distance = norm(now[:, :, None, :3] - now[:, None, :, :3])
    close = np.where(live[:, :5, None] & live[:, None, 5:], distance[:, :5, 5:], np.inf)
    link = close.reshape(-1, 25).argmin(1)
    u = link // 5
    v = 5 + link % 5
    h, w = np.where(valid[:, None] & np.stack([candidates[:, :5].any(1), candidates[:, 5:].any(1)], 1))
    a = np.where(w, v[h], u[h])
    e = np.where(w, u[h], v[h])
    possible = live[h] & (a[:, None] // 5 == np.arange(10) // 5) & (a[:, None] != np.arange(10))
    order = np.argsort(np.where(possible, distance[h, a], np.inf), axis=1, kind="stable")
    b = order[:, 0]
    spare = possible.sum(1) > 1
    c = np.where(spare, order[:, 1], a)
    # Simultaneous earlier kills can identify the same clock twice.
    _, pick = np.unique(np.c_[z["r"][h], z["tick"][h], a], axis=0, return_index=True)
    h, a, e, b, c, spare = (q[pick] for q in (h, a, e, b, c, spare))
    assert live[h, a].all() and live[h, b].all() and live[h, e].all()
    print("potential", len(h), flush=True)
    return z, x, dict(h=h, a=a, b=b, c=c, e=e, spare=spare)


def messages(z, t):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(t["h"])
    fire = np.zeros((n, 4, 8))
    step = np.zeros_like(fire)
    damage = np.zeros((n, 4, 4))
    outcomes = np.full((n, 12), 999)
    quiet = np.ones(n, bool)
    for r, k in enumerate(t["h"]):
        lo, hi = np.searchsorted(ev[:, 0], [z["r"][k], z["r"][k] + 1])
        _, tick, i, j, gun, kind, hp = ev[lo:hi].T
        dt = tick - z["tick"][k]
        a, b, c, e = (t[u][r] for u in ("a", "b", "c", "e"))
        pulse = (i >= 0) & (kind == 2) & (gun == 1)
        hit = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (gun == 1) & (hp > 0)
        before = (dt > -32) & (dt <= 32)
        current = (dt > 0) & (dt <= 32)
        quiet[r] = not (pulse & (i == b) & (dt >= 0) & (dt <= 32)).any()
        if not quiet[r]:
            continue
        for pos, s in enumerate((a, b, c, e)):
            emitted = before & (i == s)
            fire[r, pos] = np.bincount((dt[emitted & pulse] + 31) // 8, minlength=8)
            step[r, pos] = np.bincount((dt[emitted & (kind == 3)] + 31) // 8, minlength=8)
            damage[r, pos] = [
                (hit & current & (i == s)).any(),
                (hit & current & (j == s)).any(),
                (hit & current & (i == s) & (j == e)).any(),
                (hit & current & (i == e) & (j == s)).any(),
            ]
        shoot = (dt > 32) & (dt <= 96)
        future = (dt > 32) & (dt <= 128)
        death = (kind == 1) & future

        def lag(w, dt=dt):
            return (dt[w] - 32).min(initial=999)

        burst = lag(shoot & pulse & (i == b))
        act = future & (dt >= 32 + burst) & (dt <= 64 + burst)
        outcomes[r] = [
            burst,
            lag(act & hit & (i == b) & (j == e)),
            lag(act & hit & (i == b)),
            lag(future & hit & (i == e) & (j == b)),
            lag(death & (j == b)),
            lag(death & (j == a)),
            lag(death & (j == e)),
            lag(death & (j == e) & (i == b) & act),
            lag(future & hit & (i == a) & (j == e)),
            lag(future & hit & (i == e) & (j == a)),
            lag(future & death & (i == e) & (j == a)),
            lag(future & death & (i == a) & (j == e)),
        ]
    print("quiet", quiet.sum(), "outcomes", (outcomes[quiet] < 999).sum(0), flush=True)
    info = {k: v[quiet] for k, v in t.items()}
    info.update(fire=fire[quiet], step=step[quiet], damage=damage[quiet], outcome=outcomes[quiet])
    return info


def design(z, x, t):
    h, a, b, c, e = (t[k] for k in ("h", "a", "b", "c", "e"))
    now = x[:, 7]
    pos = now[h, b]
    ally = now[h, a]
    enemy = now[h, e]
    live = now[:, :, 5] > 0
    # Local-only pose geometry at the actual cutoff.
    cache = OUT / "foxglovecue-lines-local.npz"
    if not cache.exists():
        g = geometry(z["frame"], x[:, 7:8], np.arange(len(x)), z["seconds"][:, None] + 0.5)[:, 0]
        np.savez_compressed(cache, kills=z["kills"], g=g)
    with np.load(cache) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        g = f["g"]
    packet = t["fire"]
    damage = t["damage"]
    step = t["step"]
    opp = live[h] & (np.arange(10) // 5 != b[:, None] // 5)
    squad = live[h] & ~opp
    target = enemy[:, :3] - pos[:, :3]
    gap = ally[:, :3] - pos[:, :3]
    near = np.exp(-norm(gap) / 450)
    delta = pos[:, :2] - x[h, 5, b, :2]
    current = pos[:, :2] - x[h, 6, b, :2]
    prior = x[h, 5, b, :2] - x[h, 3, b, :2]
    f = np.where(opp, g[h, b, :, 6], 0)
    risk = np.where(opp, g[h, :, b, 6], 0)
    vision = np.where(opp, g[h, b, :, 3], 0)
    r = g[h, b, e]
    s = g[h, e, b]
    u = g[h, a, e]
    v = g[h, e, a]
    seen = g[h, b, a, 3]
    with np.load(OUT / "dahliabank-local.npz") as f0:
        np.testing.assert_array_equal(f0["kills"], z["kills"])
        projected = f0["routes"][h, b * 5 + e % 5]

    def progression(i):
        loc = x[h[:, None], np.arange(1, 8), i[:, None], :2]
        return norm(np.diff(loc, axis=1)).clip(max=35)

    def face(p, vec):
        return dot(heading(p), unit(vec[:, :2]))

    base = np.c_[
        b < 5,
        z["seconds"][h],
        squad.sum(1),
        opp.sum(1),
        pos[:, [5, 7, 8, 9, 10, 11, 13, 14]],
        ally[:, [5, 7]],
        enemy[:, [5, 7]],
        np.log1p(norm(gap)),
        np.log1p(norm(target)),
        near,
        seen,
        face(pos, target),
        face(pos, gap),
        norm(prior),
        norm(delta),
        norm(current),
        dot(delta, unit(target[:, :2])),
        dot(delta, unit(gap[:, :2])),
        dot(heading(pos), unit(delta)),
        dot(heading(pos), heading(ally)),
        r[:, [0, 1, 2, 3, 4, 6]],
        s[:, [3, 4, 6]],
        u[:, [0, 1, 3, 4, 6]],
        v[:, [3, 4, 6]],
        f.max(1),
        risk.max(1),
        vision.sum(1),
        projected[:, 0, [0, 1, 3, 7, 9]],
        projected[:, 1, [1, 7]],
        packet[:, 1, :4].sum(1),
        step[:, 1, 4:].sum(1),
        packet[:, 3, 4:].sum(1),
        damage[:, 1, :2],
        damage[:, 3, :2],
    ]

    def extra(i, j):
        p = packet[:, j, 4:]
        emitted = p > 0
        old = packet[:, j, :4]
        speed = progression(i)
        # Every window ends before its following eight potential firing ticks.
        fast = speed[:, :4] >= 16
        slow = speed[:, 1:5] <= 8
        stop = fast & slow
        slowed = ((speed[:, :4] - speed[:, 1:5]).clip(min=0) * emitted).max(1)
        brake = stop.any(1)
        snap = (stop & emitted).any(1)
        moving = np.c_[speed[:, 1], speed[:, -1], speed[:, 2:4].mean(1), speed[:, 4:].mean(1), brake]
        shoot = np.c_[p.sum(1), emitted.any(1), step[:, j, 4:].sum(1), damage[:, j], old.sum(1)]
        timed = np.c_[p[:, :2].sum(1), emitted[:, -1], (slow & emitted).any(1), snap, slowed]
        return moving, shoot, timed, brake, snap

    motion, action, timing, brake, snap = extra(a, 0)
    wrong = extra(c, 2)
    prior_actor = np.c_[progression(a)[:, :2], packet[:, 0, :4], step[:, 0, :4].sum(1)]
    variants = dict(
        own=base,
        all=np.c_[base, motion, action, timing],
        motion=np.c_[base, motion],
        action=np.c_[base, action],
        simple=np.c_[base, motion, action],
        wrong=np.c_[base, *wrong[:3]],
        past=np.c_[base, prior_actor],
    )
    variants.update(
        cues=np.c_[base, action[:, :3]],
        before=np.c_[base, action[:, -1]],
        without_step=np.c_[base, np.delete(action, 2, axis=1)],
        swap=np.c_[base, wrong[1]],
    )
    fired = packet[:, 0, 4:].sum(1) > 0
    flags = dict(
        all=np.ones(len(a), bool),
        near=norm(gap) <= 450,
        far=norm(gap) > 450,
        shared=(r[:, 3] > 0) & (u[:, 3] > 0),
        hidden=(vision.sum(1) == 0),
        seen=seen > 0,
        spare=t["spare"],
        brake=brake,
        snap=snap,
        fired=fired,
        brake_fire=brake & fired,
        brake_only=brake & ~fired,
        no_brake_fire=~brake & fired,
        hurt=damage[:, 0, 2] > 0,
        engaged=(damage[:, 0, 2] + damage[:, 0, 3]) > 0,
        near_snap=(norm(gap) <= 450) & snap,
        far_snap=(norm(gap) > 450) & snap,
        forward=dot(delta, unit(target[:, :2])) > 20,
        attention=(g[h, b, a, 3] > 0) & fired,
    )
    return variants, flags


def fit(z, t, split, y, x):
    h = t["h"]
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    mask = held.any(0)
    pred = {k: np.zeros(len(h)) for k in x}
    assert (held.sum(0) <= 1).all() and not (train & held).any()
    for tr, te in zip(train, held, strict=True):
        if not te.any():
            continue
        for key, value in x.items():
            pred[key][te] = odds(value, tr, te, y)
    return mask, pred


def evaluate(t, z, split, target, flags, truth, mask, pred, rows):
    d = z["frame"].iloc[t["h"]]
    full = pred["all"]
    for ref, p in pred.items():
        if ref == "all":
            continue
        for tag, select in flags.items():
            if tag != "all" and (
                split != "strict" or target != "fire" or (ref != "own" and not (tag == "spare" and ref == "wrong"))
            ):
                continue
            ix = mask & select
            if not ix.any():
                continue
            dif = (p[ix] - truth[ix]) ** 2 - (full[ix] - truth[ix]) ** 2
            y = truth[ix]
            rows.append(
                dict(
                    task=target,
                    split=split,
                    scope=tag,
                    model="all",
                    ref=ref,
                    n=ix.sum(),
                    hits=y.sum(),
                    rate=y.mean(),
                    forecast=full[ix].mean(),
                    prior=p[ix].mean(),
                    base=((p[ix] - y) ** 2).mean(),
                    score=((full[ix] - y) ** 2).mean(),
                    gain=dif.mean(),
                    **stats(d.iloc[ix], dif),
                )
            )
            if tag == "all" and (ref == "own" or split == "strict"):
                print(
                    "result",
                    target,
                    split,
                    ref,
                    ix.sum(),
                    y.sum(),
                    round(rows[-1]["base"], 7),
                    round(rows[-1]["score"], 7),
                    round(rows[-1]["series_low"], 7),
                    round(rows[-1]["series_high"], 7),
                    flush=True,
                )


def any_context(t, z, flags, rows):
    y = t["outcome"]
    shot, hit, land, _, loss, ad, _, kill, ah, ea, ak, ek = y.T
    d = z["frame"].iloc[t["h"]]
    for name, q in flags.items():
        if not q.any():
            continue
        firearm = shot < 999
        yes = hit < 999
        same = q & yes
        rows.append(
            dict(
                task="outcomes",
                scope=name,
                n=q.sum(),
                fires=firearm[q].sum(),
                hits=same.sum(),
                rate=yes[q].mean(),
                any_damage=(land[q] < 999).sum(),
                killed=(kill[q] < 999).sum(),
                lost=(loss[q] < 999).sum(),
                prior=flags["fired"][q].mean(),
                engaged=flags["engaged"][q].sum(),
                while_alive=(hit[same] < ad[same]).sum(),
                after_dead=(hit[same] > ad[same]).sum(),
                also=((ah[same] < hit[same]) | flags["hurt"][same]).sum(),
                after_loss=(ak[same] < hit[same]).sum(),
                enemy_hit_a=(ea[same] < hit[same]).sum(),
                denied=((ek[q] < shot[q]) & (ek[q] < 999)).sum(),
                series=d.series[q].nunique(),
            )
        )


def follow(z, t, split, flags, design, fire, rows):
    first = t["outcome"][:, 0] < 999
    same = t["outcome"][:, 1] < 999
    assert not (same & ~first).any()
    h = t["h"]
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    use = ["own", "all", "action"]
    if split == "strict":
        use.extend(["wrong", "simple", "past"])
    branch = {k: np.zeros(len(h)) for k in use}
    for tr, te in zip(train, held, strict=True):
        # Conditional fits see only training shots. Every held opportunity
        # receives a probability before the first shot is revealed.
        q = np.flatnonzero(tr & first)
        r = np.flatnonzero(te)
        if not len(r):
            continue
        idx = np.r_[q, r]
        fold = np.arange(len(idx)) < len(q)
        for key in use:
            branch[key][r] = odds(design[key][idx], fold, ~fold, same[idx])
    cascade = {k: fire[k] * branch[k] for k in use}
    if split == "strict":
        _, direct = fit(z, t, split, same, {key: design[key] for key in ("own", "all", "action")})
        cascade.update({"direct_" + k: v for k, v in direct.items()})
    return cascade, branch


def assessment(z, t, flags, split, target, pred, valid, y, rows):
    d = z["frame"].iloc[t["h"]]
    for model in ("action", "all"):
        p = pred[model]
        for ref, b in pred.items():
            if (
                (target == "initiate" and model == "all")
                or model == ref
                or (
                    model == "action"
                    and ref
                    not in ("own", "simple", "all", "direct_action", "wrong", "cues", "before", "without_step", "swap")
                )
            ):
                continue
            for tag, mask in flags.items():
                if tag != "all" and (
                    split != "strict"
                    or (ref != "own" and not (tag == "spare" and ref == "swap"))
                    or tag not in ("snap", "fired", "near", "spare", "engaged", "hidden")
                ):
                    continue
                q = valid & mask
                if not q.any():
                    continue
                truth = y[q]
                a = (truth - p[q]) ** 2
                c = (truth - b[q]) ** 2
                gain = c - a
                rows.append(
                    dict(
                        task=target,
                        split=split,
                        scope=tag,
                        model=model,
                        ref=ref,
                        n=q.sum(),
                        hits=truth.sum(),
                        rate=truth.mean(),
                        forecast=p[q].mean(),
                        prior=b[q].mean(),
                        score=a.mean(),
                        base=c.mean(),
                        gain=gain.mean(),
                        **stats(d.iloc[q], gain),
                    )
                )
                if tag == "all" and (ref == "own" or (split == "strict" and ref.startswith("direct"))):
                    print(
                        "effect",
                        target,
                        split,
                        model,
                        ref,
                        round(c.mean(), 6),
                        round(a.mean(), 6),
                        round(rows[-1]["series_low"], 6),
                        round(rows[-1]["series_high"], 6),
                        flush=True,
                    )


def alerts(t, z, target, pred, mask, rows):
    h = t["h"]
    r = z["r"][h]
    tick = z["tick"][h] + 32
    y = t["outcome"]
    shot, hit, land, _, bdeath, adeath, _, kill = y[:, :8].T
    timing = shot if target == "fire" else hit
    yes = timing < 999
    for key in ("all", "own", "action", "direct_action"):
        if key not in pred:
            continue
        p = pred[key]
        cuts = [0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8] if target == "fire" else [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
        peak = np.zeros(r.max() + 1)
        np.maximum.at(peak, r[mask], p[mask])
        for tag, level in [("first", c) for c in cuts] + [
            ("volume100", np.sort(peak)[-100]),
            ("volume250", np.sort(peak)[-250]),
        ]:
            q = np.flatnonzero(mask & (p >= level))
            if not len(q):
                continue
            order = q[np.lexsort((t["b"][q], -p[q], tick[q], r[q]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            win = ix[yes[ix]]
            lead = timing[win] / 64
            same = ix[hit[ix] < 999]
            rows.append(
                dict(
                    task=target + "_alert",
                    model=key,
                    split="strict",
                    scope=tag,
                    threshold=level,
                    n=len(ix),
                    hits=len(win),
                    forecast=p[ix].mean(),
                    rate=len(win) / len(ix),
                    fires=(shot[ix] < 999).sum(),
                    any_damage=(land[ix] < 999).sum(),
                    same=len(same),
                    killed=(kill[ix] < 999).sum(),
                    while_alive=(hit[same] < adeath[same]).sum(),
                    after_dead=(hit[same] > adeath[same]).sum(),
                    lost=(bdeath[ix] < 999).sum(),
                    lead=np.median(lead) if len(win) else np.nan,
                    second=(lead >= 1).sum(),
                )
            )
            if tag == "volume250":
                print("alerts", target, key, len(win), len(same), round(p[ix].mean(), 4), flush=True)
            if key == "action" and target == "chain" and tag == "volume250":
                rank = ix[np.argsort(-(p - pred["own"])[ix])]
                active = t["fire"][:, 0, 4:].sum(1) > 0
                for flag in (yes & (adeath > hit), yes & (adeath < hit), ~yes):
                    for i in rank[flag[rank] & active[rank]][:1]:
                        print(
                            "case",
                            r[i],
                            tick[i],
                            t["a"][i],
                            t["b"][i],
                            t["e"][i],
                            round(pred["own"][i], 4),
                            round(p[i], 4),
                            shot[i],
                            hit[i],
                            adeath[i],
                            flush=True,
                        )


def audit(z, t, flags, mask, fire, chain, rows):
    d = z["frame"].iloc[t["h"]]
    for name, q in flags.items():
        take = q & mask
        if not take.any():
            continue
        for tag, model, outcome in (("start", fire, 0), ("hit_e", chain, 1)):
            y = t["outcome"][take, outcome] < 999
            p = model["own"][take]
            new = model["action"][take]
            delta = y - p
            rows.append(
                dict(
                    task=tag + "_residual",
                    split="strict",
                    scope=name,
                    model="action",
                    ref="own",
                    n=len(p),
                    hits=y.sum(),
                    rate=y.mean(),
                    forecast=new.mean(),
                    prior=p.mean(),
                    gain=delta.mean(),
                    **stats(d.iloc[take], delta),
                )
            )


def main():
    z, x, c = cohort()
    t = messages(z, c)
    f, g = design(z, x, t)
    rows = []
    any_context(t, z, g, rows)
    first = t["outcome"][:, 0] < 999
    same = t["outcome"][:, 1] < 999
    for split in z["train"]:
        designs = f if split == "strict" else {k: f[k] for k in ("own", "all", "action")}
        mask, pred = fit(z, t, split, first, designs)
        evaluate(t, z, split, "fire", g, first, mask, pred, rows)
        cascade, branch = follow(z, t, split, g, f, pred, rows)
        assessment(z, t, g, split, "initiate", pred, mask, first, rows)
        assessment(z, t, g, split, "conditional", branch, mask & first, same, rows)
        assessment(z, t, g, split, "chain", cascade, mask, same, rows)
        if split == "strict":
            audit(z, t, g, mask, pred, cascade, rows)
            alerts(t, z, "fire", pred, mask, rows)
            alerts(t, z, "chain", cascade, mask, rows)
    pd.DataFrame(rows).to_csv(OUT / "foxglovecue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
