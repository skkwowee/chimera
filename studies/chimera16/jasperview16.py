"""Jasper. Who joins after the opening HP exchange?

Primary: forecast the first distinct fresh responder or none with six
class summed Brier. Compare joint (marginalizing the unknown opener) with
direct responder softmax on the same probability of a response. The
outcome is deliberately stricter than concurrent gunfire. First estimate
the opening participant from friendly information, then weight all four
other candidate actions conditional on each possible opener. Neither
the real opener nor a future event is an input for a held forecast.

Use Hematite 5v5 preplant pauses, no team gunfire so far, no estimated
friendly screen at three recent half-second samples. Require one second
of clean lead and one unique opposing HP pair in ticks 64..320. Earlier
gunfire anywhere, firearm HP, deaths and unresolved pairs fail. A fresh
responder has not fired a gun at or before that first hit and starts
strictly afterward by +64 ticks, excluding the original participant.
Ties are failures. No filtering on future opportunity or survival.

Hematite screens are approximated with walls, FOV, smoke and flash.
Anonymous step-message bins use reported radius, 8 Hz interpolated
poses and a discount for other possible in-range friendly emitters in
the same 125 ms bin. Agreement includes co-occurrence, facing, movement
and nominal 700-unit markers at each latest occupied bearing. Matching
bins or bearings cannot identify a common emitter. No opposing positions
or identities enter the inputs. Friendly information sharing is assumed.
Intent, hearing, voice, actual support and causal effects are unknown.

Reuse the train-only Hematite contact gate and Track conditional opener
probabilities. Fit the fresh response rate conditional on that opener.
Fit helper selection within each hypothetical set of four people.
Joint incorporates geometry, movement and pair report agreement.
Motion drops agreement, Distance also drops dynamic pair features.
All three keep individual motion and cue information. Wrong rotates
listeners only in agreement; Stale limits it to the preceding second.
Uniform uses equal candidate probabilities. Proximity allocates the
response by distance rank to each candidate opener, using training-set
rank frequencies with additive smoothing. Direct models a helper
without the opener; Masked also removes each hypothetical opener before
normalizing. Expanded gives Direct pooled pairwise context. Rank ignores
opener-dependent differences in rate for identity assignment. Unaware
and Swapped replace or shift opener weights. All models use the same
overall probability of any qualifying reply.

Strict excludes both teams, event and map from training. Teams permits
map overlap, maps holds out map only. Helper and pair gains are summed
Brier reductions including a residual class. Ranking gives the change
in top-pick accuracy among observed replies. Conditional gives Brier on
four candidates given both a real reply and the opener. Revealed uses
all clean openings including no reply, recomputing probabilities with
only the actor revealed. These are retrospective diagnostics only.
Revealed_pick compares nearest to joint by accuracy; revealed_call
lead counts correct names with at least half a second left after HP.

Alarm rows use first threshold per side-round. Gain is accuracy minus
prediction. Any names no one. Heard requires a report in the previous
second. Named predicts the responder and Order requires both names.
Fixed compares accuracy at identical clocks. Team/strong require at
least 5/10 percent overall, Named/Baseline 2 percent top probability.
Lead is median seconds to first activity, delay to helper shot, both
on hits. Response and revealed_call delay starts at damage. Active is
strictly before the initial participant dies, Returns is gun HP on the
same opposing player, Help additionally before participant death. These
end at one second after contact or earlier round end. Overlap among
clocks and many contrasts; bootstrap series at fixed predictions.
Printed slots one-based, absent slot zero, absent time 999. 64 ticks/s.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from hematiteview16 import cues, features, prepare
from history16 import OUT
from ilmeniteview16 import choose, errors, reference
from quinceview16 import heading
from rotateroute16 import bootstrap
from scipy.special import softmax
from varisciteview16 import logistic

SLOTS = np.arange(5)
MATES = (SLOTS[:, None] + np.arange(1, 5)) % 5


def labels(d, t, y):
    r = t["r"]
    n = len(r)
    row = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(row.max() + 1, len(d))
    np.minimum.at(rep, row, np.arange(len(d)))
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [rep[row[r]], rep[row[r]] + 1])
    at, damage, fall = np.full((3, n), 999)
    helper = np.full(n, -1)
    tied = np.zeros(n, bool)
    for k in np.flatnonzero(y["contact"]):
        _, tick, i, j, gun, kind, hp = raw[lo[k] : hi[k]].T
        lag = tick - t["tick"][k]
        assert ((lag[(gun == 1) & (kind == 2) & (i >= 0)] < 1) | (lag[(gun == 1) & (kind == 2) & (i >= 0)] >= 64)).all()
        same = (i >= 0) & (i // 5 == t["side"][k])
        shots = (gun == 1) & (kind == 2)
        assert not (shots & same & (lag <= 0)).any()
        person = t["actor"][k]
        enemy = t["victim"][k] if person == t["dealer"][k] else t["dealer"][k]
        cutoff = t["lag"][k]
        other = shots & same & (i != person)
        already = i[other & (lag <= cutoff)]
        window = (lag > cutoff) & (lag <= cutoff + 64)
        fire = other & window & ~np.isin(i, already)
        if not fire.any():
            continue
        when = lag[fire].min()
        who = np.unique(i[fire & (lag == when)])
        if len(who) != 1:
            tied[k] = True
            continue
        a = who[0]
        at[k] = when
        helper[k] = a
        strike = (i == a) & (j == enemy) & (kind == 0) & (gun == 1) & (hp > 0) & window & (lag >= when)
        damage[k] = lag[strike].min(initial=999)
        fall[k] = lag[(j == a) & (kind == 1) & window].min(initial=999)
    fresh = helper >= 0
    assert not (fresh & ~y["responds"]).any()
    assert (t["actor"][fresh] != helper[fresh]).all()
    assert (helper[fresh] // 5 == t["side"][fresh]).all()
    t.update(
        fresh=fresh,
        at=at,
        helper=helper,
        tied=tied,
        damage=damage,
        alive=at < t["fall"],
        answer=damage < 999,
        live_answer=damage < t["fall"],
        survive=fresh & (fall == 999),
    )
    print(
        "fresh",
        fresh.sum(),
        "ties",
        tied.sum(),
        "pre-death",
        t["alive"].sum(),
        "answer",
        t["answer"].sum(),
        "damage before loss",
        t["live_answer"].sum(),
        flush=True,
    )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def signals(t, q, offset=0):
    # All hypothetical opener-helper pairs. Check anonymous step
    # coincidence and consistency of two nominal bearing markers.
    n = len(q)
    pose = t["pos"]
    seen = q.any(3)
    k = seen.argmax(2)
    idx = np.arange(n)[:, None], SLOTS
    flags = q[*idx, k]
    local = flags @ heading(np.arange(8) * 45) / flags.sum(2).clip(1)[:, :, None]
    before = pose[*idx, 15 - k - offset]
    axis = heading(before[:, :, 3])
    left = np.stack([-axis[:, :, 1], axis[:, :, 0]], 2)
    aim = axis * local[:, :, :1] + left * local[:, :, 1:]
    valid = seen.any(2) & (norm(aim) > 0.5)
    marker = before[:, :, :2] + aim * 700
    own = pose[:, :, 16, :2]
    head = heading(pose[:, :, 16, 3])
    delta = marker[:, :, None] - own[:, None]
    alignment = (delta * head[:, None]).sum(3) / norm(delta).clip(1)
    observer = valid[:, :, None]
    pair = valid[:, :, None] & valid[:, None]
    same = seen[:, :, None] & seen[:, None]
    recently = (seen[:, :, :8, None] & seen[:, None, :, :8].transpose(0, 1, 3, 2)).any(2)
    agreement = (aim[:, :, None] * aim[:, None]).sum(3)
    prior = marker[:, :, None] - pose[:, None, :, 12, :2]
    previous = (prior * heading(pose[:, None, :, 12, 3])).sum(3) / norm(prior).clip(1)
    return np.stack(
        [
            pair,
            same.any(3),
            recently,
            same.sum(3) / 4,
            pair * agreement,
            pair * np.exp(-norm(marker[:, :, None] - marker[:, None]) / 500),
            observer * np.exp(-norm(delta) / 650),
            observer * alignment,
            observer * (alignment - previous),
            observer * (norm(prior) - norm(delta)) / 120,
        ],
        axis=3,
    )


def design(t, forms):
    pos = t["pos"][:, :, 16, :3]
    old = t["pos"][:, :, 12, :3]
    move = pos - old
    forward = pos + move
    head = heading(t["pos"][:, :, 16, 3])
    delta = pos[:, :, None] - pos[:, None]
    gap = norm(delta)
    facing = (head[:, :, None] * head[:, None]).sum(3)
    toward = (delta[:, :, :, :2] * head[:, None]).sum(3) / gap.clip(1)
    future = norm(forward[:, :, None] - forward[:, None])
    previous = norm(old[:, :, None] - old[:, None])
    p = t["actor_inputs"]
    # Compact personal baseline and earlier and later step bearing.
    body = p["body"][
        :, :, [1, 2, 3, 4, 5, 6, 8, 11, 13, 15, 16, 21, 22, 23, 25, 30, 32, 36, 38, 39, 41, 42, 44, 45, 47, 50]
    ]
    actor = np.concatenate([body, p["timing"][:, :, -3:], p["track"][:, :, -14:]], 2)
    dist = np.stack([np.exp(-gap / 500), np.exp(-gap / 150), gap < 450, gap.clip(0, 2000) / 1500], axis=3)
    kin = np.stack(
        [
            (previous - gap) / 160,
            (gap - future) / 160,
            facing,
            toward,
            np.exp(-future / 500),
            np.exp(-previous / 500),
            np.exp(-gap / 600) * facing,
            (move[:, :, None] * move[:, None]).sum(3) / 16000,
        ],
        axis=3,
    )
    q = t["quadrant"]
    age = q[:, :, 8:]
    markers = signals(t, q)
    joint = np.concatenate([dist, kin], axis=3)
    row = SLOTS[:, None]

    def partners_only(v):
        return v[:, row, MATES]

    def pair_input(u, x):
        a = np.concatenate([u[:, MATES], partners_only(x)], axis=3)
        return a - a.mean(2, keepdims=True)

    def add(v):
        return pair_input(actor, np.concatenate([joint, v], axis=3))

    pred = dict(
        distance=pair_input(actor, dist),
        motion=pair_input(actor, joint),
        joint=add(markers),
        wrong=add(signals(t, np.roll(q, 1, axis=1))),
        stale=add(signals(t, age, 8)),
        latest=add(signals(t, q[:, :, :8])),
        passive=pair_input(body, joint),
    )
    center = actor - actor.mean(1, keepdims=True)
    # Actor-dependent chances of any available reply among the four.
    lineup = partners_only(joint)
    paired = partners_only(markers)
    rate = np.concatenate(
        [
            np.broadcast_to(forms["current"][:, None, :7], (*actor.shape[:2], 7)),
            actor[:, :, :9],
            lineup.mean(2),
            lineup.max(2),
            paired.mean(2),
            paired.max(2),
            t["armed"][:, MATES].mean(2, keepdims=True),
        ],
        axis=2,
    )
    # Stronger direct control: profile possible partners of each
    # candidate helper without naming their eventual first contact.
    common = np.concatenate([joint, markers], axis=3)
    partners = partners_only(common.transpose(0, 2, 1, 3))
    context = np.concatenate([actor, partners.mean(2), partners.max(2)], axis=2)
    return rate, center, pred, context - context.mean(1, keepdims=True)


def predict(d, t, y, forms):
    rate, person, pairs, context = design(t, forms)
    r = t["r"]
    n = len(r)
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(demos, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    base = reference(t, y, forms, b, folds)
    a = t["team"] == t["actor"][:, None]
    follow = t["team"] == t["helper"][:, None]
    fresh = t["fresh"]
    target = a[:, :, None] & follow[:, MATES]
    assert np.array_equal(target.sum((1, 2)), fresh.astype(int))
    x = rate.reshape(n * 5, -1)
    training = (y["contact"][:, None] & a).ravel()
    joined = fresh.repeat(5)
    event = y["contact"]
    actual = t["actor"] % 5
    pos = t["pos"][:, :, 16, :3]
    rank = norm(pos[:, :, None] - pos[:, MATES]).argsort(axis=2, kind="stable").argsort(axis=2)
    result = {}
    t["mass"] = {}
    for split, plans in folds.items():
        _, contact, shares = base[split]
        scores = {
            name: np.zeros((n, 5, 4))
            for name in list(pairs) + ["uniform", "masked", "proximity", "unaware", "swapped", "rank"]
        }
        direct = np.zeros((n, 5))
        expanded = np.zeros_like(direct)
        for tr, te in plans:
            train, test = tr[b], te[b]
            actor_rows = train & fresh
            fit = train.repeat(5) & training
            test5 = test.repeat(5)
            rates = logistic(x, fit, joined, test5).reshape(-1, 5)
            prob = contact[test, None] * shares[test] * rates
            likelihood = prob.sum(1)
            # Baseline fits the next player directly, using the same
            # probability that a second person fires as the joint model.
            direct_weights = choose(person[actor_rows], follow[actor_rows], 22)
            pick = softmax(person[test] @ direct_weights, axis=1)
            direct[test] = likelihood[:, None] * pick
            expanded[test] = likelihood[:, None] * softmax(
                context[test] @ choose(context[actor_rows], follow[actor_rows], 22), axis=1
            )
            valid = pick[:, MATES]
            scores["masked"][test] = prob[:, :, None] * valid / valid.sum(2, keepdims=True)
            scores["uniform"][test] = prob[:, :, None] / 4
            h = np.flatnonzero(actor_rows)
            code = actual[h]
            named = target[h, code]
            counts = np.bincount(rank[h, code][named], minlength=4) + 1
            scores["proximity"][test] = prob[:, :, None] * counts[rank[test]] / counts.sum()
            for method, design_matrix in pairs.items():
                w = choose(design_matrix[h, code], named, 22)
                p = softmax(design_matrix[test] @ w, axis=2)
                scores[method][test] = prob[:, :, None] * p
                if method == "joint":
                    # Hold total mass fixed. Shuffle or flatten the
                    # original actor mixture, leaving helper shares.
                    scores["unaware"][test] = p * likelihood[:, None, None] / 5
                    scores["swapped"][test] = p * np.roll(prob, 1, axis=1)[:, :, None]
                    scores["rank"][test] = p * likelihood[:, None, None] * shares[test, :, None]
            assert (train & event).sum() == fit.sum()
        expected = direct.sum(1)
        assert ((expected > 0) & (expected < 1)).all()
        # From role pairs indexed by opener and cyclic offset to
        # the predicted mass of each possible helper.
        named_scores = {"direct": direct, "expanded": expanded}
        for name, value in scores.items():
            np.testing.assert_allclose(value.sum((1, 2)), expected)
            named_scores[name] = np.stack([np.roll(value[:, :, k], k + 1, axis=1) for k in range(4)]).sum(0)
            np.testing.assert_allclose(named_scores[name].sum(1), expected)
        t["mass"][split] = contact[:, None] * shares
        result[split] = (scores, named_scores)
        print(split, "predicted", round(expected.sum(), 2), "actual", fresh.sum(), flush=True)
    return result, target, follow


def compare(d, t, y, plans, target, follow, rows):
    r = t["r"]
    fresh = t["fresh"]
    actor = t["actor"] % 5
    k = t["helper"] % 5
    ix = np.arange(len(fresh))
    # Retrospective descriptors only. Eligibility never requires a
    # reply, jointly estimated hearing or an observed first death.
    pulse = t["heard"]
    a = pulse[ix, actor, :8]
    h = pulse[ix, k, :8]
    common = (a & h).any(1)
    for name, mask in dict(
        all=fresh,
        shared=fresh & common,
        apart=fresh & ~common,
        inbound=fresh & (t["actor"] == t["victim"]),
        outbound=fresh & (t["actor"] == t["dealer"]),
        postloss=fresh & (t["at"] > t["fall"]),
        still=fresh & t["alive"],
    ).items():
        if not mask.any():
            continue
        rows.append(
            dict(
                task="response",
                scope=name,
                n=mask.sum(),
                active=t["alive"][mask].sum(),
                returns=t["answer"][mask].sum(),
                help=t["live_answer"][mask].sum(),
                survived=t["survive"][mask].sum(),
                lead=np.median(t["lead"][mask]) / 64,
                delay=np.median((t["at"] - t["lag"])[mask]) / 64,
                won=y["win"][mask].sum(),
            )
        )
    scopes = dict(
        all=ix >= 0,
        steps=t["reported"],
        repeat=t["reported"] & pulse[:, :, 8:].any((1, 2)),
        multi=(pulse[:, :, :8].sum(1) >= 2).any(1),
        silent=~t["reported"] & ~t["busy"],
        CT=t["side"] == 1,
        T=t["side"] == 0,
    )
    for split, (pairs, role) in plans.items():
        for scope, mask in scopes.items():
            if split != "strict" and scope != "all":
                continue
            ci = bootstrap(d, r[mask])
            for task, models, outcomes in (("helper", role, follow), ("pair", pairs, target)):
                truth = outcomes[mask].reshape(mask.sum(), -1)
                q = {key: v[mask].reshape(mask.sum(), -1) for key, v in models.items()}
                actual = np.arange(len(truth))
                for model, ref in (
                    ("joint", "direct"),
                    ("joint", "expanded"),
                    ("joint", "proximity"),
                    ("joint", "masked"),
                    ("joint", "distance"),
                    ("joint", "motion"),
                    ("joint", "wrong"),
                    ("joint", "stale"),
                    ("joint", "unaware"),
                    ("joint", "swapped"),
                    ("joint", "rank"),
                    ("motion", "passive"),
                    ("latest", "stale"),
                    ("distance", "masked"),
                ):
                    if ref not in q:
                        continue
                    if scope != "all" and ref not in ("direct", "motion", "wrong", "masked"):
                        continue
                    err = errors(q[model], truth)
                    hits = truth[actual, q[model].argmax(1)]
                    base = truth[actual, q[ref].argmax(1)]
                    if scope == "all" and task == "helper" and model == "joint":
                        take = mask & fresh
                        paired = hits[fresh[mask]].astype(float) - base[fresh[mask]]
                        rows.append(
                            dict(
                                task="ranking",
                                scope="actual",
                                split=split,
                                model=model,
                                ref=ref,
                                n=take.sum(),
                                hits=hits.sum(),
                                old=base.sum(),
                                **bootstrap(d, r[take])(paired),
                            )
                        )
                    rows.append(
                        dict(
                            task=task,
                            scope=scope,
                            split=split,
                            n=len(truth),
                            events=truth.sum(),
                            model=model,
                            ref=ref,
                            loss=err.mean(),
                            hits=hits.sum(),
                            old=base.sum(),
                            **ci(errors(q[ref], truth) - err),
                        )
                    )
        # Conditional responder analysis after scoring all clocks.
        h = np.flatnonzero(fresh)
        code = actor[h]
        truth = target[h, code]
        ci = bootstrap(d, r[h])
        for tag in ("joint", "distance", "motion"):
            for ref in ("masked", "motion", "wrong", "stale", "proximity", "uniform"):
                if tag == ref or (tag != "joint" and ref != "masked"):
                    continue
                a = pairs[tag][h, code]
                z = pairs[ref][h, code]
                u = a / a.sum(1, keepdims=True)
                v = z / z.sum(1, keepdims=True)
                rows.append(
                    dict(
                        task="conditional",
                        scope="fresh",
                        split=split,
                        model=tag,
                        ref=ref,
                        n=len(h),
                        hits=truth[np.arange(len(h)), u.argmax(1)].sum(),
                        old=truth[np.arange(len(h)), v.argmax(1)].sum(),
                        **ci(errors(v, truth) - errors(u, truth)),
                    )
                )


def alarms(d, t, y, plans, target, follow, rows):
    pairs, role = plans["strict"]
    n = len(follow)
    r, seq, tick = t["r"], t["seq"], t["tick"]
    total = role["joint"].sum(1)
    event = t["fresh"]

    def summarize(task, model, score, label, cut, mask):
        ids = first(seq, tick, score, mask & (score >= cut))
        if len(ids) < 10:
            return
        hit = ids[label[ids]]
        rows.append(
            dict(
                task=task,
                model=model,
                cut=cut,
                n=len(ids),
                events=event[ids].sum(),
                available=len(np.unique(seq)),
                possible=len(np.unique(seq[event])),
                openings=y["contact"][ids].sum(),
                early=y["early"][ids].sum(),
                hits=len(hit),
                miss=len(ids) - len(hit),
                estimate=score[ids].mean(),
                precision=label[ids].mean(),
                lead=np.median(t["lead"][hit]) / 64 if len(hit) else np.nan,
                delay=np.median(t["at"][hit]) / 64 if len(hit) else np.nan,
                active=t["alive"][hit].sum(),
                returns=t["answer"][hit].sum(),
                help=t["live_answer"][hit].sum(),
                won=y["win"][hit].sum(),
                **bootstrap(d, r[ids])(label[ids] - score[ids]),
            )
        )

    for cut in (0, 0.03, 0.05, 0.07, 0.1, 0.15):
        summarize("any", "joint", total, event, cut, total >= 0)
        summarize("heard", "joint", total, event, cut, t["reported"])
    for model in ("joint", "direct", "expanded", "proximity", "distance", "motion"):
        score = role[model].max(1)
        hit = follow[np.arange(n), role[model].argmax(1)]
        for cut in (0, 0.01, 0.02, 0.03, 0.04, 0.05):
            summarize("named", model, score, hit, cut, total >= 0)
        if model in pairs:
            joint = pairs[model].reshape(n, -1)
            correct = target.reshape(n, -1)[np.arange(n), joint.argmax(1)]
            for cut in (0, 0.01, 0.02, 0.03):
                summarize("order", model, joint.max(1), correct, cut, total >= 0)
    all_cases = np.ones(n, bool)
    for scope, mask in dict(
        first=all_cases,
        steps=t["reported"],
        team=total >= 0.05,
        strong=total >= 0.10,
        common=(t["heard_now"].sum(1) >= 2),
        named=role["joint"].max(1) >= 0.02,
        baseline=role["direct"].max(1) >= 0.02,
    ).items():
        ids = first(seq, tick, total, mask)
        if len(ids) < 10:
            continue
        ci = bootstrap(d, r[ids])
        for ref in ("direct", "expanded", "proximity", "distance", "motion", "wrong", "unaware"):
            a = role["joint"][ids].argmax(1)
            b = role[ref][ids].argmax(1)
            hit = follow[ids, a]
            old = follow[ids, b]
            rows.append(
                dict(
                    task="fixed",
                    scope=scope,
                    model="joint",
                    ref=ref,
                    n=len(ids),
                    events=event[ids].sum(),
                    hits=hit.sum(),
                    old=old.sum(),
                    miss=len(ids) - hit.sum(),
                    precision=hit.mean(),
                    estimate=role["joint"][ids, a].mean(),
                    changed=(a != b).sum(),
                    added=(hit & ~old).sum(),
                    lost=(old & ~hit).sum(),
                    **ci(hit.astype(float) - old),
                )
            )
    top = role["joint"].argmax(1)
    prior = role["direct"].argmax(1)
    confidence = role["joint"].max(1)
    ids = first(seq, tick, confidence, confidence >= 0.02)
    good = follow[np.arange(n), top]
    for reason, mask in dict(
        switch=good & (prior != top),
        supported=good & t["live_answer"],
        after=good & ~t["alive"],
        wrong=event & ~good,
        solo=y["solo"],
        early=y["early"],
    ).items():
        choices = ids[mask[ids]]
        if not len(choices):
            continue
        h = choices[confidence[choices].argmax()]
        meta = d.iloc[r[h]]
        print(
            reason,
            meta["map"],
            meta["round"],
            tick[h],
            "reports",
            t["team"][h, t["heard_now"][h]] + 1,
            "pick,baseline",
            t["team"][h, top[h]] + 1,
            t["team"][h, prior[h]] + 1,
            "score",
            round(confidence[h], 3),
            "first,reply",
            t["actor"][h] + 1,
            t["helper"][h] + 1,
            "lead/hp/fall/fire/hit",
            *(t[k][h] for k in ("lead", "lag", "fall", "at", "damage")),
            "won",
            y["win"][h],
        )


def revealed(d, t, y, plans, target, rows):
    # Retrospective diagnosis. At the opening exchange reveal the
    # actor, not the eventual helper. Count nonresponses as misses.
    # No referee knowledge of a first gun HP event is assumed for the
    # prospective evaluation. Even membership of this cohort can be
    # unknowable in a real player view.
    pos = t["pos"][:, :, 16, :3]
    gap = norm(pos[:, :, None] - pos[:, MATES])
    r = t["r"]
    incoming = t["victim"] == t["actor"]
    for split, (pair, _) in plans.items():
        for key, mask in dict(
            all=y["contact"], inbound=y["contact"] & incoming, steps=y["contact"] & t["reported"]
        ).items():
            ix = np.flatnonzero(mask)
            a = t["actor"][ix] % 5
            truth = target[ix, a]
            ci = bootstrap(d, r[ix])
            p = {name: z[ix, a] / t["mass"][split][ix, a, None] for name, z in pair.items()}
            chance = p["joint"].sum(1)
            assert ((chance > 0) & (chance < 1)).all()
            hit = np.arange(len(ix))
            pos_order = gap[ix, a].argmin(1)
            correct = truth[hit, p["joint"].argmax(1)]
            closest = truth[hit, pos_order]
            rows.append(
                dict(
                    task="revealed_pick",
                    split=split,
                    scope=key,
                    n=len(ix),
                    events=truth.sum(),
                    model="joint",
                    ref="closest",
                    hits=correct.sum(),
                    old=closest.sum(),
                    **ci(correct.astype(float) - closest),
                )
            )
            for tag in ("masked", "distance", "motion", "wrong", "proximity"):
                base = truth[hit, p[tag].argmax(1)]
                rows.append(
                    dict(
                        task="revealed",
                        split=split,
                        scope=key,
                        n=len(ix),
                        events=truth.sum(),
                        model="joint",
                        ref=tag,
                        hits=correct.sum(),
                        old=base.sum(),
                        **ci(errors(p[tag], truth) - errors(p["joint"], truth)),
                    )
                )
            if split != "strict":
                continue
            top = p["joint"].max(1)
            for cut in (0, 0.10, 0.20, 0.30, 0.40):
                use = top >= cut
                if use.sum() < 10:
                    continue
                good = ix[use & correct]
                delay = t["at"][good] - t["lag"][good]
                rows.append(
                    dict(
                        task="revealed_call",
                        scope=key,
                        cut=cut,
                        n=use.sum(),
                        events=truth[use].sum(),
                        hits=len(good),
                        miss=use.sum() - len(good),
                        lead=(delay >= 32).sum(),
                        active=t["alive"][good].sum(),
                        returns=t["answer"][good].sum(),
                        help=t["live_answer"][good].sum(),
                        precision=correct[use].mean(),
                        estimate=top[use].mean(),
                        delay=np.median(delay) / 64 if len(delay) else np.nan,
                        **bootstrap(d, r[ix[use]])(correct[use] - top[use]),
                    )
                )


def main():
    d, t, y = prepare()
    cues(d, t)
    forms = features(d, t)
    labels(d, t, y)
    plans, target, follow = predict(d, t, y, forms)
    rows = []
    compare(d, t, y, plans, target, follow, rows)
    alarms(d, t, y, plans, target, follow, rows)
    revealed(d, t, y, plans, target, rows)
    pd.DataFrame(rows).to_csv(OUT / "jasperview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
