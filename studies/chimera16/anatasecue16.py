"""Anatase. After a flash, will the first returning shooter connect?

Development spectators only. Start with Tanzanite's initial 5v5 flashes.
At +16, +32 and +64 ticks issue forecasts if the receiving side has not
fired, all ten are alive and play is preplant. Opponents may have fired.
Name the first receiving-side gun user through the next boundary (+32,
+64, +128). None includes ties. Never select clocks by a later response.
Each pop can contribute multiple forecasts but at most one first user.
A single real shot can follow several flashes. Unique scores such a shot
once using its latest qualifying detonation. Series intervals group them.

Primary fixed before fitting. Given a particular player takes the first
shot in the interval, score their predicted probability of damaging any
opponent by gun in the first 32 ticks starting on that shot. Compare
strict conditional Brier with updated aim and positions vs the pop's.
Both models see the same current HP, weapons, flash markers, smoke and
recent emissions. Evaluate risks for every player before any first shot.
Only scoring and training the conditional target select actual shooters.
The held outcome, actual time, number of shots, and opponent hit are
never inputs. Blank means no such damage, irrespective of projectile
count. Spray is a blank with at least three discharges in 32 ticks.
Fit that risk conditional on a blank as a secondary endpoint. A forecast
of no damage is not a judgement on utility or intent. Suppression,
pressure and team calls are unobserved.

A clean opening also requires beating every opponent's first gun damage
since the flash, then living through two seconds after firing or the end
of the round. Other hits include being late or dying. Fit this conditional
on connecting. For prospective scoring multiply all five players' three
outcome probabilities by the same out-of-fold first-shooter forecast.
Sixteen classes retain no action plus all fifteen player/outcome pairs.
Calls are the first eligible forecast per round and threshold. Lead is
from issue, not from detonation. Budget matches retrospective call counts.

For observed calls only, evaluate the pre-shot conditional probability
at the actor who actually fires. Prospective calls instead nominate a
player and outcome before any shot by the receiving side. Alert columns
for lead, follow-up shots and ally damage describe correct calls only.
In Follow, Second counts gun damage by the same shooter 32..63 ticks
from their first shot. Ally and Struck refer to the initial 32 ticks.
Lost uses two seconds from first fire. No restriction on future survival.

Current updates positions, angles and motion from both teams. Frozen
keeps the pop geometry. Receiver and Attacker update only the affected
or throwing team respectively. Facing freezes both teams' view direction.
Plain removes flash-related cues. Markers rotates them within each team.
Advance and Mid project both teams along their most recent headings for
0.5 and 0.25s. Enter projects throwers only. Swing projects receivers only.
Tempo adds Mid to Advance. Prior adds a backward step instead. Team adds
teammate coverage and pressure changes and Elsewhere rotates those cues.
Mixed clocks are probes. Hold the current smoke throughout. The line
estimates use static walls and smoke ellipsoids. Durations are demo
reports, not a direct observation of perception. The strict training
panel excludes both teams, the event and map. Teams allows map overlap,
Maps holds out just the map. Gains lower Brier. Intervals resample whole
series holding predictions fixed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from dioptasecue16 import strata
from fusehunt16 import fit
from garnetcue16 import stats
from history16 import OUT
from irokocue16 import logistic
from onyxcue16 import alerts
from peonycue16 import slot
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from spodumenecue16 import features
from startcover16 import clouds, obscured
from tanzanitecue16 import data


def clocks():
    init = data()
    with np.load(OUT / "popgrid-local.npz") as g:
        row = np.searchsorted(g["r"] * 10**7 + g["tick"], init["r"] * 10**7 + init["tick"])
        for k in ("r", "tick", "who"):
            np.testing.assert_array_equal(g[k][row], init[k])
        offsets = g["offsets"]
        x = g["x"][row]
        present = g["present"][row]
    grid = np.array([5, 6, 7])
    ages = offsets[grid]
    np.testing.assert_array_equal(ages, [16, 32, 64])
    okay = (
        (init["delay"][:, None] > ages)
        & (x[:, grid][:, :, :, 5] > 0).all(2)
        & ~(x[:, grid][:, :, :, 13] > 0).any(2)
        & present[:, grid].all(2)
    )
    src, step = np.where(okay)
    k = grid[step]
    age = offsets[k]
    end = offsets[k + 1]
    q = np.arange(len(src))
    m = x[
        src[:, None],
        np.c_[
            np.zeros_like(src),
            np.ones_like(src),
            np.full_like(src, 2),
            np.full_like(src, 3),
            np.full_like(src, 4),
            k - 1,
            k,
        ],
    ].copy()
    # Step expects a quarter second velocity. Compress the half-second
    # displacement into its final quarter at the last issue time only.
    last = age == 64
    m[last, 5, :, :2] = 0.5 * (m[last, 5, :, :2] + m[last, 6, :, :2])
    first = init["delay"][src]
    assert (first > age).all()
    shot = init["shot"][src]
    match = shot == first[:, None]
    observed = (first <= end) & (match.sum(1) == 1)
    actor = match.argmax(1)
    y = match & observed[:, None]
    key = init["i"][src]
    chosen = key[q, actor]
    frame = init["frame"].iloc[src].reset_index(drop=True)
    frame.seconds = frame.seconds + age / 64
    r = init["r"][src]
    pop = init["tick"][src]
    prior = init["prior"][src].copy()
    # Events used as predictors end at the read. Labels allow a full
    # 32 ticks after even a final shot at +128. Keep short round misses.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    idx = np.arange(len(r))
    start, stop = np.searchsorted(raw[:, 0], [r, r + 1])
    n = stop - start
    a = np.repeat(idx, n)
    pos = np.arange(len(a)) + (stop - n.cumsum())[a]
    dt = raw[pos, 1] - pop[a]
    select = (dt > 0) & (dt <= 192)
    _, _, i, j, gun, kind, amount = raw[pos[select]].T
    a = a[select]
    dt = dt[select]
    history = dt <= age[a]
    gunshot = (i >= 0) & (gun > 0) & (kind == 2)
    hurt = (i >= 0) & (j >= 0) & (gun > 0) & (kind == 0) & (amount > 0) & (i // 5 != j // 5)
    for channel, signal in enumerate([gunshot, (kind == 3) & (i >= 0)]):
        use = history & signal
        np.add.at(prior[:, :, channel], (a[use], i[use]), 1)
    assert not prior[q[:, None], key, 0].any()
    shooter = i == chosen[a]
    window = (dt >= first[a]) & (dt < first[a] + 32) & observed[a]
    allies = (i // 5 == chosen[a] // 5) & ~shooter
    attack = j // 5 == chosen[a] // 5
    count = np.bincount(a[window & shooter & gunshot], minlength=len(r))
    assert np.array_equal(observed, count > 0)
    values = []
    for use in (window & shooter, window & allies, attack, (j == chosen[a]) & window):
        hit = hurt & use
        hinge = np.full(len(r), 999)
        np.minimum.at(hinge, a[hit], dt[hit])
        values.append(hinge)
    out, aid, against, received = values
    later = hurt & shooter & observed[a] & (dt >= first[a] + 32) & (dt < first[a] + 64)
    delay_hit = np.bincount(a[later], minlength=len(r)) > 0
    target = np.full(len(r), -1)
    valid = hurt & window & shooter & (dt == out[a])
    target[a[valid]] = j[valid]
    damage = out < 999
    blank = observed & ~damage
    die = init["death"][src, actor]
    lost = observed & (die <= first + 128)
    good = damage & (out < against) & ~lost
    labels = np.stack([blank, damage & ~good, good], axis=1)
    assert np.array_equal(labels.sum(1), observed)
    assert np.unique(src[observed]).size == observed.sum()
    unique = np.zeros(len(r), bool)
    active = np.flatnonzero(observed)
    newest = active[np.argsort(first[active], kind="stable")]
    _, idx = np.unique(np.c_[r[newest], pop[newest] + first[newest], chosen[newest]], axis=0, return_index=True)
    unique[newest[idx]] = True
    print(
        "clocks",
        len(r),
        "episodes",
        len(np.unique(r)),
        "first",
        observed.sum(),
        "distinct",
        unique.sum(),
        "labels",
        labels.sum(0),
        flush=True,
    )
    return dict(
        frame=frame,
        x=m,
        r=r,
        tick=pop + age,
        pop=pop,
        group=init["group"][src],
        plans=init["plans"],
        a=q,
        age=age,
        end=end,
        i=key,
        j=init["j"][src],
        opp=init["opp"][src],
        prior=prior,
        who=init["who"][src],
        fresh=init["fresh"][src],
        fire=y,
        observed=observed,
        actor=actor,
        chosen=chosen,
        labels=labels,
        first=first,
        count=count,
        received=received,
        out=out,
        aid=aid,
        against=against,
        target=target,
        damage=damage,
        blank=blank,
        spray=blank & (count >= 3),
        later=delay_hit,
        good=good,
        die=die,
        lost=lost,
        win=init["win"][src],
        unique=unique,
    )


def design(z):
    views = features(z)
    q, i, j, age, x, prior = (z[k] for k in ["a", "i", "j", "age", "x", "prior"])

    def layer(*args):
        return np.stack(np.broadcast_arrays(*args), 2)

    def own(v):
        return v[q[:, None], i]

    def rival(v):
        return v[q[:, None], j]

    def join(*args):
        return np.concatenate(args, axis=2)

    last = x[:, 6]
    emitted = prior[:, :, 0] > 0
    status = layer(
        (age == 16)[:, None],
        (age == 64)[:, None],
        rival(emitted).sum(1)[:, None],
        rival(prior[:, :, 1]).sum(1)[:, None] / 10,
        own(last[:, :, 6]) / 100,
        own(x[:, 4, :, 5] - last[:, :, 5]) / 100,
    )
    forms = {
        k: join(status, views[k])
        for k in ["current", "advance", "reverse", "frozen", "receiver", "attacker", "facing", "markers", "plain"]
    }
    # Relative alignment on a specific adversary. Compare a potential
    # backup lane to a fellow receiver getting pressured elsewhere.
    actual = z["geo"]["current"]
    old = z["geo"]["frozen"]
    proj = z["geo"]["advance"]
    friendly = own(last[:, :, 14])
    active = own((last[:, :, 8] > 0) & (last[:, :, 9] == 0) & (last[:, :, 14] == 0))
    target = rival(emitted)
    threats = actual[8]
    aim = actual[7]
    prior_aim = old[7]
    ready = aim * active[:, :, None]
    enemy_ready = rival((last[:, :, 8] > 0) & (last[:, :, 9] == 0) & (last[:, :, 14] == 0))
    danger = threats * enemy_ready[:, None]
    teammates = ~np.eye(5, dtype=bool)

    def support(m):
        return (teammates[None, :, :, None] * m[:, None, :, :]).max(2)

    allies = support(ready)
    extra = layer(
        (aim * target[:, None]).max(2),
        (aim - prior_aim).max(2),
        (danger * (1 - allies)).max(2),
        (aim * allies).max(2),
        (danger * allies).max(2),
        (proj[7] * support(proj[7])).max(2),
        (threats * (friendly > 1.1)[:, :, None]).max(2),
        (target[:, None] * proj[7]).max(2),
    )
    forms["team"] = join(forms["advance"], extra)
    forms["elsewhere"] = join(forms["advance"], np.roll(extra, 1, axis=1))
    return forms


def fit_quality(x, y, train, actor, test):
    # Train on actual responders. Test every possible responder without
    # knowing whether, when or where the first shot will occur.
    pos = x[train, actor[train]].astype(float)
    v = x[test].reshape(-1, x.shape[-1]).astype(float)
    mu = pos.mean(0)
    sd = pos.std(0).clip(min=0.05)

    def scale(a):
        return np.c_[np.ones(len(a)), np.clip((a - mu) / sd, -5, 5)]

    if not y[train].any() or y[train].all():
        return np.full((len(v) // 5, 5), (y[train].sum() + 1) / (len(pos) + 2))
    coeff = logistic(scale(pos), y[train], penalty=32)
    return expit(scale(v) @ coeff).reshape(-1, 5)


def train_all(z, forms):
    g = z["group"]
    n = len(g)
    actor = z["actor"]
    bank = {}
    x = forms["advance"]
    rows = np.repeat(np.arange(n), 5)
    for split, plans in z["plans"].items():
        methods = (
            list(forms)
            if split == "strict"
            else [
                "frozen",
                "current",
                "attacker",
                "receiver",
                "facing",
                "advance",
                "markers",
                "plain",
                "reverse",
                "mid",
                "enter",
                "swing",
                "tempo",
            ]
        )
        pred = {k: np.zeros((n, 5, 4)) for k in methods}
        gate = np.zeros((n, 5))
        for a, b in plans:
            train = a[g]
            test = b[g]
            assert train.any() and not (train & test).any() and not gate[test].any()
            if not test.any():
                continue
            gate[test] = fit(x.reshape(-1, x.shape[2]), z["fire"].reshape(-1, 1), rows, train, test).reshape(-1, 5)
            for key in methods:
                p = fit_quality(forms[key], z["damage"], train & z["observed"], actor, test)
                q = fit_quality(forms[key], z["good"], train & z["damage"], actor, test)
                h = fit_quality(forms[key], z["spray"], train & z["blank"], actor, test)
                pred[key][test] = np.stack([1 - p, p * (1 - q), p * q, (1 - p) * h], axis=2)
        assert (gate > 0).all() and (gate.sum(1) < 1).all()
        for p in pred.values():
            assert np.allclose(p[:, :, :3].sum(2), 1) and (p[:, :, 3] <= p[:, :, 0]).all()
        bank[split] = (gate, pred)
        print(split, "done", flush=True)
    return bank


def results(z, bank):
    rows = []
    frame = z["frame"]
    a = z["a"]
    i = z["actor"]
    view = z["x"][a, 6, z["chosen"], 14]
    age = z["age"]
    first = z["observed"]
    early = z["first"] - age
    fresh = z["fresh"][a, z["chosen"]]
    choices = {
        "responders": first,
        "unique": z["unique"],
        "pop16": first & (age == 16),
        "pop32": first & (age == 32),
        "pop64": first & (age == 64),
        "marked": first & fresh,
        "current": first & (view > 1.1),
        "partner": first & (view == 0) & ~fresh,
        "lead16": first & (early >= 16),
        "lead32": first & (early >= 32),
        "quiet": first & (z["prior"][:, :, 0].sum(1) == 0),
    }
    all_ = np.ones(len(i), bool)
    comps = [
        ("current", "frozen"),
        ("current", "receiver"),
        ("current", "attacker"),
        ("receiver", "frozen"),
        ("attacker", "frozen"),
        ("current", "facing"),
        ("current", "markers"),
        ("current", "plain"),
        ("advance", "current"),
        ("advance", "frozen"),
        ("advance", "enter"),
        ("advance", "swing"),
        ("enter", "current"),
        ("swing", "current"),
        ("mid", "current"),
        ("mid", "back"),
        ("tempo", "advance"),
        ("tempo", "frozen"),
        ("tempo", "current"),
        ("tempo", "prior"),
        ("advance", "reverse"),
        ("team", "advance"),
        ("team", "elsewhere"),
    ]
    for split, (gate, pred) in bank.items():
        for key, other in comps:
            if key not in pred or other not in pred:
                continue
            l = pred[key]
            r = pred[other]
            pl = l[a, i]
            pr = r[a, i]
            for test, truth, p, q in [
                ("damage", z["damage"], 1 - pl[:, 0], 1 - pr[:, 0]),
                ("clean", z["good"], pl[:, 2], pr[:, 2]),
                ("spray", z["spray"], pl[:, 3], pr[:, 3]),
                ("profile", z["labels"], pl[:, :3], pr[:, :3]),
                (
                    "prospective",
                    z["fire"][:, :, None] * z["labels"][:, None, :],
                    gate[:, :, None] * l[:, :, :3],
                    gate[:, :, None] * r[:, :, :3],
                ),
            ]:

                def err(prob, y=truth):
                    loss = np.square(prob - y).reshape(len(a), -1).sum(1)
                    if y.ndim == 3:
                        loss += np.square(prob.sum((1, 2)) - y.sum((1, 2)))
                    return loss

                left = err(p)
                right = err(q)
                masks = choices if test != "prospective" else {"all": all_}
                for tag, m in masks.items():
                    if tag not in ("responders", "all") and (
                        test not in ("damage", "spray")
                        or not (key in ("current", "tempo", "advance") and other == "frozen")
                    ):
                        continue
                    if m.sum() < 10:
                        continue
                    delta = right[m] - left[m]
                    rows.append(
                        dict(
                            test=test,
                            split=split,
                            subset=tag,
                            model=key,
                            ref=other,
                            n=m.sum(),
                            events=truth[m].sum(),
                            rate=truth[m].sum() / m.sum(),
                            expected=p[m].sum() / m.sum(),
                            err=left[m].mean(),
                            prev=right[m].mean(),
                            gain=delta.mean(),
                            **stats(frame[m], delta),
                        )
                    )
    return rows


def pressure(z, forms):
    # Move one side at a time for half a second. Hold the crosshair
    # orientation fixed in world coordinates, and test the quarter-second
    # joint location too. All these probes use the current smoke.
    fields = clouds(z["frame"])
    a, i, j, opp, x = [z[k] for k in ("a", "i", "j", "opp", "x")]
    now = x[:, 6]
    shift = (now[:, :, :2] - x[:, 5, :, :2]) * 2
    shift *= np.minimum(1, 125 / np.linalg.norm(shift, axis=2).clip(min=1))[:, :, None]
    moves = dict(enter=shift * (~opp[:, :, None]), swing=shift * opp[:, :, None], mid=shift * 0.5, back=shift * (-0.5))
    positions = {k: now.copy() for k in moves}
    lines = {k: np.zeros((len(a), 5, 5), bool) for k in moves}
    for name, ix in z["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r = np.repeat(ix, 25)
        k = np.tile(np.repeat(np.arange(5), 5), len(ix))
        l = np.tile(np.arange(5), len(ix) * 5)
        u = i[r, k]
        v = j[r, l]
        torso0 = now[ix, :, :3].copy()
        torso0[:, :, 2] += 45 - 14 * now[ix, :, 11]
        for key, step in moves.items():
            p = positions[key]
            dest = torso0.copy()
            dest[:, :, :2] += step[ix]
            free = clear(scene, torso0.reshape(-1, 3), dest.reshape(-1, 3)).reshape(-1, 10)
            p[ix, :, :2] += step[ix] * free[:, :, None]
            eye = p[r, u, :3].copy()
            eye[:, 2] += 64 - 18 * p[r, u, 11]
            torso = p[r, v, :3].copy()
            torso[:, 2] += 45 - 14 * p[r, v, 11]
            head = p[r, v, :3].copy()
            head[:, 2] += 64 - 18 * p[r, v, 11]
            lines[key][ix] = (
                (clear(scene, eye, torso) | clear(scene, eye, head)) & ~obscured(fields, r, eye, torso)
            ).reshape(-1, 5, 5)
        del mesh, scene, tri

    def block(k):
        theta = degrees(positions[k])
        line = lines[k]
        near = theta[a[:, None, None], i[:, :, None], j[:, None, :]]
        back = theta[a[:, None, None], j[:, None, :], i[:, :, None]]
        dot = np.exp(-near / 14)
        reverse = np.exp(-back / 14)
        return np.stack(
            [
                line.any(2),
                (dot * line).max(2),
                (reverse * line).max(2),
                (dot * line * (1 - reverse)).max(2),
                dot.max(2),
            ],
            axis=2,
        )

    z["lines"] = lines
    for key in moves:
        forms[key] = np.concatenate([forms["current"], block(key)], 2)
    forms["tempo"] = np.concatenate([forms["advance"], block("mid")], 2)
    forms["prior"] = np.concatenate([forms["advance"], block("back")], 2)
    return forms


def detail(z, p, k, label, joint):
    rec = z["frame"].iloc[k]
    i = z["actor"][k]
    s = z["chosen"][k]
    print(
        label,
        rec.demo,
        rec["round"],
        "r",
        z["r"][k],
        "pop",
        z["pop"][k],
        "read",
        z["tick"][k],
        "owner",
        slot(z["who"][k]),
        "actual",
        slot(s),
        "flash",
        np.round(z["x"][k, [4, 6], s, 14], 2),
        "p_effect",
        np.round(p["advance"][k, i], 3),
        "p_hp",
        np.round([1 - p[j][k, i, 0] for j in ["frozen", "current", "advance"]], 3),
        "gate",
        round(joint, 3),
        "shot",
        z["first"][k],
        "lead",
        z["first"][k] - z["age"][k],
        "bullets",
        z["count"][k],
        "hit",
        z["out"][k],
        "target",
        slot(z["target"][k]) if z["target"][k] >= 0 else None,
        "enemy",
        z["against"][k],
        "received",
        z["received"][k],
        "help",
        z["aid"][k],
        "die",
        z["die"][k],
        "won",
        z["win"][k],
    )
    for name in ("frozen", "current", "advance"):
        m = z["geo"][name]
        print(name, m[0][k, i].astype(int), np.round(m[3][k, i], 1), np.round(m[4][k, i], 1))


def alerts_table(z, source):
    gate, p = source
    a = z["a"]
    observed = z["observed"]
    frame = z["frame"]
    lead = z["first"] - z["age"]
    rows = []
    for model in ("frozen", "current", "advance", "tempo"):
        prob = p[model]
        for name, amount, outcome in [
            ("blank", prob[:, :, 0], z["blank"]),
            ("spray", prob[:, :, 3], z["spray"]),
            ("damage", 1 - prob[:, :, 0], z["damage"]),
            ("clean", prob[:, :, 2], z["good"]),
        ]:
            # Scores among known first shooters, then a genuine forecast
            # of which player will shoot first and with what effect.
            for cohort in ("observed", "prospective"):
                if cohort == "observed":
                    keep = observed
                    called = z["actor"]
                    levels = (0.5, 0.7, 0.8)
                else:
                    keep = np.ones(len(a), bool)
                    called = (amount * gate).argmax(1)
                    levels = (0.1, 0.2, 0.35, 0.5)
                base = amount if cohort == "observed" else amount * gate
                score = base[a, called]
                player = z["fire"][a, called]
                truth = player & outcome
                top = np.zeros(z["r"].max() + 1)
                np.maximum.at(top, z["r"][keep], score[keep])
                budget = np.partition(top, -75)[-75]
                for level in (*levels, budget):
                    m = alerts(z, 0, keep & (score >= level), score)
                    if len(m) < 7:
                        continue
                    ix = m[truth[m]]
                    error = truth[m] - score[m]
                    rows.append(
                        dict(
                            test=name,
                            subset=cohort + ("_75" if level == budget else ""),
                            split="strict",
                            model=model,
                            n=len(m),
                            events=len(ix),
                            rate=truth[m].mean(),
                            expected=score[m].mean(),
                            level=level,
                            gain=error.mean(),
                            wrong=(observed[m] & ~player[m]).sum(),
                            none=(~observed[m]).sum(),
                            burst=(z["count"][ix] >= 3).sum(),
                            lost=z["lost"][ix].sum(),
                            support=(z["aid"][ix] < 999).sum(),
                            later=z["later"][ix].sum(),
                            lead=np.median(lead[ix]) / 64 if len(ix) > 0 else np.nan,
                            quarter=(lead[ix] >= 16).sum(),
                            half=(lead[ix] >= 32).sum(),
                            **stats(frame.iloc[m], error),
                        )
                    )
                    if (
                        level == budget
                        and cohort == "prospective"
                        and model == "advance"
                        and name in ("blank", "spray", "clean")
                    ):
                        c = called[m]
                        assigned = gate[m, c]
                        before = p["frozen"][m, c, {"blank": 0, "clean": 2, "spray": 3}[name]]
                        rank = np.argsort(-((amount[m, c] - before) * assigned))
                        for tag, use in [
                            ("right", truth),
                            ("wrong_effect", player & ~outcome),
                            ("long", truth & (lead >= 16)),
                        ]:
                            which = m[rank][use[m[rank]]]
                            if len(which):
                                k = which[0]
                                detail(z, p, k, name + "_" + tag, gate[k, called[k]])
    return rows


def contrast(z, p):
    # Pair first shooters only. All cover and range variables are prefix
    # estimates. This comparison is conditioned on firing, with selection
    # by health, timing and the unmeasured decision to fire.
    q = z["a"]
    slot0 = z["actor"]
    who = z["chosen"]
    a = (q, slot0)
    after = z["x"][q, 6, who]
    current = z["geo"]["current"]
    advance = z["geo"]["advance"]
    hidden = ~current[0][a].any(1)
    danger = current[1][a].any(1)
    front = current[3][a].min(1)
    close = current[2][a].min(1)
    enemy = np.where(current[1][a], current[4][a], 180).min(1)
    ready = (after[:, 8] > 0) & (after[:, 9] == 0)
    marker = after[:, 14] > 1.1
    corridor = advance[0][a].any(1)
    predicted = advance[7][a].max(1)
    exposure = z["lines"]["enter"][a].any(1)
    pushed = z["lines"]["swing"][a].any(1)
    signal = z["prior"][:, :, 0].sum(1) > 0
    # The rival can have fired before the receiver's first discharge.
    tasks = dict(
        damage=z["damage"],
        blank=z["blank"],
        spray=z["spray"],
        late_hit=z["blank"] & z["later"],
        clean=z["good"],
        aid=z["aid"] < 999,
        rescued=z["blank"] & (z["aid"] < 999),
        lost=z["lost"],
        trouble=z["lost"] & z["blank"],
        win=z["win"],
        residual=z["damage"] - (1 - p["current"][q, slot0, 0]),
    )
    common = np.c_[np.digitize(close, [500, 900]), front < 15, marker, z["age"] == 64]
    rows = []
    for name, subset, take, mat in [
        ("opening", hidden & ready, corridor, common),
        ("opening_quiet", hidden & ready & ~signal, corridor, common),
        ("accurate", hidden & ready, predicted > np.exp(-1), common),
        ("only_opponent", hidden & ready & ~pushed, exposure, common),
        ("only_receiver", hidden & ready & ~exposure, pushed, common),
        (
            "long_report",
            ready & (marker | (after[:, 14] == 0)),
            marker,
            np.c_[common[:, :2], common[:, 3], hidden, corridor],
        ),
        ("under_fire", ready, signal, np.c_[common, hidden, enemy < 15]),
        ("away", ready & ~danger, front > 20, np.c_[common[:, [0, 2, 3]], hidden, corridor]),
    ]:
        idx = np.flatnonzero(z["observed"] & subset)
        if not take[idx].any():
            continue
        rows += strata(z, idx, mat[idx], tasks, [(name, take)])
    return rows


def follow(z):
    # Retrospective context. A miss in the scoring window need not
    # indicate an unsuccessful continuation. Second measures a firearm
    # connection in the following 32 ticks regardless of any earlier hit.
    rows = []
    for base, keep in [("all", z["observed"]), ("unique", z["unique"])]:
        for label, part in [
            ("blank", z["blank"]),
            ("single_or_pair", z["blank"] & ~z["spray"]),
            ("burst", z["spray"]),
            ("damage", z["damage"]),
            ("clean", z["good"]),
        ]:
            m = keep & part
            for key, y in [
                ("second", z["later"]),
                ("ally", z["aid"] < 999),
                ("lost", z["lost"]),
                ("win", z["win"]),
                ("struck", z["received"] < 999),
            ]:
                values = y[m].astype(float)
                rows.append(
                    dict(
                        test=key,
                        split="descriptive",
                        model=label,
                        subset="follow_" + base,
                        n=m.sum(),
                        events=values.sum(),
                        rate=values.mean(),
                        **stats(z["frame"][m], values),
                    )
                )
    return rows


def main():
    z = clocks()
    forms = pressure(z, design(z))
    bank = train_all(z, forms)
    rows = results(z, bank) + follow(z)
    rows.extend(alerts_table(z, bank["strict"]))
    rows.extend(contrast(z, bank["strict"][1]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "anatasecue.csv", float_format="%.10f", index=False)
    print(
        table.loc[
            (table.split == "strict") & (table.subset == "responders") & (table.test == "damage"),
            ["model", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
