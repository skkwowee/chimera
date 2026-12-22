"""Citrine. Lateral reactions at Beryl's no-screen team pauses.

Primary. At 32 ticks after a gun kill, forecast yaw sign over the next
16 ticks. Evaluate on living players with one lateral quadrant across
all anonymous reports in the latest 16 ticks. Actual adds signed
quadrants to timing and unsigned flags for the same player. Fit on
all Beryl candidates. Predict absolute yaw sign instead of fitting
on an outcome aligned to the cue. The +1 sign denotes left. A turn
requires 12..150 degrees. Lateral movement requires >=20 units in the
pause heading frame. Brake requires >=30 units the preceding 16 ticks
and <=12 units the next. Dead or unavailable at the endpoint counts
as no qualifying action. Do not filter on future activity.

Turn_contact requires the same listener gain the team's first unique
estimated screen strictly after the 16-tick turn, sampled every eight
ticks at +24..96. Turn_success further requires the Beryl criterion of
fire, damage to an opponent in that sample and survival through one
second from that sample or earlier round end. Prior gunfire does not
disqualify these events. Late calls additionally flag cases meeting
the Beryl one second warning test. Movement changes are associations.
Cue direction is relative to pause yaw, so pretrends are descriptive
only. No screen now does not preclude a continuing engagement.
Beryl estimates nearby anonymous step and gun reports, not perception,
identity or intent. Friendly telemetry sharing assumed. No hidden
opponents as predictor inputs.

Reconstruct first-screen bearings for outcomes only. Reveal counts a
single enemy at that sample 15..150 degrees off the original yaw from
the observer's updated position. It need not be the emitter. Side_reveal
requires 45..150 degrees. Follow requires a turn to the reveal side.
Quiet requires no screen or own discharge during observed history.
New requires no report in the older 16 ticks. Settled adds to quiet
that none of four observed yaw increments exceeds five degrees.
Trend is toward-minus-away net change relative to ticks 0..16,
not a causal contrast. Earlier points to this baseline in trend and
to acquisition during the response period in follow. Step and gun
subsets require only that channel in the latest 16 ticks.

Ridge penalty 50 for signs, clip and renormalize. Timing retains
Beryl motion, static probes, anonymous timing, unsigned features and
teammate summaries. Actual adds signs, older substitutes ticks 1..16,
peer cycles reports, rotated shifts quadrants 90 degrees. Spatial adds
Beryl's directional controls to timing, augmented then adds signs.
Lift compares reference minus model summed Brier over three classes
or ordinary Brier on binary outcomes. Report toward rates on signed
subsets and either direction for all. Already denotes a qualifying turn toward the cue in the prior
16 ticks. At a fixed first call compare timing-only on that same
listener. Excluding an ongoing turn does not exclude smaller motions.
First per round and side at a
threshold with gain observed minus predicted. Among correct responses
count subsequent contact strictly after that response window.

Refresh separately uses active rounds with no more deaths or estimated
team acquisition through the first 16 further ticks, listener still
alive. Compare stale pre-action, updated body and signed motion, and
interactions with report side (matched, swapped or stale). Binary
logistic regression with penalty 10. Gains for refreshed slices use
observed minus predicted. Strict blocks both teams, map and event.
Teams permits map overlap, maps holds out map alone. Fixed-prediction
bootstrap by series. Secondary analyses exploratory. Ticks 64 Hz,
printed slots one-based, missing slot zero, absent time 999.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinebank16 import load
from history16 import OUT, development
from rotateroute16 import bootstrap
from varisciteview16 import logistic, ridge


def sidechange(v, w):
    yaw = np.deg2rad(w[:, 3] - v[:, 3])
    rel = np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return np.sign(rel).astype(int) * (np.abs(rel) >= 12) * (np.abs(rel) <= 150)


def norm(x):
    return np.linalg.norm(x[:, :2], axis=1)


def signs(q):
    flags = q.reshape(len(q), -1, 4).any(1)
    return (flags[:, 1].astype(int) - flags[:, 3]) * (flags.sum(1) == 1)


def acquisition(d, z):
    # Outcome-only geometry. Recover which way the opponent was from
    # the observer at the future sample, relative to the pause yaw.
    from perception16 import frame
    from recoverfield16 import rays

    r = z["r"]
    g = z["g"]
    i = z["slot"]
    candidate = np.flatnonzero(z["name"][g] == i)
    lead = z["lag"][g[candidate]]
    who = i[candidate]
    h = g[candidate]
    chunks = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            chunks.append((f["kills"][:, :2], f["x"][:, 8:]))
    ix = pd.MultiIndex.from_arrays(np.concatenate([u[0] for u in chunks]).T)
    use = ~ix.duplicated(keep=False)
    pos = ix[use].get_indexer(pd.MultiIndex.from_arrays([r[h], z["tick"][h] - 32]))
    assert pos.min() >= 0
    grid = np.concatenate([u[1] for u in chunks])[use][pos, lead // 8 - 1]
    clock = (np.rint(z["x"][candidate, 4] * 90 * 64) + lead) / 64
    wall, smoke = rays(d.iloc[r[h]].reset_index(drop=True), grid, clock)
    rows = np.arange(len(h))
    view = wall & ~smoke & frame(grid, grid[..., 10] > 0)[1] & (grid[:, :, 14, None] <= 0)
    rivals = (np.arange(10)[None, :] // 5 != who[:, None] // 5) & view[rows, who]
    assert rivals.any(1).all()
    vector = grid[:, :, :2] - grid[rows, who, None, :2]
    bearing = np.arctan2(vector[:, :, 1], vector[:, :, 0]) - np.deg2rad(z["past"][candidate, 4, None, 3])
    angle = np.rad2deg(np.arctan2(np.sin(bearing), np.cos(bearing)))

    def label(minimum):
        # Ambiguity if more than one opponent appears at once.
        cls = np.sign(angle).astype(int) * ((np.abs(angle) >= minimum) & (np.abs(angle) <= 150) & rivals)
        result = np.zeros(len(i), int)
        result[candidate] = np.where((rivals.sum(1) == 1) & (lead > 16), cls.sum(1), 0)
        return result

    return label(15), label(45)


def prepare(d, z):
    g, i = z["g"], z["slot"]
    r = z["r"]
    chunks = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            chunks.append((f["kills"][:, :2], f["x"][:, [7, 9, 11]]))
    ix = pd.MultiIndex.from_arrays(np.concatenate([u[0] for u in chunks]).T)
    use = ~ix.duplicated(keep=False)
    pos = ix[use].get_indexer(pd.MultiIndex.from_arrays([r, z["tick"] - 32]))
    assert pos.min() >= 0
    track = np.concatenate([u[1] for u in chunks])[use][pos[g], :, i]
    hist = z["past"]
    np.testing.assert_array_equal(track[:, 0], hist[:, -1])
    start, prior, now = hist[:, 0], hist[:, 2], hist[:, 4]
    facing = np.deg2rad(now[:, 3])

    def lateral(v):
        return np.cos(facing) * v[:, 1] - np.sin(facing) * v[:, 0]

    def move(v):
        delta = lateral(v)
        return np.sign(delta).astype(int) * (np.abs(delta) >= 20)

    prev = now - prior
    recent = norm(prev) >= 30
    q = z["cue"]
    active = q[:, :, :2]
    stale = q[:, :, 2:]
    a = signs(active)
    old = signs(stale)
    isolated = (a != 0) & ~stale.any((1, 2, 3))
    both = active.any((2, 3))
    step = (a != 0) & both[:, 0] & ~both[:, 1]
    gun = (a != 0) & both[:, 1] & ~both[:, 0]
    z.update(
        sign=a,
        old=old,
        prior=sidechange(start, prior),
        before=sidechange(prior, now),
        prior_move=move(prior - start),
        before_move=move(now - prior),
        recent=recent,
    )
    still = ~z["screens"].any(1) & (z["x"][:, 13] == 0)
    z["groups"] = dict(
        lateral=a != 0,
        step=step,
        gun=gun,
        new=isolated,
        new_step=isolated & step,
        new_gun=isolated & gun,
        quiet=still & (a != 0),
        quiet_new=still & isolated,
        quiet_step=still & step,
        quiet_gun=still & gun,
        both=(a != 0) & both.all(1),
        disagreement=(a != 0) & (a == -old),
        all=g >= 0,
    )

    def action(k):
        later = track[:, k]
        ok = (later[:, 5] > 0) & (np.linalg.norm(later[:, :3], axis=1) > 1)
        return sidechange(now, later) * ok, move(later - now) * ok, ok

    turn, slide, valid = action(1)
    yaw, strafe, _ = action(2)
    brake = recent & valid & (norm(track[:, 1] - now) <= 12)
    observer = z["name"][g] == i
    later = observer & (z["lag"][g] > 16)
    ok = later & z["target_survive"][g]
    z["later_pose"] = track[:, 1]
    z["valid"] = valid
    z["outcome"] = dict(
        turn=turn,
        yaw=yaw,
        slide=slide,
        strafe=strafe,
        brake=brake,
        contact=later,
        turn_contact=turn * later,
        turn_success=turn * ok,
        move_contact=slide * later,
    )
    reveal, side_reveal = acquisition(d, z)
    z["outcome"].update(reveal=reveal, side_reveal=side_reveal, follow=reveal * (reveal == turn))
    angular = np.rad2deg(np.arccos(np.clip(z["x"][:, 20:24], -1, 1)))
    z["groups"]["settled"] = (a != 0) & (angular.max(1) < 5) & still
    z["groups"]["onset"] = (a != 0) & active[:, :, 0].any((1, 2)) & ~q[:, :, 1:].any((1, 2, 3))
    z["groups"]["earlier_bin"] = (
        (a != 0) & active[:, :, 1].any((1, 2)) & ~active[:, :, 0].any((1, 2)) & ~stale.any((1, 2, 3))
    )
    drift = np.c_[
        sidechange(start, prior),
        sidechange(prior, now),
        lateral(prev) / 60,
        lateral(prior - start) / 60,
        recent,
        norm(prev) / 60,
        norm(prior - start) / 60,
    ]

    def code(bits):
        simple = signs(bits)
        separated = np.c_[signs(bits[:, 0]), signs(bits[:, 1])]
        return np.c_[
            simple,
            separated,
            signs(bits[:, :, 0]),
            signs(bits[:, :, 1]),
            simple * still,
            simple * recent,
            simple * isolated,
            simple * (z["x"][:, 3] > 0),
        ]

    info = code(active)
    p = z["peer"]
    n = z["size"]
    begin = n.cumsum() - n
    body = np.c_[z["form_timing"], drift, np.abs(info)]
    shared = np.c_[
        np.add.reduceat(body[:, 3:14], begin, axis=0) / n[:, None],
        np.add.reduceat(np.abs(info[:, :3]), begin, axis=0) / n[:, None],
    ]
    common = np.c_[body, shared[g]]
    variants = dict(
        timing=common,
        actual=np.c_[common, info],
        older=np.c_[common, code(stale)],
        rotated=np.c_[common, code(np.roll(active, 1, axis=-1))],
        peer=np.c_[common, code(active[p])],
        step=np.c_[common, code(active & np.array([1, 0], bool)[None, :, None, None])],
        gun=np.c_[common, code(active & np.array([0, 1], bool)[None, :, None, None])],
    )
    strong = np.c_[z["form_full"], drift, np.abs(info), shared[g]]
    variants.update(spatial=strong, augmented=np.c_[strong, info])
    print("groups", [(k, v.sum()) for k, v in z["groups"].items()], flush=True)
    return variants


def predict(d, z, forms):
    g, r = z["g"], z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(demo, return_index=True, return_inverse=True)
    folds = {}
    for split in ("strict", "teams", "maps"):
        tr, te = z["train_" + split], z["test_" + split]
        assert np.array_equal(tr[:, ix[b]], tr) and np.array_equal(te[:, ix[b]], te)
        folds[split] = list(zip(tr[:, ix], te[:, ix], strict=True))
    # Regress plus and minus masses jointly on all development listeners.
    truth = z["outcome"]
    signed = [k for k in truth if truth[k].dtype != bool]
    binary = [k for k in truth if truth[k].dtype == bool]
    y = np.column_stack([truth[k] == j for k in signed for j in [-1, 1]] + [truth[k] for k in binary]).astype(float)
    result = {split: {} for split in folds}
    for name, x in forms.items():
        fit = ridge(x, y, g >= 0, b[g], folds, 50, True)
        for split, p in fit.items():
            p = p.clip(0, 1)
            out = {}
            for j, k in enumerate(signed):
                q = p[:, 2 * j : 2 * j + 2]
                q = q / np.maximum(1, q.sum(1, keepdims=True))
                out[k] = np.c_[q[:, 0], 1 - q.sum(1), q[:, 1]]
            for j, k in enumerate(binary):
                out[k] = p[:, 2 * len(signed) + j]
            result[split][name] = out
    return result


def frequencies(d, z, rows):
    g = z["g"]
    r = z["r"][g]
    a = z["sign"]
    for scope, mask in z["groups"].items():
        if scope == "all" or mask.sum() < 40:
            continue
        for task, prior, pre in [("turn", "prior", "before"), ("slide", "prior_move", "before_move")]:
            response = z["outcome"][task] * a
            pretrend = z[prior] * a
            immediate = z[pre] * a
            ci = bootstrap(d, r[mask])
            rows.append(
                dict(
                    split="all",
                    test="trend",
                    scope=scope,
                    task=task,
                    n=mask.sum(),
                    hits=(response[mask] == 1).sum(),
                    away=(response[mask] == -1).sum(),
                    earlier=(pretrend[mask] == 1).sum(),
                    earlier_away=(pretrend[mask] == -1).sum(),
                    immediate=(immediate[mask] == 1).sum(),
                    immediate_away=(immediate[mask] == -1).sum(),
                    **ci((response - pretrend)[mask]),
                )
            )
            if scope not in ("lateral", "step", "gun", "quiet", "new"):
                continue
            for direction, quality in [("toward", 1), ("away", -1), ("neither", 0)]:
                use = mask & (response == quality)
                if use.sum() < 15:
                    continue
                after = use & z["outcome"]["contact"]
                match = after & (z["outcome"]["reveal"] == a)
                rows.append(
                    dict(
                        split="all",
                        test="follow",
                        scope=scope,
                        task=task,
                        model=direction,
                        n=use.sum(),
                        same=match.sum(),
                        opposite=(after & (z["outcome"]["reveal"] == -a)).sum(),
                        hits=after.sum(),
                        obs=after.sum() / use.sum(),
                        late=(after & z["target_late"][g]).sum(),
                        fired=(after & z["target_shoot"][g]).sum(),
                        dealt=(after & z["target_hit"][g]).sum(),
                        alive=(after & z["target_survive"][g]).sum(),
                        wins=z["win"][g[use]].sum(),
                        earlier=(use & (z["lag"][g] <= 16)).sum(),
                    )
                )


def evaluate(d, z, panel, split, rows):
    a = z["sign"]
    r = z["r"][z["g"]]
    for scope, base in z["groups"].items():
        if base.sum() < 40:
            continue
        if split != "strict" and scope not in ("lateral", "step", "gun"):
            continue
        if scope == "all" and split != "strict":
            continue
        ci = bootstrap(d, r[base])
        for task, y in z["outcome"].items():
            if scope not in ("lateral", "step", "gun", "new", "quiet") and task not in (
                "turn",
                "slide",
                "turn_contact",
            ):
                continue
            if task == "brake":
                mask = base & z["recent"]
                if mask.sum() < 40:
                    continue
                interval = bootstrap(d, r[mask])
            else:
                mask = base
                interval = ci
            qs = {name: p[task][mask] for name, p in panel.items()}
            binary = y.dtype == bool
            if binary:
                loss = {k: np.square(q - y[mask]) for k, q in qs.items()}
            else:
                truth = np.eye(3)[1 + y[mask]]
                loss = {k: np.square(q - truth).sum(1) for k, q in qs.items()}
            for name, q in qs.items():
                if scope not in ("lateral", "step", "gun") and name not in ("timing", "actual", "augmented"):
                    continue
                if task not in ("turn", "slide", "turn_contact") and name not in ("timing", "actual", "augmented"):
                    continue
                ref = dict(
                    actual="timing", timing="actual", augmented="spatial", spatial="timing", step="timing", gun="timing"
                ).get(name, "actual")
                if scope == "all" and not binary:
                    prop = 1 - q[:, 1]
                    target = y[mask] != 0
                elif binary:
                    prop = q
                    target = y[mask]
                else:
                    prop = q[np.arange(len(q)), 1 + a[mask]]
                    target = y[mask] == a[mask]
                rows.append(
                    dict(
                        split=split,
                        test="score",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        hits=target.sum(),
                        obs=target.mean(),
                        pred=prop.mean(),
                        loss=loss[name].mean(),
                        **interval(loss[ref] - loss[name]),
                    )
                )


def refresh(d, z, rows):
    # This is a separate decision, AFTER observing the reaction. Require
    # an active round, no further death or sampled friendly acquisition
    # through 16 ticks. Refit every baseline on this exact risk set.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    chunks = []
    for k in range(4):
        with np.load(OUT / f"camelliacue-{k}-local.npz") as f:
            chunks.append((f["kills"][:, :2], f["remaining"]))
    ix = pd.MultiIndex.from_arrays(np.concatenate([u[0] for u in chunks]).T)
    good = ~ix.duplicated(keep=False)
    ref = ix[good].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - 32]))
    assert ref.min() >= 0
    eligible = (np.concatenate([u[1] for u in chunks])[good][ref] > 48) & (z["lag"] > 16)
    shot = np.zeros((len(eligible), 10), bool)
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    for k in np.flatnonzero(eligible):
        _, ticks, src, _, weapon, kind, _ = raw[lo[k] : hi[k]].T
        within = (ticks > z["tick"][k]) & (ticks <= z["tick"][k] + 16)
        if (within & (kind == 1)).any():
            eligible[k] = False
        shot[k, src[within & (kind == 2) & (weapon == 1) & (src >= 0)]] = True
    g = z["g"]
    zpos = np.flatnonzero((z["sign"] != 0) & eligible[g] & z["valid"])
    team = g[zpos]
    r = z["r"][team]
    x = z["x"]
    old = z["past"][:, 4]
    current = z["later_pose"]
    turn = z["outcome"]["turn"]
    slide = z["outcome"]["slide"]
    delta = np.deg2rad(current[:, 3] - old[:, 3])
    sin = np.sin(delta)
    yaw = np.deg2rad(old[:, 3])
    rel = current[:, :2] - old[:, :2]
    move = (np.cos(yaw) * rel[:, 1] - np.sin(yaw) * rel[:, 0]) / 60
    a = z["sign"]
    compact = np.c_[
        x[:, :14],
        x[:, 24:27],
        x[:, 30:33],
        z["before"],
        z["before_move"],
        a,
        z["groups"]["step"],
        z["groups"]["new"],
        z["screens"].any(1),
        z["cue"].any(-1).sum(2) / 4,
        a * z["before"],
        a * x[:, 31],
    ]
    actor_fire = shot[g, z["slot"]]
    begin = z["size"].cumsum() - z["size"]
    team_fire = np.add.reduceat(actor_fire.astype(float), begin)[g]
    body = np.c_[
        compact,
        current[:, 5] / 100,
        current[:, 8] > 0,
        current[:, 9],
        current[:, 14] > 0,
        actor_fire,
        team_fire - actor_fire,
        norm(rel) / 60,
        np.abs(move),
        np.abs(sin),
        turn != 0,
        turn,
        slide,
        sin,
        move,
    ]
    direction = np.c_[turn, slide, sin, move]
    updated = np.c_[body, direction * a[:, None]]
    previous = np.c_[body, direction * z["old"][:, None]]
    swap = np.c_[body, direction * z["sign"][z["peer"], None]]
    kinds = dict(frozen=compact, current=body, matched=updated, old_direction=previous, swap=swap)
    outcomes = z["outcome"]
    same = outcomes["reveal"] == a
    opposite = outcomes["reveal"] == -a
    targets = dict(
        contact=outcomes["contact"],
        same=same,
        opposite=opposite,
        success=z["target_survive"][g] & (z["name"][g] == z["slot"]),
    )
    ci = bootstrap(d, r)
    for split in ["strict", "teams", "maps"]:
        folds = list(zip(z["train_" + split][:, team], z["test_" + split][:, team], strict=True))
        for task, col in targets.items():
            if split != "strict" and task not in ("contact", "same"):
                continue
            y = col[zpos]
            loss = {}
            for name, features in kinds.items():
                q = np.zeros(len(team))
                design = features[zpos].astype(float)
                for train, test in folds:
                    q[test] = logistic(design, train, y, test)
                loss[name] = (q - y) ** 2
                ref = dict(frozen="frozen", current="frozen", matched="current").get(name, "matched")
                rows.append(
                    dict(
                        split=split,
                        test="refresh",
                        scope="later",
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(y),
                        hits=y.sum(),
                        obs=y.mean(),
                        pred=q.mean(),
                        loss=loss[name].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )
                if name == "matched" and split == "strict":
                    for sign, tag in [(1, "toward"), (-1, "away"), (0, "neither")]:
                        m = (turn[zpos] * a[zpos]) == sign
                        rows.append(
                            dict(
                                split=split,
                                test="refreshed",
                                scope="later",
                                task=task,
                                model=tag,
                                n=m.sum(),
                                hits=y[m].sum(),
                                obs=y[m].mean(),
                                pred=q[m].mean(),
                                **bootstrap(d, r[m])(y[m] - q[m]),
                            )
                        )
            rows.append(
                dict(
                    split=split,
                    test="refresh_total",
                    scope="later",
                    task=task,
                    model="matched",
                    ref="frozen",
                    n=len(y),
                    **ci(loss["frozen"] - loss["matched"]),
                )
            )


def calls(d, z, panel, fold, rows):
    g = z["g"]
    r = z["r"][g]
    team = 2 * r + z["side"][g]
    signal = z["sign"]
    m = signal != 0
    for task, cuts in dict(turn=[0.20, 0.30, 0.40], yaw=[0.30, 0.40, 0.50], turn_contact=[0.03, 0.06]).items():
        for model in ("timing", "actual"):
            pred = panel[model][task][np.arange(len(g)), signal + 1]
            target = z["outcome"][task] == signal
            for cut in cuts:
                ids = first(team, z["tick"][g], pred, m & (pred >= cut))
                if len(ids) < 20:
                    continue
                ok = target[ids]
                hit = ids[ok]
                i = hit[z["outcome"]["contact"][hit] & (z["lag"][g[hit]] > (32 if task == "yaw" else 16))]
                same = i[z["outcome"]["reveal"][i] == signal[i]]
                rows.append(
                    dict(
                        split=fold,
                        test="call",
                        scope="lateral",
                        task=task,
                        model=model,
                        cut=cut,
                        n=len(ids),
                        available=len(np.unique(team[m])),
                        hits=ok.sum(),
                        miss=(~ok).sum(),
                        obs=ok.mean(),
                        pred=pred[ids].mean(),
                        contact=len(i),
                        same=len(same),
                        lag=np.median(z["lag"][g[i]]) / 64 if len(i) else None,
                        late=z["target_late"][g[i]].sum(),
                        alive=z["target_survive"][g[i]].sum(),
                        **bootstrap(d, r[ids])(ok - pred[ids]),
                    )
                )
                if task == "turn" and model == "actual":
                    for scope, mask in {
                        "all": m,
                        "ongoing": z["before"] == signal,
                        "no_prior_toward": z["before"] != signal,
                        "settled": z["groups"]["settled"],
                    }.items():
                        selected = ids[mask[ids]]
                        if len(selected) < 15:
                            continue
                        truth = target[selected]
                        carry = selected[truth]
                        baseline = panel["timing"][task][selected, signal[selected] + 1]
                        rows.append(
                            dict(
                                split=fold,
                                test="matched_call",
                                scope=scope,
                                task=task,
                                model=model,
                                ref="timing",
                                cut=cut,
                                n=len(selected),
                                hits=truth.sum(),
                                already=(z["before"][selected] == signal[selected]).sum(),
                                obs=truth.mean(),
                                pred=pred[selected].mean(),
                                contact=z["outcome"]["contact"][carry].sum(),
                                **bootstrap(d, r[selected])((truth - baseline) ** 2 - (truth - pred[selected]) ** 2),
                            )
                        )
                if (task, model, fold, cut) == ("turn", "actual", "strict", 0.20):
                    for subset in [same[z["target_survive"][g[same]]], ids[~ok]]:
                        for h in subset[np.argsort(-pred[subset])[:3]]:
                            meta = d.iloc[r[h]]
                            j = g[h]
                            print(
                                "example",
                                meta["map"],
                                meta["round"],
                                r[h],
                                z["tick"][j],
                                z["slot"][h] + 1,
                                pred[h],
                                signal[h],
                                z["outcome"]["turn"][h],
                                "step",
                                z["groups"]["step"][h],
                                "channel",
                                z["cue"][h, :, :2].any((1, 2)),
                                z["lag"][j],
                                z["name"][j] + 1,
                                z["fire"][j],
                                z["hp"][j],
                                z["fall"][j],
                                z["win"][j],
                                flush=True,
                            )


if __name__ == "__main__":
    bank = load()
    data = development()[0]
    estimates = predict(data, bank, prepare(data, bank))
    records = []
    frequencies(data, bank, records)
    refresh(data, bank, records)
    for fold, forecast in estimates.items():
        evaluate(data, bank, forecast, fold, records)
        calls(data, bank, forecast, fold, records)
    pd.DataFrame(records).to_csv(OUT / "citrineview.csv", index=False, float_format="%.8f")
