"""Perovskite. Who resumes the initiative after the guns fall quiet?

Development spectator clocks before planting. Find a unique last gunner
I, still alive, whose last shot was 16..255 ticks ago. No other firearm
has discharged since that shot. On I's team at least one live K must
have fired no gun for the 32 ticks up to I's shot and through the pause.
Use only I and those quiet teammates as candidates. Keep empty futures,
early round endings, opposing initiative, ties and other shooters.

Primary fixed before modeling. Forecast the name of the player who
delivers the first unique opposing firearm HP damage in ticks +1..192,
if one of these candidates, else none. Use summed six-state Brier
over every eligible pause. Compare Forward to Static holding the
occurrence probability fixed. Static knows time since prior shots,
burst size, health, scope, fire-delay proxies, weapons, ammo, pressure,
movement, prior and current aim, line to each opponent, flash, smoke
and lateral opportunities. Forward adds path openings and preaim on
projected lines. Reverse flips motion. Peer cycles that added block
among living candidates. These projections from Triggerpath use
the last quarter second, clipped at walls, up to one second ahead,
and freeze smoke, aim, stance and weapons.

Re-entry does not require firing first. Handoff specifically requires
K's first damage before I's next discharge. First_shot scores the
first gun discharge globally through 192 ticks, independent of aim.
Secure requires the first attacker to kill that victim by +320
with a gun and survive through +320 or the earlier round end. Delayed
requires 64 ticks before anyone fires or deals opposing damage of
any type. Every suppressed outcome remains a miss for any named call.
Trade requires an opponent to shoot I dead by +192 and a quiet K to
kill that opponent by +320 strictly later and within 128 ticks.
These events neither imply intent nor measure what players saw.

Relay adds how K's openings relate to I's target opportunities at
the last shot, against the same live opponent. Estimate I's lane
by sampled gaze and potential sight at the nearest 32-tick frame,
or direct gun damage during the 32-tick burst window. Do not infer
a target from a weapon discharge alone. Other shifts this linkage
to another live rival. Earlier moves its pose back one second when
available. No_identity removes last-shooter and shot-history indicators from ranking,
not their visible consequences. Secondary contrasts are exploratory.

Ridge logistic occurrence (penalty 120 on standardized input), conditional
multinomial logit for identities (penalty 8 on inputs with fixed scales).
Each comparison uses the same held occurrence probabilities. For Split,
after inspecting role calibration, refit I vs all quiet teammates using
each training fold's events and the difference in their opportunities.
Keep Forward relative shares within the teammate group. Split_static
omits motion projections only in the role fit. Replacement Brier scores
the total mass for all quiet K. Conditional Brier and correct counts
refer only to realized events. Alert rows take the earliest qualifying
call per round, choosing one name in the specified group. Lead_ticks is
the median time to first shot or first hit on correct alerts as applicable.
First_sec requires a second until any shot or any opposing HP event.
Named_sec refers to the selected player's own shot, if any. Ref_correct in alert
rows counts events by the other role. Only descriptive counts for Trade.
All fitted using external training groups only. Strict withholds both
teams, event and map, Teams withholds both teams and event, Maps
withholds one map. Overlapping development refits. Paired bootstrap
uses 10,000 resamples of whole series with held predictions fixed.
Clocks vote equally. Earlier and Other keep all other inputs as in Relay. A burst is the
32-tick history ending with I's last shot, possibly a single shot. The
multi subset requires at least two. No validity claims beyond development.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from costhurt16 import family
from exactbridge16 import partners
from history16 import OUT, development
from irokocue16 import logistic
from monazitecue16 import observe
from peonycue16 import slot
from petalitecue16 import first
from reticleboard16 import clocks
from scheelitecue16 import pack, shift
from scipy.special import expit, softmax
from tidetail16 import intervals


def past(q):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[
        (ev[:, 4] == 1) & (ev[:, 2] >= 0) & ((ev[:, 5] == 2) | ((ev[:, 5] == 0) & (ev[:, 6] > 0) & (ev[:, 3] >= 0)))
    ]
    lo, hi = np.searchsorted(ev[:, 0], [q["r"], q["r"] + 1])
    cnt = hi - lo
    n = len(lo)
    row = np.repeat(np.arange(n), cnt)
    ix = np.arange(len(row)) + (lo + cnt - cnt.cumsum())[row]
    dt = q["tick"][row] - ev[ix, 1]
    src, dst, _, kind = ev[ix, 2:6].T
    prior = (dt >= 0) & (dt <= 319)
    shoot = (kind == 2) & prior
    since = np.full((n, 10), 999)
    np.minimum.at(since, (row[shoot], src[shoot]), dt[shoot])
    lag = since.min(1)
    old = since.argmin(1)
    recent = prior & (dt >= lag[row]) & (dt < lag[row] + 32) & (src == old[row])
    count = np.bincount(row[recent & shoot], minlength=n)
    hurt = recent & (kind == 0) & (src // 5 != dst // 5)
    target = np.zeros_like(since, bool)
    target[row[hurt], dst[hurt]] = True
    return since, lag, old, count, target


def sample():
    d, h = development()[:2]
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        r = f["r"]
        dmg = f["time"]
    q = observe(r)
    live = h[r, -1, :, 5] > 0
    since, lag, old, count, target = past(q)
    same = old[:, None] // 5 == np.arange(10) // 5
    quiet = live & same & (since >= lag[:, None] + 32)
    keep = (
        live[np.arange(len(r)), old] & quiet.any(1) & ((since == lag[:, None]).sum(1) == 1) & (lag >= 16) & (lag <= 255)
    )
    row = np.flatnonzero(keep)
    absolute = r[row]
    i = old[row]
    squad = i[:, None] // 5 * 5 + np.arange(5)
    rival = 5 * (1 - i[:, None] // 5) + np.arange(5)
    is_i = squad == i[:, None]
    valid = is_i | quiet[row[:, None], squad]
    # Ensure every participating choice is defined at this instant.
    assert (live[row[:, None], squad] | ~valid).all() and (valid.sum(1) > 1).all()
    frame = d.iloc[absolute].reset_index(drop=True)
    _, m, g = np.unique(frame.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    arena = frame["map"].to_numpy()[m]
    folds = dict(
        strict=list(partners(d, absolute[m], 0, "both", True)),
        teams=list(partners(d, absolute[m], 0, "both", False)),
        maps=[(arena != a, arena == a) for a in np.unique(arena)],
    )
    plan = {s: [(a[g], b[g]) for a, b in cv] for s, cv in folds.items()}
    for cv in plan.values():
        assert (np.stack([b for a, b in cv]).sum(0) == 1).all()
    z = {k: v[row] for k, v in q.items()}
    z.update(
        valid=valid,
        i=i,
        squad=squad,
        rival=rival,
        is_i=is_i,
        live=live[row],
        lag=lag[row],
        since=since[row],
        burst=count[row],
        target=target[row],
        absolute=absolute,
        frame=frame,
        damage=dmg[row],
        plan=plan,
        win=frame.win.to_numpy(bool) == (i < 5),
    )
    assert (z["burst"] >= 1).all()
    return z, h, r, row


def outcomes(z):
    dmg, shot, i, squad, valid = [z[k] for k in ["damage", "shot", "i", "squad", "valid"]]
    ix = np.arange(len(i))
    t = dmg.min(1)
    edge = dmg.argmin(1)
    who = edge // 5
    victim = edge % 5 + 5 * (who < 5)
    unique = (t <= 192) & ((dmg == t[:, None]).sum(1) == 1)
    y = valid & (squad == who[:, None]) & unique[:, None]
    shot_t = shot.min(1)
    opening = (shot_t <= 192) & ((shot == shot_t[:, None]).sum(1) == 1)
    first_shot = valid & (squad == shot.argmin(1)[:, None]) & opening[:, None]
    take = y & ~z["is_i"] & (shot[ix, i] > t)[:, None]
    secured = (z["kill"][ix, who, victim] <= 320) & (z["death"][ix, who] > 320)
    against = z["kill"][ix, :, i]
    loss = against.min(1)
    killer = against.argmin(1)
    reply = z["kill"][ix[:, None], squad, killer[:, None]]
    trade = valid & ~z["is_i"] & (loss[:, None] <= 192) & (reply > loss[:, None]) & (reply <= loss[:, None] + 128)
    assert (trade.sum(1) <= 1).all()
    z.update(hit=t, opener=who, victim=victim, unique=unique, next_shot=shot_t, lethal=loss, retaliate=reply)
    return dict(
        initiative=y,
        first_shot=first_shot,
        handoff=take,
        delayed=y & (z["lead"] >= 64)[:, None],
        secure=y & secured[:, None],
        trade=trade,
    )


def features(z, h, r, row):
    def fetch(name, *fields):
        with np.load(OUT / (name + "-local.npz")) as f:
            np.testing.assert_array_equal(r, f["r"])
            return [f[k][row] for k in fields]

    state, cue, side = fetch("edgeboard", "state", "cue", "side")
    next_line, back = fetch("triggerpath", "x", "back")
    held, armor, helmet = fetch("costhurt", "held", "armor", "helmet")
    (raw,) = fetch("reticleraw", "x")
    i, squad, rival, valid, is_i, absolute = [z[k] for k in ["i", "squad", "rival", "valid", "is_i", "absolute"]]
    ix = np.arange(len(i))
    idx = ix[:, None]
    n = len(ix)
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[absolute, -1]
    w = family(held)
    live = z["live"]
    now = raw[:, -1]
    timer = np.nan_to_num(clocks(now), nan=0)
    near = state[:, :, 0].reshape(n, 10, 5)
    theta = state[:, :, 2].reshape(n, 10, 5)
    prev = state[:, :, 7].reshape(n, 10, 5)
    s = state.reshape(n, 10, 5, -1)
    a = np.arange(10)[:, None]
    b = (1 - a // 5) * 5 + np.arange(5)
    key = np.minimum(a, b) * 5 + np.maximum(a, b) - 5
    lane = next_line[:, key]
    reverse = back[:, key]
    assert np.isfinite(lane).all()
    down = timer.clip(0, 64) / 64
    zoom = np.nan_to_num(now[:, :, 10])
    speed = np.nan_to_num(np.linalg.norm(now[:, :, 14:16] - raw[:, 2, :, 14:16], axis=2) * 8, nan=125) / 250
    own = pack(
        *[s[:, :, :, j].max(2) for j in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 20, 22, 24]],
        *[side[:, :, j].reshape(n, 10, 5).max(2) for j in [0, 1, 5, 7]],
        *[cue[:, :, j].reshape(n, 10, 5).max(2) for j in [4, 5, 8, 10, 11]],
        speed,
        zoom,
        down,
        timer <= 2,
        hand[:, :, 1] / 30,
        hand[:, :, 2],
        helmet,
        armor > 0,
        *(w == j for j in range(1, 8)),
        (theta - prev).max(2),
        ((timer <= 2) * zoom * (speed < 0.16)),
        down * s[:, :, :, 9].max(2),
    )

    def projection(l):
        return pack(
            *[l[:, :, :, j].max(2) for j in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
            (l[:, :, :, 2] * theta).max(2),
            (l[:, :, :, 2] * near).max(2),
            (l[:, :, :, 7] * theta).max(2),
            l[:, :, :, 2].max(2) * down,
            l[:, :, :, 8].max(2) * zoom,
        )

    path = projection(lane)
    ago = z["lag"][:, None] / 256
    shot = np.exp(-z["since"] / 64)
    counts = z["burst"][:, None].clip(0, 8) / 8
    own_now = own[idx, squad]
    actual = path[idx, squad]
    identity = pack(
        is_i,
        is_i * ago,
        is_i * counts,
        shot[idx, squad],
        is_i * down[idx, squad],
        is_i * zoom[idx, squad],
        is_i * (w[idx, squad] == 1),
        is_i * (speed[idx, squad] < 0.16),
    )
    visible = np.load(OUT / "pastview-local.npz")["possible"][absolute]
    living = live[idx, rival]
    cyclic = shift(living)
    focus = z["target"][idx, rival] & living
    face = theta[idx, squad]
    sight = s[idx, squad, :, 9]
    route = lane[idx, squad, :, 2]
    close = near[idx, squad]

    def relay(offset, wrong=False):
        lag = ((z["lag"] + 16) // 32 + offset).clip(0, 8)
        pose = h[absolute, -1 - lag]
        xyz = pose[idx, squad, :3]
        view = visible[ix, 8 - lag][ix[:, None, None], squad[:, :, None], rival[:, None, :]]
        ang = degrees(pose)[ix[:, None, None], squad[:, :, None], rival[:, None, :]]
        then = np.exp(-ang / 20) * living[:, None, :]
        eye = then[ix, i % 5]
        seen = view[ix, i % 5]
        indic = focus if offset == 0 else np.zeros_like(focus)
        span = np.maximum(0.45 * eye + 0.55 * seen, indic) * living
        if wrong:
            span = span[idx, cyclic]
        # Project alternate openings to the opponent near I's old gun line.
        weight = span[:, None, :]
        dist = np.linalg.norm(xyz - xyz[ix, i % 5, None], axis=2)
        match = route * np.minimum(1, face + 0.25)
        return pack(
            *(np.max(weight * c, axis=2) for c in [face, sight, then, close, route, match, (face - then), view]),
            np.exp(-dist / 800),
            np.max(weight * (face - then) * route, axis=2),
        )

    form = dict(no_identity=np.concatenate([own_now, actual], 2), static=np.concatenate([own_now, identity], 2))

    def aug(*cols):
        return np.concatenate([form["static"], *cols], axis=2)

    form.update(
        forward=aug(actual),
        reverse=aug(projection(reverse)[idx, squad]),
        peer=aug(actual[idx, shift(valid)]),
        relay=aug(actual, relay(0)),
        other=aug(actual, relay(0, True)),
        earlier=aug(actual, relay(2)),
    )

    # A single shared occurrence model so gains measure role assignment alone.
    def team(team):
        value = np.concatenate([own[idx, team, :22], path[idx, team, :10]], axis=2)
        return (value * live[idx, team, None]).max(1)

    rate = np.column_stack(
        [
            team(squad),
            team(rival),
            z["frame"].seconds.to_numpy() / 100,
            live[idx, squad].sum(1),
            live[idx, rival].sum(1),
            ago,
            counts,
            i < 5,
            focus.any(1),
            (s[ix, i, :, 9] > 0).any(1),
            down[ix, i],
            zoom[ix, i],
            w[ix, i] == 1,
        ]
    )
    assert np.isfinite(rate).all() and all(np.isfinite(a).all() for a in form.values())
    z.update(focus=focus, gear=held)
    return rate, form


def conditional(features, valid, truth, penalty=64.0):
    # Conditional-logit penalized Newton iterations. At most five live slots.
    n, k, d = features.shape
    beta = np.zeros(d)
    target = features[truth].sum(0)
    for _ in range(12):
        scores = features @ beta
        scores[~valid] = -np.inf
        p = np.exp(scores - scores.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mu = (p[:, None, :] @ features).reshape(n, d)
        grad = target - mu.sum(0) - penalty * beta
        if max(abs(grad)) < 1e-4:
            break
        centered = features - mu[:, None, :]
        flat = centered.reshape(n * k, d)
        hess = flat.T @ (p.reshape(-1, 1) * flat)
        hess.flat[:: d + 1] += penalty
        beta += np.linalg.solve(hess, grad)
    assert max(abs(grad)) < 1e-3, max(abs(grad))
    return beta


def learn(rate, form, valid, truth, plan):
    event = truth.any(1)
    assert not truth[~valid].any()
    n, k = truth.shape
    prob = np.zeros(n)
    q = {name: np.zeros((n, k)) for name in form}
    for train, test in plan:
        x = rate[train]
        mean, scale = x.mean(0), x.std(0).clip(min=0.025)
        features = np.c_[np.ones(n), ((rate - mean) / scale).clip(-5, 5)]
        beta = logistic(features[train], event[train], penalty=120)
        prob[test] = expit(features[test] @ beta)
        use = train & event
        mask = valid[use]
        for name, f in form.items():
            # Feature engineering on fixed scales, with within-choice centering.
            xx = f[use].astype(float)
            beta = conditional(xx, mask, truth[use], penalty=8.0)
            scores = f[test] @ beta
            q[name][test] = softmax(np.where(valid[test], scores, -np.inf), axis=1)
    for p in q.values():
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    return prob, q


def competing(z, forms, truth, plan, q):
    # After calibration checks, estimate I versus all K before naming K.
    # Training restrictions use only the observed outcomes in that fold.
    valid = z["valid"]
    last = z["is_i"]
    other = valid & ~last
    y = (truth & last).any(1)
    use = truth.any(1)
    n = len(y)
    size = other.sum(1)
    for label, predictors in [("split", "forward"), ("split_static", "static")]:
        f = forms[predictors]
        prev = f[last]
        helpers = np.max(np.where(other[:, :, None], f, -np.inf), axis=1)
        x = np.column_stack([prev - helpers, size, z["lag"] / 256, z["burst"].clip(0, 8), z["target"].any(1)])
        p = np.zeros(n)
        for train, test in plan:
            fit = train & use
            av = x[fit]
            delta = ((x - av.mean(0)) / av.std(0).clip(0.025)).clip(-5, 5)
            design = np.column_stack([np.ones(n), delta])
            beta = logistic(design[fit], y[fit], penalty=72.0)
            p[test] = expit(design[test] @ beta)
        # Keep the within-helper allocation constant between split models.
        rest = q["forward"] * other
        rest = rest / rest.sum(1, keepdims=True)
        q[label] = p[:, None] * last + (1 - p[:, None]) * rest
        np.testing.assert_allclose(q[label].sum(1), 1)


def scores(rows, z, name, split, out, prob, q):
    y = out[name]
    n = len(y)
    event = y.any(1)
    quiet = z["valid"] & ~z["is_i"]
    pairs = [
        ("static", "forward"),
        ("reverse", "forward"),
        ("peer", "forward"),
        ("no_identity", "forward"),
        ("forward", "split"),
        ("split_static", "split"),
        ("forward", "relay"),
        ("other", "relay"),
        ("earlier", "relay"),
    ]
    pairs = [(a, b) for a, b in pairs if a in q and b in q]
    counts = {k: (p.argmax(1) == y.argmax(1)) & event for k, p in q.items()}

    def brier(p):
        return ((p - y) ** 2).sum(1) + (p.sum(1) - event) ** 2

    direct = {k: brier(p * prob[:, None]) for k, p in q.items()}
    conditional = {k: brier(p) for k, p in q.items()}
    roles = {k: np.square((p * quiet).sum(1) * prob - (y & quiet).any(1)) for k, p in q.items()}
    mask = np.ones(n, bool)
    seq = [("all", mask, direct), ("conditional", event, conditional), ("replacement", mask, roles)]
    if split == "strict" and name in ["initiative", "first_shot"]:
        seq.extend(
            [
                ("multi", z["burst"] >= 2, direct),
                ("short", z["lag"] < 64, direct),
                ("long", z["lag"] >= 64, direct),
                ("one", np.isin(np.arange(n), first(z, prob, 0)), direct),
            ]
        )
    for scope, m, loss in seq:
        sub = pairs if scope in ["all", "replacement"] else [(a, b) for a, b in pairs if b == "forward"]
        if not sub:
            continue
        dif = np.column_stack([loss[a][m] - loss[b][m] for a, b in sub])
        ci = intervals(z["frame"].iloc[m], np.ones(m.sum()) / m.sum(), dif)
        for j, (a, b) in enumerate(sub):
            rec = dict(
                target=name,
                split=split,
                scope=scope,
                reference=a,
                model=b,
                n=m.sum(),
                positives=event[m].sum(),
                expected=prob[m].sum(),
                ref_brier=loss[a][m].mean(),
                brier=loss[b][m].mean(),
                gain=dif[:, j].mean(),
                correct=counts[b][m].sum(),
                ref_correct=counts[a][m].sum(),
                **{key: v[j] for key, v in ci.items()},
            )
            rows.append(rec)
            if scope == "all" and (a == "static" or (a == "no_identity" and name in ["initiative", "first_shot"])):
                print(
                    "results",
                    split,
                    name,
                    a,
                    rec["positives"],
                    rec["correct"],
                    *[round(rec[k], 7) for k in ["ref_brier", "brier", "series_low", "series_high"]],
                )


def follow(rows, z, out):
    ix = np.arange(len(z["i"]))
    m = np.ones(len(ix), bool)
    first_k = (out["first_shot"] & ~z["is_i"]).any(1)
    first_i = (out["first_shot"] & z["is_i"]).any(1)
    pre = z["target"].any(1)
    live = z["focus"].any(1)
    for scope, use in dict(
        all=m,
        burst=z["burst"] >= 2,
        damage=pre,
        alive_target=live,
        gap16=z["lag"] < 32,
        gap32=(z["lag"] >= 32) & (z["lag"] < 64),
        gap64=(z["lag"] >= 64) & (z["lag"] < 128),
        gap128=z["lag"] >= 128,
        first_k=first_k,
        first_i=first_i,
    ).items():
        for role, mask in [("same", z["is_i"]), ("quiet", z["valid"] & ~z["is_i"])]:
            values = {k: (y & mask).any(1) for k, y in out.items()}
            hit = values["initiative"]
            same = z["target"][ix, z["victim"]] & hit
            won = hit & z["win"]
            single = hit & ((out["first_shot"] & out["initiative"]).any(1))
            both = hit & (z["death"][ix, z["i"]] > 320) & (z["death"][ix, z["opener"]] > 320)
            rows.append(
                dict(
                    target="descriptive",
                    scope=scope,
                    model=role,
                    n=use.sum(),
                    open_both=both[use].sum(),
                    won=won[use].sum(),
                    prior_target=same[use].sum(),
                    fired_and_hit=single[use].sum(),
                    **{k: v[use].sum() for k, v in values.items()},
                )
            )


def calls(rows, z, name, out, prob, q):
    kind = ["quiet", "same"] if name in ["initiative", "first_shot"] else ["quiet"]
    for who in kind:
        subset = z["valid"] & (~z["is_i"] if who == "quiet" else z["is_i"])
        for key in ["static", "forward", "no_identity", "split"]:
            if key not in q:
                continue
            joint = prob[:, None] * q[key] * subset
            score = joint.max(1)
            actor = joint.argmax(1)
            for cut in (0.15, 0.30):
                use = first(z, score, cut)
                if not len(use):
                    continue
                correct = out[name][use, actor[use]]
                hit = use[correct]
                named = z["squad"][hit, actor[hit]]
                when = z["next_shot"] if name == "first_shot" else z["hit"]
                rows.append(
                    dict(
                        target=name,
                        scope="alert_" + who,
                        split="strict",
                        model=key,
                        threshold=cut,
                        n=len(use),
                        positives=correct.sum(),
                        expected=score[use].sum(),
                        ref_correct=(out[name][use] & ~subset[use]).any(1).sum(),
                        wrong_name=(out[name][use] & subset[use]).any(1).sum() - correct.sum(),
                        lead_ticks=np.median(when[hit]) if len(hit) > 0 else None,
                        first_sec=(z["lead"][hit] >= 64).sum(),
                        named_sec=(z["shot"][hit, named] >= 64).sum(),
                        series_n=z["frame"].iloc[use].series.nunique(),
                        handoff=out["handoff"][hit, actor[hit]].sum(),
                        secure=out["secure"][hit, actor[hit]].sum(),
                        won=z["win"][hit].sum(),
                    )
                )
                if key == "forward" and cut == 0.15 and name == "initiative":
                    # Select examples retrospectively. Keep prospective scores unchanged.
                    rank = score[hit] - prob[hit] * q["static"][hit, actor[hit]]
                    rank += 0.15 * out["secure"][hit, actor[hit]] + 0.20 * (z["lead"][hit] >= 32)
                    for a in hit[np.argsort(-rank)[:5]]:
                        k = z["squad"][a, actor[a]]
                        i = z["i"][a]
                        v = z["victim"][a]
                        rec = z["frame"].iloc[a]
                        print(
                            "example",
                            who,
                            rec.demo,
                            rec["round"],
                            rec.seconds,
                            z["absolute"][a],
                            z["tick"][a],
                            slot(i),
                            slot(k),
                            slot(v),
                            z["gear"][a, i],
                            z["gear"][a, k],
                            z["lag"][a],
                            z["burst"][a],
                            z["lead"][a],
                            z["shot"][a, k],
                            z["hit"][a],
                            z["kill"][a, k, v],
                            z["shot"][a, i],
                            z["target"][a, v],
                            z["win"][a],
                            round(score[a], 3),
                            round(prob[a] * q["static"][a, actor[a]], 3),
                            flush=True,
                        )


def main():
    z, h, r, row = sample()
    out = outcomes(z)
    rate, form = features(z, h, r, row)
    rows = []
    follow(rows, z, out)
    print("eligible", len(row), z["frame"].series.nunique(), {k: int(v.sum()) for k, v in out.items()}, flush=True)
    for name in ["initiative", "first_shot", "handoff", "secure", "delayed"]:
        for split, cv in z["plan"].items():
            valid = z["valid"] & ~z["is_i"] if name == "handoff" else z["valid"]
            if name in ["secure", "delayed"] and split != "strict":
                continue
            keys = (
                list(form)
                if split == "strict" and name in ["initiative", "first_shot"]
                else ["static", "forward", "no_identity", "relay"]
            )
            prob, q = learn(rate, {k: form[k] for k in keys}, valid, out[name], cv)
            if name in ["initiative", "first_shot"]:
                competing(z, form, out[name], cv, q)
            scores(rows, z, name, split, out, prob, q)
            if split == "strict":
                calls(rows, z, name, out, prob, q)
    pd.DataFrame(rows).to_csv(OUT / "perovskitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
