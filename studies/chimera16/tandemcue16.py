"""Decompose the incremental casualty score of six spectator cues.

Development only, with the held series, its teams, event and map excluded.
Continuation conditions on still preplant at 15s and a recorded roster.
Unconditional targets count all causes of death by the given horizon or
round end, whichever comes first. Keep short or planted rounds and allow
the last player to die. Features use no observed branch or future event.

Shapley values average Brier reductions across every ordering of the six
columns in the original view-to-full refit. They allocate predictive gain
within a particular model, not credit for behavior. Step radii, distance-
weighted gunfire and estimated sight are proxies, not observations of
perception. Series intervals hold the learned forecasts fixed.
"""

import math

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from anchorloss16 import features
from commitjoint16 import data
from exactbridge16 import partners
from history16 import OUT, development
from pressmove16 import stimuli

NAMES = ["step_radius", "gun_distance", "possible_sight", "own_step", "own_shot", "hp_loss"]


def targets(d, z):
    r = z["r"]
    events = np.load(OUT / "popfire-local.npz")["events"]
    death = events[(events[:, 5] == 1) & (events[:, 3] >= 0)]
    lag = np.full((len(d), 10), 961, int)
    sec = d.seconds.to_numpy()
    for name, u in d.groupby(d.series.astype(str) + "_" + d.demo).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        for rnd, k in d.iloc[u].groupby("round").indices.items():
            ix = u[k]
            now = bounds[rnd - 1, 0] + sec[ix] * 64
            first, last = np.searchsorted(death[:, 0], [ix.min(), ix.min() + 1])
            hit = death[first:last]
            dt = hit[:, 1] - now[:, None]
            a, b = np.where((dt > 0) & (dt <= 960))
            lag[ix[a], hit[b, 3]] = dt[a, b]
    lag = lag[r]
    live = z["before"]
    assert not ((lag <= 960) & ~live).any()
    np.testing.assert_array_equal(np.where(lag <= 320, lag, 0), np.load(OUT / "outcomes-local.npz")["when"][r])
    cont = z["valid"] & z["cont"]
    y = live & ~z["alive"]
    print("roster mismatch", np.sum((lag[cont] <= 960) != y[cont]))
    np.testing.assert_array_equal(lag[cont] <= 960, y[cont])
    return dict(continuing=(cont, y), **{f"all{t}": (r >= 0, lag <= 64 * t) for t in [1, 5, 15]}), lag


def rotate_role(g):
    live = g["live"]
    # Within a side and front/back pair. Hold the C4 carrier fixed.
    dist = np.where(live, g["route"][:, 0], np.inf)
    rank = dist.reshape(-1, 5).argsort(kind="stable").argsort(kind="stable").reshape(-1, 10)
    role = (np.arange(10) // 5) * 3 + np.where(g["carrier"], 2, (rank >= 2).astype(int))
    perm = np.broadcast_to(np.arange(10), live.shape).copy()
    for k in range(6):
        member = live & (role == k)
        i, j = np.where(member)
        ix = np.arange(len(i))
        p = ix + 1
        end = np.r_[i[:-1] != i[1:], True] if len(i) else np.array([], bool)
        p[end] = np.flatnonzero(np.r_[True, i[:-1] != i[1:]]) if len(i) else []
        perm[i, j] = j[p]
    assert (np.sort(perm, axis=1) == np.arange(10)).all()
    return perm


def replies(h, g):
    # Identify a recorded cue in the older half of the last second, then
    # compare yaw changes before and after the -0.5 s boundary. Keep the
    # direction to that opponent fixed at the boundary. Both endpoints
    # have to survive to cutoff. The earlier interval overlaps the cue.
    from gapvoice16 import steps

    r = g["r"]
    live = g["live"]
    e = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    hear = steps(h, r, e)[:, 2].transpose(0, 2, 1) > 0
    shot = np.load(OUT / "fireclock-local.npz")["counts"][r, 2] > 0
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -2]
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    allow = live[:, :, None] & live[:, None, :] & rival
    mid = h[r, -2, :, :2]
    span = mid[:, None, :, :] - mid[:, :, None, :]
    dist = np.linalg.norm(span, axis=3)
    unit = span / dist[:, :, :, None].clip(min=1)
    yaw = np.deg2rad(h[r, -3:, :, 3])
    face = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    aim = np.einsum("ntid,nijd->ntij", face, unit)
    motion = np.diff(h[r, -3:, :, :2], axis=1) / 125
    progress = np.einsum("ntid,nijd->ntij", motion, unit)
    delta = np.diff(aim, axis=1)
    k = np.arange(len(r))[:, None]

    def construct(t, other):
        turn = delta[:, t]
        move = progress[:, t]
        close = aim[:, t + 1]
        if other:
            alt = g["peer"]
            turn, move, close = [x[k, alt] for x in (turn, move, close)]
        parts = []
        for signal in [hear, shot[:, None, :] * np.exp(-dist / 1000), sight]:
            score = signal * allow
            parts += [(score * f).sum(2) for f in (turn, move, close)]
        return np.stack(parts, -1)

    return construct(1, False), construct(0, False), construct(1, True)


def alternatives(h, g):
    """Latest enemy step in each half second vs spatial and movement proxies."""
    r = g["r"]
    live = g["live"]
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    ev = np.load(OUT / "demosound-local.npz")["events"][r, -2:, :, 1]
    shot = ev[..., 0] > 0
    assert (ev[..., 2][shot] == 1100).all()
    out = {}

    def accumulate(key, values):
        out[key] = out.get(key, 0) + values.sum(2) * live

    for t in range(2):
        e = ev[:, t]
        pos = h[r, t - 3, :, :3]
        new = h[r, t - 2, :, :3]
        alive = h[r, t - 3, :, 5] > 0
        # axis 1 is listener, axis 2 source
        alpha = e[:, None, :, 1, None] / 32
        at = alpha * pos[:, :, None] + (1 - alpha) * new[:, :, None]
        dist = np.linalg.norm(at - e[:, None, :, 3:], axis=3)
        emit = shot[:, t, None, :] & rival
        for rad in [700, 1100, 1500]:
            accumulate("rad" + str(rad), emit & (dist <= rad))
        accumulate("smooth", np.exp(-dist / 900) * emit)
        accumulate("count", emit)
        mask = alive[:, None, :] & rival
        now = np.linalg.norm(new[:, :, None] - new[:, None, :], axis=3)
        was = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
        near = mask & (now <= 1100)
        weight = mask * np.exp(-now / 900)
        speed = np.linalg.norm(new - pos, axis=2).clip(max=140)[:, None, :] / 125
        # Assign the observed number of emitting opponents to the fastest.
        ranking = np.where(mask, speed, -1).argsort(kind="stable").argsort(kind="stable")
        fake = ranking >= 10 - emit.sum(2, keepdims=True)
        accumulate("fast", near & fake)
        accumulate("occupancy", near)
        accumulate("sprint", near * speed)
        accumulate("density", weight)
        accumulate("running", weight * speed)
        accumulate("closing", weight * ((was - now) / 125).clip(-2, 2))
        # For each survivor split closing into the two velocities along
        # the current axis. Limit extreme changes due to pose artifacts.
        speed_live = weight * live[:, None, :]
        axis = (new[:, None] - new[:, :, None]) / now[:, :, :, None].clip(min=1)
        vel = (new - pos) / 125
        alt = vel[np.arange(len(r))[:, None], g["peer"]]
        for key, values in [("self", vel[:, :, None]), ("other", -vel[:, None]), ("miss", -alt[:, None])]:
            radial = (values * axis).sum(-1).clip(-1.2, 1.2)
            accumulate(key, speed_live * radial)
        accumulate("survive_close", speed_live * ((was - now) / 125).clip(-2, 2))
        accumulate("survive_run", speed_live * speed)
        accumulate("survive_density", speed_live)
        accumulate("survive_occupancy", near & live[:, None, :])
        accumulate("survive_sprint", near * live[:, None, :] * speed)
        old = h[r, t - 5, :, :3]
        then = h[r, t - 4, :, :3]
        before = np.linalg.norm(old[:, :, None] - old[:, None, :], axis=3)
        after = np.linalg.norm(then[:, :, None] - then[:, None, :], axis=3)
        accumulate("old_close", speed_live * ((before - after) / 125).clip(-2, 2))
    np.testing.assert_array_equal(out.pop("rad1100"), g["signals"][:, 1, :, 0])
    return out


def design(h, g):
    src, key, size = features(g)
    base = src[:, :, key["view"]]
    live = g["live"]
    curr = g["signals"][:, 1]
    prior = g["signals"][:, 0]
    raw = stimuli(h, g["r"]) * live[:, None, :, None]
    np.testing.assert_allclose(raw[:, 2:].sum(1), curr, atol=1e-5)
    k = np.arange(len(live))[:, None]
    side = np.arange(10) // 5
    totals = curr.reshape(len(k), 2, 5, 6).sum(2)
    team = totals[k, side] / size.clip(min=1)[:, :, None]
    peer = curr[k, g["peer"]]
    alt = rotate_role(g)
    role = curr[k, alt]
    current, earlier, wrong = replies(h, g)
    blocks = [base]

    def add(x):
        pos = sum(a.shape[-1] for a in blocks)
        blocks.append(x)
        return np.arange(pos, pos + x.shape[2])

    view = np.arange(base.shape[-1])
    now = add(curr)
    keys = {s: np.r_[view, now[[bool(s & (1 << j)) for j in range(6)]]] for s in range(64)}
    for name, val in dict(peer=peer, role=role, lag=prior, team=team, recent=raw[:, 3], earlier=raw[:, 2]).items():
        ix = add(val)
        keys[name] = np.r_[view, ix]
        if name in ("team", "lag"):
            keys[name + "_both"] = np.r_[keys[63], ix]
        if name == "team":
            team_ix = ix
        if name == "role":
            for j in range(6):
                repl = now.copy()
                repl[j] = ix[j]
                keys["swap_" + NAMES[j]] = np.r_[view, repl]
    # On top of the one-second sums provide timing and previously
    # omitted response history, then separately change the assignment.
    timed = keys["recent"]
    keys["timed"] = np.r_[timed, now]
    for name, val in dict(response=current, overlap=earlier, wrong=wrong).items():
        keys[name] = np.r_[keys["timed"], add(val)]
    # Both group mean and individual evidence added to the five other
    # current cues. The spatial controls do not use observed steps.
    controls = alternatives(h, g)
    which = {}
    for name, x in controls.items():
        total = x.reshape(len(k), 2, 5).sum(2)
        mean = total[k, side] / size.clip(min=1)
        which[name] = add(np.stack([x, mean], axis=2))
    clean = np.r_[keys[62], team_ix[1:]]
    keys["clean"] = clean
    keys["individual"] = np.r_[clean, now[0]]
    keys["pooled"] = np.r_[clean, team_ix[0]]
    for key in ["fast", "rad700", "rad1500", "smooth", "sprint", "occupancy"]:
        keys[key] = np.r_[clean, which[key]]
    keys["density"] = np.r_[clean, which["density"], which["occupancy"]]
    keys["movement"] = np.r_[keys["density"], which["sprint"], which["running"], which["closing"]]
    keys["movement_count"] = np.r_[keys["movement"], which["count"][:1]]
    keys["movement_step"] = np.r_[keys["movement"], now[0], team_ix[0]]
    keys["movement_smooth"] = np.r_[keys["movement"], which["smooth"]]
    keys["movement_both"] = np.r_[keys["movement_smooth"], now[0], team_ix[0]]
    keys["enhanced"] = np.r_[keys["movement_step"], keys["recent"][len(view) :], keys["lag"][len(view) :]]
    keys["enhanced_response"] = np.r_[keys["enhanced"], keys["response"][-9:]]
    keys["speed"] = np.r_[keys["density"], which["sprint"], which["running"]]
    keys["close"] = np.r_[keys["density"], which["closing"]]
    keys["individual_motion"] = np.r_[
        clean, [which[n][0] for n in ["density", "occupancy", "sprint", "running", "closing"]]
    ]
    keys["team_motion"] = np.r_[clean, [which[n][1] for n in ["density", "occupancy", "sprint", "running", "closing"]]]
    keys["survive"] = np.r_[
        clean, which["survive_density"], which["survive_occupancy"], which["survive_sprint"], which["survive_run"]
    ]
    keys["survive_close"] = np.r_[keys["survive"], which["survive_close"]]
    keys["old_close"] = np.r_[keys["survive"], which["old_close"]]
    keys["self"] = np.r_[keys["survive"], which["self"]]
    keys["other"] = np.r_[keys["survive"], which["other"]]
    keys["radial"] = np.r_[keys["self"], which["other"]]
    keys["miss"] = np.r_[keys["self"], which["miss"]]
    keys["radial_step"] = np.r_[keys["radial"], now[0], team_ix[0]]
    keys["radial_response"] = np.r_[keys["radial"], keys["response"][-9:]]
    keys["radial_timed"] = np.r_[keys["radial"], keys["recent"][len(view) :]]
    # Movement model with own step and team-averaged own step removed.
    keys["silent"] = np.setdiff1d(keys["movement"], [now[3], team_ix[3]])
    # Timing controls use the same static motion representation.
    keys["radial_wrong"] = np.r_[keys["radial"], keys["wrong"][-9:]]
    keys["radial_overlap"] = np.r_[keys["radial"], keys["overlap"][-9:]]
    keys["radial_hp"] = np.r_[keys["radial"], keys["recent"][-1]]
    keys["radial_gun"] = np.r_[keys["radial"], keys["recent"][-2], keys["recent"][len(view) + 1]]
    keys["radial_no_step"] = np.setdiff1d(keys["radial"], [now[3], team_ix[3]])
    keys["radial_no_hp"] = np.setdiff1d(keys["radial"], [now[5], team_ix[5]])
    keys["radial_no_gun"] = np.setdiff1d(keys["radial"], [now[1], now[4], team_ix[1], team_ix[4]])
    keys["radial_no_sight"] = np.setdiff1d(keys["radial"], [now[2], team_ix[2]])
    keys["radial_blind"] = np.r_[view, keys["radial"][len(clean) :]]
    keys["radial_team"] = np.r_[keys["survive"], which["self"][1], which["other"][1]]
    keys["radial_individual"] = np.r_[keys["survive"], which["self"][0], which["other"][0]]
    keys["radial_peer"] = np.r_[
        keys["survive"],
        add(np.stack([controls[n][k, alt] for n in ("self", "other")], 2)),
        which["self"][1],
        which["other"][1],
    ]
    return np.concatenate(blocks, axis=2).astype("f"), keys, size


def predict(d, z, x, keys, size, tasks):
    r = z["r"]
    frame = d.iloc[r]
    code = frame.groupby(["series", "map"]).ngroup().to_numpy()
    first = np.unique(code, return_index=True)[1]
    live = z["before"]
    n = x.shape[2]
    names = list(tasks)
    m = len(names)
    outputs = np.zeros((len(first), 2, n, n + m))
    y = np.stack([v[1] for v in tasks.values()], axis=2)
    for c in range(len(first)):
        for k in range(2):
            a = code == c
            if k == 0:
                a &= tasks["continuing"][0]
            take = live & a[:, None]
            v = x[take].astype(float)
            outputs[c, k] = v.T @ np.c_[v, y[take]]
    allkeys = list(keys)
    # Store only living-slot forecasts, in snapshot-major order.
    row, col = np.where(live)
    eligible = size[row, col] > 1
    forecasts = np.zeros((len(row), len(keys), m), "f")
    seen = np.zeros(len(r), bool)
    for a, b in partners(d, r, 0, "both", True):
        assert not seen[b].any()
        seen[b] = True
        np.testing.assert_array_equal(a, a[first][code])
        normal = outputs[a[first]].sum(0)
        beta = np.zeros((n, len(keys), m))
        for j, tag in enumerate(allkeys):
            ix = keys[tag]
            for k, span in enumerate([slice(0, 1), slice(1, m)]):
                mat = normal[k, ix][:, ix] + np.eye(len(ix)) * 20
                beta[ix, j, span] = np.linalg.solve(mat, normal[k, ix, n:][:, span])
        p = b[row]
        val = (x[row[p], col[p]].astype(float) @ beta.reshape(n, -1)).reshape(p.sum(), len(keys), m)
        val = val.clip(0.001, 0.98)
        val[~eligible[p], :, 0] = 0
        forecasts[p] = val
    assert seen.all()
    with np.load(OUT / "anchorloss-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        for key, tag in [(0, "view"), (63, "full"), ("peer", "peer")]:
            np.testing.assert_allclose(forecasts[:, allkeys.index(key), 0], f[tag][row, 0, col], atol=1e-6)
    return forecasts, row, col


def summaries():
    yield 63, 0
    for j, name in enumerate(NAMES):
        yield 1 << j, 0
        yield 63, 63 - (1 << j)
        yield 63, "swap_" + name
    for ref in ["peer", "role", "lag", "team", "recent", "earlier"]:
        yield 63, ref
    for name in ["team_both", "lag_both", "timed", "clean", "movement", "enhanced", "radial", "silent"]:
        yield name, 63
    for name in ["response", "wrong", "overlap"]:
        yield name, "timed"
    yield "response", "wrong"
    yield "response", "overlap"
    for name in [
        "individual",
        "pooled",
        "team_both",
        "fast",
        "rad700",
        "rad1500",
        "smooth",
        "sprint",
        "occupancy",
        "density",
        "movement",
        "individual_motion",
        "team_motion",
    ]:
        yield name, "clean"
    for ref in [
        "individual",
        "pooled",
        "fast",
        "rad700",
        "rad1500",
        "smooth",
        "sprint",
        "occupancy",
        "density",
        "movement",
    ]:
        yield "team_both", ref
    for ref in ["individual_motion", "team_motion", "density", "close", "speed", "silent"]:
        yield "movement", ref
    for name in ["movement_step", "movement_count", "movement_smooth", "movement_both", "survive_close", "radial"]:
        yield name, "movement"
    for name in ["survive_close", "old_close", "self", "other", "radial"]:
        yield name, "survive"
    yield "survive_close", "old_close"
    for ref in ["miss", "self", "other", "survive_close"]:
        yield "radial", ref
    for name in ["radial_step", "radial_response", "radial_timed"]:
        yield name, "radial"
    for ref in [
        "radial_no_step",
        "radial_no_gun",
        "radial_no_hp",
        "radial_no_sight",
        "radial_blind",
        "radial_team",
        "radial_individual",
        "radial_peer",
    ]:
        yield "radial", ref
    yield "radial_blind", 0
    yield "radial_response", "radial_wrong"
    yield "radial_response", "radial_overlap"
    yield "radial_hp", "radial"
    yield "radial_gun", "radial"
    yield "radial_timed", "radial_hp"
    yield "enhanced_response", "enhanced"


def summarize(d, z, tasks, keys, p, row, col):
    frame = d.iloc[z["r"]]
    rows = []
    names = list(keys)

    def name(x):
        if isinstance(x, str):
            return x
        if x == 63:
            return "full"
        if not x:
            return "view"
        if x.bit_count() == 1:
            return NAMES[x.bit_length() - 1]
        return "without_" + NAMES[(63 - x).bit_length() - 1]

    for step, (tag, (mask, y)) in enumerate(tasks.items()):
        ix = np.flatnonzero(mask[row])
        group = pd.factorize(frame.series.to_numpy()[row[ix]])[0]
        amount = np.bincount(group)
        k = len(amount)
        boot = np.random.default_rng(16).multinomial(k, np.full(k, 1 / k), size=5000)
        w = boot / (boot @ amount)[:, None]
        # Each live player-pause is one vote.
        truth = y[row[ix], col[ix]]
        means = p[ix, :, step].mean(0, dtype=float)
        loss = np.zeros((k, len(names)))
        for c in range(k):
            sel = ix[group == c]
            delta = p[sel, :, step].astype(float) - y[row[sel], col[sel], None]
            loss[c] = (delta * delta).sum(0)
        common = dict(task=tag, n=len(ix), snapshots=mask.sum(), events=truth.sum(), series=k)

        def stats(effect, w=w, amount=amount):
            lo, hi = np.quantile(w @ effect, [0.025, 0.975])
            return dict(
                gain=effect.sum() / amount.sum(),
                low=lo,
                high=hi,
                up=(effect > 0).sum(),
                omit=((effect.sum() - effect) / (amount.sum() - amount)).min(),
            )

        for model, ref in summaries():
            a, b = names.index(model), names.index(ref)
            rows.append(
                dict(
                    **common,
                    model=name(model),
                    ref=name(ref),
                    rate=truth.mean(),
                    estimate=means[a],
                    score=loss[:, a].sum() / len(ix),
                    base=loss[:, b].sum() / len(ix),
                    **stats(loss[:, b] - loss[:, a]),
                )
            )
        total = np.zeros(k)
        for j, feature in enumerate(NAMES):
            effect = np.zeros(k)
            for s in range(64):
                if not s & (1 << j):
                    effect += (loss[:, s] - loss[:, s + (1 << j)]) / (6 * math.comb(5, s.bit_count()))
            total += effect
            rows.append(dict(**common, model=feature, ref="shapley", **stats(effect)))
        np.testing.assert_allclose(total, loss[:, 0] - loss[:, 63], atol=1e-10)
    return rows


def subsets(d, g, tasks, keys, p, row, col):
    # Sensitivity to one pause per round, side, contact history, and
    # role-matched swaps in which *something* actually changes.
    frame = d.iloc[g["r"]]
    first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
    alt = rotate_role(g)[row, col]
    curr = g["signals"][:, 1]
    cues = curr[row, col]
    quiet = (cues[:, 2] == 0) & (cues[:, 4:].sum(1) == 0)
    masks = {
        "T": col < 5,
        "CT": col >= 5,
        "initial": first[row],
        "quiet": quiet,
        "without_steps": quiet & (cues[:, 0] == 0),
        "step": quiet & (cues[:, 0] > 0),
        "changed": (cues != curr[row, alt]).any(1),
    }
    arr = []
    names = list(keys)
    for tag in ("continuing", "all15"):
        idx = list(tasks).index(tag)
        valid, y = tasks[tag]
        for scope, flag in masks.items():
            sub = flag & valid[row]
            code = pd.factorize(frame.series.to_numpy()[row[sub]])[0]
            size = np.bincount(code)
            n = len(size)
            boot = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
            mass = boot @ size
            truth = y[row[sub], col[sub]]
            for key, ref in [("radial", 63), ("radial", "miss"), ("radial_step", "radial"), (63, "role")]:
                a, b = (p[sub, names.index(k), idx].astype(float) for k in [key, ref])
                loss, prior = (truth - a) ** 2, (truth - b) ** 2
                delta = np.bincount(code, prior - loss)
                lo, hi = np.quantile((boot @ delta) / mass, [0.025, 0.975])
                arr.append(
                    dict(
                        task=tag + "_" + scope,
                        n=len(truth),
                        events=truth.sum(),
                        series=n,
                        model="full" if key == 63 else key,
                        ref="full" if ref == 63 else ref,
                        score=loss.mean(),
                        base=prior.mean(),
                        gain=prior.mean() - loss.mean(),
                        low=lo,
                        high=hi,
                        rate=truth.mean(),
                        estimate=a.mean(),
                    )
                )
    return arr


def examples(d, h, g, z, tasks, keys, p, row, col, lag):
    # No realized branch selector. First qualifying pause and highest
    # qualifying player at that pause. Score both models on identical calls.
    r = z["r"]
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    cues = g["signals"][row, 1, col]
    quiet = (cues[:, 2:3].sum(1) == 0) & (cues[:, 4:].sum(1) == 0)
    t = lag[row, col]
    out = []
    for tag, cut, gap, dt in [("all5", 0.1, 0.03, 320), ("all15", 0.2, 0.08, 960)]:
        key = list(tasks).index(tag)
        p1 = p[:, list(keys).index("radial"), key].astype(float)
        p0 = p[:, list(keys).index(63), key].astype(float)
        for scope, filt in dict(
            any=row >= 0, quiet=quiet, quiet_step=quiet & (cues[:, 0] > 0), quiet_without=quiet & (cues[:, 0] == 0)
        ).items():
            sel = np.flatnonzero(filt & (p1 >= cut) & (p1 - p0 >= gap))
            order = sel[np.lexsort((-p1[sel], g["clock"][row[sel]], rd[row[sel]]))]
            take = order[np.unique(rd[row[order]], return_index=True)[1]]
            if len(take) < 20:
                continue
            obs = t[take] <= dt
            a = p1[take]
            b = p0[take]
            delta = (obs - b) ** 2 - (obs - a) ** 2
            code = pd.factorize(d.series.to_numpy()[r[row[take]]])[0]
            m = code.max() + 1
            boot = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=5000)
            diff = np.bincount(code, delta)
            lo, hi = np.quantile((boot @ diff) / (boot @ np.bincount(code)), [0.025, 0.975])
            out.append(
                dict(
                    task=tag,
                    model="alert_" + scope,
                    ref="full",
                    n=len(take),
                    events=obs.sum(),
                    series=m,
                    cut=cut,
                    gap=gap,
                    rate=obs.mean(),
                    estimate=a.mean(),
                    original=b.mean(),
                    score=np.mean((obs - a) ** 2),
                    base=np.mean((obs - b) ** 2),
                    gain=delta.mean(),
                    low=lo,
                    high=hi,
                    second=(obs & (t[take] >= 64)).sum(),
                    median=np.median(t[take][obs]) / 64 if obs.any() else np.nan,
                )
            )
            if tag == "all15" and scope == "quiet_step":
                for flag in [obs & (t[take] >= 64), ~obs]:
                    for ix in take[flag][:1]:
                        i = row[ix]
                        j = col[ix]
                        xy = h[r[i], -3:, :, :3]
                        dist = np.linalg.norm(xy - xy[:, j : j + 1], axis=2)
                        dist[:, ~g["live"][i] | (np.arange(10) // 5 == j // 5)] = np.inf
                        k = dist[-1].argmin()
                        print(
                            "case",
                            i,
                            g["clock"][i],
                            j,
                            k,
                            dist[:, k].round(1),
                            cues[ix].round(1),
                            p0[ix],
                            p1[ix],
                            t[ix],
                        )
    return out


def main():
    d, h, *_ = development()
    z = labels()
    g, _ = data()
    np.testing.assert_array_equal(z["r"], g["r"])
    np.testing.assert_array_equal(z["before"], g["live"])
    tasks, lag = targets(d, z)
    x, keys, size = design(h, g)
    assert np.isfinite(x).all()
    p, row, col = predict(d, z, x, keys, size, tasks)
    rows = summarize(d, z, tasks, keys, p, row, col)
    rows.extend(subsets(d, g, tasks, keys, p, row, col))
    rows.extend(examples(d, h, g, z, tasks, keys, p, row, col, lag))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tandemcue.csv", index=False, float_format="%.10f")
    print(
        table.query("task=='continuing' and (ref=='shapley' or model=='radial')")[
            ["model", "ref", "gain", "low", "high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
