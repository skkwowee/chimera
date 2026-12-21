"""Does the identity of the first casualties matter to preplant win value?

Use the held Umber blend's 29 probabilities, including the no-kill or
ambiguous first kill state. Reconstruct a law over 25 opposing pairs
within each assigned state. The 10% summary mixture has no attribution,
so distribute it proportionally within state. Remove the first victim
and, only if the shooter dies by five seconds, remove that shooter too.
No identities are imputed for additional casualties. Preserve the
branch-specific minimum counts in both payoff regressions.

For each possible removal, measure lost access to either objective,
depth behind that player, C4 pickup costs at the current position,
shared and exclusive firing lines, and remaining resource concentration.
Price differences from the average living teammate on the same side,
additively for joint losses. Fit a logistic round-value model with this
block and without it on each training fold. The true assignment enters
training only. Project fixed fractions of the integrated odds difference
onto Umberjoint's feasible winner range, holding resolution masses fixed.
Rotate losses within living teammates and substitute uniform allocation
or one-second-old pose, utility and readiness as controls, keeping
current live slots, carrier identity, kit and AWP status. Fits weight
only training rows by reciprocal square root of clocks per round.

After examining weak transfer from the full fit, isolate site pressure.
Use exp(-route/850) plus the excess over the next closest teammate,
at the site nearest C4 and half-weight at the other. If unheld use
the site of highest T proximity sum. Hold focus and live slots fixed
over lags. Use the fitted branch logistic derivative before individual
increments to price the player exposure above uniform within each side.
Losing T access lowers T value. CT loss raises it. This first-order
adjustment takes viability bounds from the original Umberjoint blend.

Field uses half the present score extrapolated one second. Its shooter
control is competitive. Pace prices just the latest one-second change
at unit strength. Other rotates among live teammates, slow delays it a
second, range uses nearest-opponent distance for individual assignment.
Wide uses 1400 distance units. Safe adds 0.075 of present site value to
pace only while both teams have three or more live players. Strength,
blocks and subsets were explored here and lack independent testing.

These conditional forecasts do not estimate effects of interventions.
All model choices and comparisons are exploratory on overlapping
development folds. Series intervals hold forecasts and choices fixed.
Run --split for each development panel, then --score, or omit both.
"""

import argparse
import time

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from keelearly16 import odds, solve
from larchearly16 import LINK, WIN, joint
from northearly16 import DEAD, TEAM
from pineearly16 import read_pine
from scipy.special import expit
from tarnearly16 import TO15, compare, normalize_p, setup


def path(s):
    return OUT / f"valeflow-{s}-local.npz"


def context():
    z = setup()
    d, h = development()[:2]
    r = z["r"]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    pose = h[r, -3::2]
    live = pose[:, 1, :, 5] > 0
    team = np.arange(10) // 5
    sign = 2 * team - 1
    peer = np.where(live, rotate(live), np.arange(10))
    z["peer"] = peer
    z["frame"] = frame
    z["live"] = live
    z["xyz"] = pose[:, 1, :, :3]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        z["pair"] = pair = f["pos"][:, 0]
        z["valid"] = valid = f["valid"]
    np.testing.assert_array_equal(pair < 50, z["code"] > 0)
    np.testing.assert_array_equal(pair[pair < 50] // 25, TEAM[z["code"][pair < 50]])
    np.testing.assert_array_equal(valid, live[:, I] & live[:, J])
    with np.load(OUT / "pressgrid-local.npz") as f:
        np.testing.assert_array_equal(live, f["live"][r])
        route = f["dist"][r, :, -2:, :, 0].astype("f")
        carrier = f["carrier"][r]
    with np.load(OUT / "pastview-local.npz") as f:
        vision = f["possible"][r, -3::2]
        blind = f["flash"][r, -3::2] > 0
    weapon = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -3::2]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -3::2].astype("f")
    slots, bag = read_pine()
    np.testing.assert_array_equal(slots, r)
    np.testing.assert_array_equal(carrier, (inv[:, 1, :, 0] > 0) & live)
    count = z["count"][:, team]
    mates = (team == team[:, None]) & ~np.eye(10, dtype=bool)
    other = mates & live[:, None, :]
    enemies = (team != team[:, None]) & live[:, None, :]
    urgent = np.exp(-z["clock"][:, None] / 22)
    row = np.arange(n)

    def describe(k):
        p = pose[:, k]
        hp = p[:, :, 5] / 100
        armor = p[:, :, 6] / 100
        gear = (p[:, :, 7] / 5000).clip(0, 1)
        ready = (weapon[:, k, :, 0] >= 4) & (weapon[:, k, :, 1] > 0) & (weapon[:, k, :, 2] == 0) & ~blind[:, k]
        power = (0.3 + 0.35 * hp + 0.25 * gear + 0.1 * ready) * live
        smoke = inv[:, k, :, 1]
        util = inv[:, k, :, 1:6].sum(2) / 4
        near = np.exp(-route[:, :, k] / 850) * live[:, None, :]
        focus = np.where(carrier.any(1), (carrier[:, None] * near).sum(2).argmax(1), near[:, :, :5].sum(2).argmax(1))
        site = near[row, focus]
        away = near[row, 1 - focus]
        dist = np.linalg.norm(p[:, None, :, :3] - p[:, :, None, :3], axis=3)
        support = np.where(other, dist, 5000).min(2)
        contest = np.where(enemies, dist, 5000).min(2)
        clear = vision[:, k] & enemies & live[:, :, None] & ready[:, :, None]
        alone = (clear & (clear.sum(1)[:, None, :] == 1)).any(2)
        threatened = clear.any(1)

        def depth(x):
            replacement = np.where(other, x[:, None, :], 0).max(2)
            return (x - replacement).clip(0)

        def share(x):
            total = (x * live).reshape(n, 2, 5).sum(2)
            return x / total[:, team].clip(0.1)

        def pack(*blocks):
            u = np.stack(blocks, 2) * live[:, :, None]
            v = u.reshape(n, 2, 5, -1).sum(2)
            diff = (u - v[:, team] / count[:, :, None]) * live[:, :, None]
            return (sign[None, :, None] * diff).astype("f")

        reach = route[row, focus, k]
        timer = z["clock"][:, None] - 3.2 - reach / 220
        miss = expit(timer / 2) - expit((timer - support / 220) / 2)
        recovery = expit((support - contest) / 450)
        drop = carrier * recovery
        keep = power * site
        return dict(
            arms=pack(
                hp,
                armor,
                gear,
                util,
                smoke,
                bag[:, :, 0],
                bag[:, :, 4],
                ready,
                share(power),
                share(gear),
                depth(gear),
                depth(hp),
            ),
            site=pack(
                site,
                away,
                keep,
                depth(site),
                depth(away),
                share(keep),
                site * urgent,
                depth(keep) * urgent,
                np.exp(-support / 500),
                np.exp(-contest / 500),
                alone,
                threatened,
                clear.any(2),
            ),
            bomb=pack(
                carrier,
                carrier * site,
                drop,
                drop * urgent,
                carrier * miss,
                carrier * np.exp(-support / 500),
                carrier * threatened,
            ),
        )

    current = describe(1)
    older = describe(0)
    z["block"] = current
    z["lag"] = np.concatenate(list(older.values()), 2)
    z["role"] = np.concatenate(list(current.values()), 2)
    z["size"] = frame.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
    return z


def build(z, split):
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    code = z["code"]
    active = z["pair"] < 50
    first = np.minimum(z["pair"], 49)
    loss = (np.eye(10)[J[first]] + DEAD[code, None] * np.eye(10)[I[first]]) * active[:, None]
    assert np.all(loss <= z["live"])
    marker = z["mark"]
    case = z["state"]
    offset = z["offset"]
    attr = z["role"]
    actual = (attr * loss[:, :, None]).sum(1)
    ix = np.arange(len(code))
    x = z["value"]
    n = use.sum()
    grid = np.c_[x, case[ix, offset[code]], marker[code]]
    k = x.shape[1]
    m = k + case.shape[2]
    t = grid.shape[1]
    obj = z["y"]
    bank = {}
    for j, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(z["series"][a]) & set(z["series"][b])
        assert not np.isin(z["frame"].iloc[a].index, z["frame"].iloc[b].index).any()
        # Train on assigned branches, score all 29. The denominator
        # is a separate matched fit without player-level deviations.
        for name, features in (("bare", grid[a]), ("priced", np.c_[grid[a], actual[a]])):
            co = solve(features, obj[a], z["size"][a] ** -0.5, 35)
            v = (x[b] @ co[:k] + co[-1])[:, None]
            eta = v + (case[b] @ co[k:m])[:, offset] + marker @ co[m:t]
            place = b[use]
            bank.setdefault(name, np.full((n, 29), np.nan))[place] = eta
            if name == "priced":
                u = co[t:-1]
                bank.setdefault("weight", np.full((n, len(u)), np.nan))[place] = u
        if j % 15 == 0:
            print(split, j, round(time.perf_counter() - start, 1), flush=True)
    for value in bank.values():
        assert np.isfinite(value).all()
    np.savez(path(split), r=z["r"][use], **bank)
    print(split, round(time.perf_counter() - start, 1), flush=True)


def pressure(z, ix, q, real, new, uniform, eta):
    # A first-order alternative. Starting at the fitted 29-state
    # logits, shift that state's win probability by its logistic
    # derivative times lost access in nominal log-odds units.
    # Subtract the same calculation under uniform casualties, so
    # only the assignment within a state can change the answer.
    n = len(ix)
    prob = expit(eta)
    jac = prob * (1 - prob) * q

    def project(law):
        dead = np.zeros((n, 10))
        victim = dead.copy()
        opening = dead.copy()
        early = dead.copy()
        for j in range(28):
            side = 5 * TEAM[j + 1]
            t = (law[:, j] - uniform[:, j]).reshape(n, 5, 5)
            scale = jac[:, j + 1, None]
            item = scale * t.sum(1)
            victim[:, 5 - side : 10 - side] += item
            source = t.sum(2) * scale
            opening[:, side : side + 5] += source
            dead[:, 5 - side : 10 - side] += item
            if DEAD[j + 1]:
                dead[:, side : side + 5] += source
            if j == 13:
                early = dead.copy()
        np.testing.assert_allclose(dead.reshape(n, 2, 5).sum(2), 0, atol=1.0e-8)
        return dead, victim, opening, early

    dead, first, shooter, early = project(real)
    others = project(new)[0]
    live = z["live"][ix]
    peer = z["peer"][ix]
    sign = 2 * (np.arange(10) // 5) - 1
    row = np.arange(n)
    with np.load(OUT / "pressgrid-local.npz") as f:
        route = f["dist"][z["r"][ix], :, :, :, 0].astype(float)
        c = f["carrier"][z["r"][ix]]
        np.testing.assert_array_equal(f["ages"], [128, 64, 0])
    near = np.exp(-route[:, :, -1] / 850) * live[:, None, :]
    focus = np.where(c.any(1), (c[:, None] * near).sum(2).argmax(1), near[:, :, :5].sum(2).argmax(1))

    def occupation(k, scale=850.0):
        access = np.exp(-route[:, :, k] / scale) * live[:, None, :]
        ranked = access.reshape(n, 2, 2, 5)
        best = ranked.max(3)
        backup = np.partition(ranked, -2, axis=3)[:, :, :, -2]
        depth = (ranked - backup[:, :, :, None]).clip(min=0)
        assert np.allclose(depth.sum(3), best - backup)
        return np.stack((access, depth.reshape(access.shape)), axis=2)

    current = occupation(-1)
    prior = occupation(-2)
    initial = occupation(-3)

    def score(p, other=0.5):
        return (p[row, focus] + other * p[row, 1 - focus]).sum(1) * sign

    now = score(current)
    old = score(prior)
    slope = now - old
    shift = now + slope

    def change(x, mass=dead):
        return (x * mass).sum(1)

    direct = change(shift)
    velocity = change(slope)
    changed = current - prior
    wrong_slope = np.take_along_axis(slope, peer, axis=1)

    with np.load(OUT / "radargrid-local.npz") as f:
        a = f["dist"][z["r"][ix], :, :, :, 0]
        np.testing.assert_array_equal(route, a[:, :, ::2])
    half = np.exp(-a[:, :, -2] / 850) * live[:, None, :]
    before = half.reshape(n, 2, 2, 5)
    alternative = np.partition(before, -2, axis=3)[:, :, :, -2]
    depth = (before - alternative[:, :, :, None]).clip(min=0)
    partial = np.stack((half, depth.reshape(half.shape)), 2)

    # Retain exact expected losses on each side, assign each loss
    # proportional to exp(-distance to nearest opponent / 450).
    xyz = z["xyz"][ix]
    cross = np.linalg.norm(xyz[:, :5, None, :] - xyz[:, None, 5:, :], axis=3)
    proximity = np.exp(-cross / 450) * live[:, :5, None] * live[:, None, 5:]
    edge = np.stack([proximity.max(2), proximity.max(1)], axis=1)
    allocation = edge / edge.sum(2, keepdims=True)
    equal = live.reshape(n, 2, 5) / z["count"][ix, :, None]
    cost = np.eye(2)[1 - TEAM[1:]] + DEAD[1:, None] * np.eye(2)[TEAM[1:]]
    by_range = ((allocation - equal) * (jac[:, 1:] @ cost)[:, :, None]).reshape(n, 10)
    np.testing.assert_allclose(by_range.reshape(n, 2, 5).sum(2), 0, atol=1.0e-7)
    bonus = change(now) * (~z["small"][ix]) * 0.15
    # Team advance and objective access without casualty weighting.
    # Keep the original sign convention for roster contribution.
    motion = -slope.sum(1)
    return dict(
        field=direct,
        still=change(now),
        back=change(old),
        stale=change(2 * old - score(initial)),
        rotate=change(np.take_along_axis(shift, peer, axis=1)),
        source=change(shift, shooter),
        only=change(shift, first),
        response=change(shift, dead - first),
        immediate=change(shift, early),
        later_loss=change(shift, dead - early),
        slope=velocity,
        pace=2 * velocity,
        pace_slow=2 * change(old - score(initial)),
        pace_other=2 * change(wrong_slope),
        pace_pair=change(slope, first + shooter),
        pace_actor=2 * change(slope, shooter),
        pace_fresh=2 * change(slope, others),
        pace_victim=2 * change(slope, first),
        pace_t=2 * change(slope * (sign < 0)),
        pace_ct=2 * change(slope * (sign > 0)),
        pace_exclusive=2 * change(score(changed[:, :, 1:])),
        pace_common=2 * change(score(changed[:, :, :1])),
        pace_focus=2 * change(score(changed, 0)),
        pace_away=2 * change(score(changed[:, ::-1], 0)),
        pace_fast=4 * change(now - score(partial)),
        pace_long=change(now - score(initial)),
        pace_gain=2 * change(score(changed.clip(0))),
        pace_loss=2 * change(score(changed.clip(max=0))),
        pace_close=2 * change(score(occupation(-1, 450) - occupation(-2, 450))),
        pace_wide=2 * change(score(occupation(-1, 1400) - occupation(-2, 1400))),
        pace_warp=2 * velocity + change(now) * 0.15,
        pace_safe=2 * velocity + bonus,
        pace_range=2 * change(slope, by_range),
        safe_range=2 * change(slope, by_range) + bonus,
        safe_slow=2 * change(old - score(initial)) + bonus,
        safe_other=2 * change(wrong_slope) + bonus,
        safe_actor=2 * change(slope, shooter) + bonus,
        safe_static=bonus,
        fresh_field=change(shift, others),
        focus=change(score(2 * current - prior, 0)),
        opposite=change(score((2 * current - prior)[:, ::-1], 0)),
        secure=change(score((2 * current - prior)[:, :, 1:])),
        entry=change(score((2 * current - prior)[:, :, :1])),
        echo=change(np.take_along_axis(slope, peer, axis=1) + now),
        halfmove=change(now + 0.5 * slope),
        sprint=change(now + 2 * slope),
        close=change(score(2 * occupation(-1, 450) - occupation(-2, 450))),
        wide=change(score(2 * occupation(-1, 1400) - occupation(-2, 1400))),
        motion=0.1 * motion,
        field_motion=direct + 0.1 * motion,
    )


def assignments(s, r, valid):
    n = len(r)

    def read(file, key):
        with np.load(OUT / f"{file}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            return f[key].astype(float)

    q = normalize_p(read(f"umbereval-{s}", "blend"))
    fresh = read(f"umbereval-{s}", "first").reshape(n, 2, 2, 50).sum(2)
    prior = read(f"northprior-{s}", "edge_blend")
    conditional = (read(f"larchnet-{s}-linked", "cond") + read(f"tarnnet-{s}-current", "cond")) / 2
    prior = prior / prior.sum(2, keepdims=True).clip(min=1e-30) * fresh.sum(2, keepdims=True)
    assert (prior * ~valid[:, None]).max() <= 1e-9
    assert (fresh * ~valid[:, None]).max() <= 1e-9
    detail = (prior[:, :, :, None] * conditional).reshape(n, 4, 25, 7).transpose(0, 1, 3, 2).reshape(n, 28, 25)
    raw = detail.sum(2)
    checked = normalize_p(np.c_[(1 - raw.sum(1)).clip(0), raw])
    guard = read(f"reednet-{s}-guard", "fight")
    np.testing.assert_allclose(0.9 * checked + 0.1 * guard, q, atol=2e-6)
    uniform = valid.reshape(n, 2, 25)[:, TEAM[1:]]
    uniform = uniform.astype(float) / uniform.sum(2, keepdims=True)

    def lift(a):
        den = a.sum(2, keepdims=True)
        return np.where(den > 1e-12, a / den.clip(min=1e-12), uniform)

    other = (fresh[:, :, :, None] * conditional).reshape(n, 4, 25, 7).transpose(0, 1, 3, 2).reshape(n, 28, 25)
    return q, lift(detail), lift(other), uniform


def projected(z, s):
    with np.load(path(s)) as f:
        r = f["r"]
        raw = f["priced"]
        bare = f["bare"]
        weight = f["weight"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    n = len(r)
    q, real, new, uniform = assignments(s, r, z["valid"][ix])
    peer = z["peer"][ix]
    actor = np.stack([I.reshape(2, 25)[TEAM[1:]], J.reshape(2, 25)[TEAM[1:]]])

    def expectation(cost, law=real, opener=True):
        # The opener and first victim are always on opposite teams.
        # Iterate over branches to keep the scratch array small.
        out = expit(raw[:, 0]) * q[:, 0]
        for j in range(28):
            v = raw[:, j + 1, None] + cost[:, actor[1, j]]
            if opener and DEAD[j + 1]:
                v += cost[:, actor[0, j]]
            out += q[:, j + 1] * (expit(v) * law[:, j]).sum(1)
        return out

    costs = {}
    k = 0
    for name, v in z["block"].items():
        stop = k + v.shape[2]
        costs[name] = (v[ix] * weight[:, None, k:stop]).sum(2)
        k = stop
    cost = sum(costs.values())
    lag = (z["lag"][ix] * weight[:, None]).sum(2)
    np.testing.assert_allclose(cost.reshape(n, 2, 5).sum(2), 0, atol=2e-6)
    wrong = np.take_along_axis(cost, peer, 1)
    base = (expit(bare) * q).sum(1)
    mean = (expit(raw) * q).sum(1)
    updated = expectation(cost)
    flat = expectation(cost, uniform)
    p = dict(
        bare=base,
        zero=mean,
        player=updated,
        flat=flat,
        wrong=expectation(wrong),
        lag=expectation(lag),
        victim=expectation(cost, opener=False),
        fresh=expectation(cost, new),
    )
    for name, v in costs.items():
        p[name] = expectation(v)
        p["no_" + name] = expectation(cost - v)
    extra = pressure(z, ix, q, real, new, uniform, raw)
    return r, ix, q, p, extra


def value(z, split, rows):
    r, ix, q, p, extra = projected(z, split)
    frame = z["frame"].iloc[ix].reset_index(drop=True)
    target = z["truth"][ix] @ TO15
    truth = target @ WIN
    for policy in ("clock", "review"):
        with np.load(OUT / f"umberjoint-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            ref = f["blend"]
        baseline = ref @ WIN
        flow = ref @ LINK
        context = ref[:, [1, 3]] / flow[:, :2].clip(min=1e-12)
        bound = flow[:, 3]
        upper = 1 - flow[:, 2]

        def update(left, right, rate, baseline=baseline, bound=bound, upper=upper):
            y = expit(odds(baseline) + rate * (odds(p[left]) - odds(p[right])))
            return y.clip(bound, upper)

        v = {
            "blend": baseline,
            "price": update("player", "bare", 0.5),
            "small": update("player", "bare", 0.2),
            "full": update("player", "bare", 1),
            "assign": update("player", "flat", 0.5),
            "exact": update("player", "flat", 1),
            "screen": update("player", "zero", 0.5),
            "prior": update("zero", "bare", 0.5),
        }
        for k in ("victim", "wrong", "lag", "fresh", "flat", "arms", "site", "bomb", "no_site", "no_bomb", "no_arms"):
            v[k] = update(k, "bare", 0.5)
        v.update({"bare_pay": p["bare"], "actor_pay": p["player"], "wrong_pay": p["wrong"], "flat_pay": p["flat"]})
        for k in ("arms", "site", "bomb", "no_arms", "no_site", "no_bomb", "lag", "wrong", "fresh"):
            v["assign_" + k] = update(k, "flat", 0.5)
        for k, delta in extra.items():
            v[k] = (baseline + 0.5 * delta).clip(bound, upper)
        v["half_field"] = (baseline + 0.25 * extra["field"]).clip(bound, upper)
        v["full_field"] = (baseline + extra["field"]).clip(bound, upper)
        scores = {k: dict(win=(truth - y) ** 2) for k, y in v.items()}
        tests = [("blend", k) for k in v if k != "blend"]
        tests.extend(
            [(k, "price") for k in ("wrong", "lag", "fresh", "flat", "no_arms", "no_site", "no_bomb", "victim")]
        )
        tests.extend([(k, "actor_pay") for k in ("bare_pay", "wrong_pay", "flat_pay")])
        tests.extend([("assign_" + k, "assign") for k in ("wrong", "lag", "fresh", "no_arms", "no_site", "no_bomb")])
        tests.extend(
            [
                (k, "field")
                for k in (
                    "rotate",
                    "source",
                    "back",
                    "stale",
                    "echo",
                    "only",
                    "still",
                    "fresh_field",
                    "opposite",
                    "assign_site",
                    "motion",
                )
            ]
        )
        tests.extend([("rotate", "still"), ("entry", "field"), ("secure", "field"), ("motion", "field_motion")])
        tests.extend(
            [
                ("pace_" + k, "pace")
                for k in ("actor", "other", "slow", "victim", "pair", "fresh", "common", "exclusive", "long", "fast")
            ]
        )
        tests.append(("pace_range", "pace"))
        tests.extend(
            [
                (k, "pace_safe")
                for k in ("safe_static", "safe_actor", "safe_other", "safe_slow", "safe_range", "pace", "pace_wide")
            ]
        )
        compare(rows, split, policy, "all", frame, scores, tests, r >= 0)
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        smaller = [
            ("blend", k)
            for k in (
                "price",
                "assign",
                "full",
                "screen",
                "field",
                "still",
                "full_field",
                "slope",
                "rotate",
                "motion",
                "field_motion",
                "pace",
                "pace_actor",
                "pace_other",
                "pace_slow",
                "pace_safe",
                "pace_range",
            )
        ] + [("wrong", "price"), ("flat", "price")]
        for tag, mask in dict(
            first=first,
            later=~first,
            small=z["small"][ix],
            large=~z["small"][ix],
            danger=q[:, 0] < 0.5,
            quiet=q[:, 0] >= 0.5,
            urgent=z["clock"][ix] <= 25,
        ).items():
            compare(rows, split, policy, tag, frame, scores, smaller, mask)
        save = {
            k: joint(flow, context, v[k])
            for k in (
                "price",
                "full",
                "assign",
                "screen",
                "small",
                "field",
                "full_field",
                "still",
                "rotate",
                "motion",
                "field_motion",
                "pace",
                "pace_actor",
                "pace_other",
                "pace_slow",
                "pace_fresh",
                "pace_warp",
                "pace_safe",
                "pace_wide",
                "pace_range",
                "safe_range",
                "safe_slow",
                "safe_other",
                "assign_site",
            )
        }
        np.savez(OUT / f"valeflow-{split}-{policy}-local.npz", r=r, **save)
    print(split, flush=True)


def report(z):
    rows = []
    for s in SPLITS:
        value(z, s, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "valeflow.csv", index=False, float_format="%.10f")
    print(
        df.query("split=='strict' and policy=='review' and scope=='all' and model in ['pace','field','pace_safe']")[
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    z = context()
    if args.split or not args.score:
        if args.split:
            build(z, args.split)
            return
        for s in SPLITS:
            build(z, s)
    report(z)


if __name__ == "__main__":
    main()
