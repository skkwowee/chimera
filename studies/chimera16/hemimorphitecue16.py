"""Hemimorphite. Does a firing window help after a gun wound?

Development spectator analysis. Start on a Rhodonite wound at the end
of the hit tick. Also issue separate forecasts 8 and 16 ticks later
for pairs still alive, round active and preplant, using Scorodite's
cohort. All clocks may overlap. Each asks which duelist will discharge
a gun first in the next eight ticks (shooter, wounded, tie, neither),
and who next deals opposing gun HP to either within the same interval
(shooter, wounded, anyone else, none or simultaneous links). Other
targets are four-way survival at tick +128 from the wound, a Scorodite
trade by then, and wounded-side win. All outcomes stop at round end.
Shots need not be directed at the other duelist.

Primary strict impact comparison: four-way damage Brier from the full
firing sequence versus direct. In each training fold estimate the
chance neither, only the shooter, only the wounded player or both
fire, and a distribution of exact ticks given both fire. For this
last part tabulate each role's first shot separately, shrink from
weapon group plus last shot age and prior gap to weapon and age then
to age and a global histogram. Multiply the two distributions to
order the shots. This conditional independence is an approximation.
Estimate the damage outcomes given each of six firing states on
training rows. Integrate held probabilities. Reprice survival, trade
and round win conditional on next damage in the same way. No true
future action enters a held forecast except the hindsight diagnostic.

Direct uses a regularized linear probability model on weapon family
and subtype proxies, recent shots, reload, clip, motion, aim, cover,
support and round features. The two sequence stages add regularized
state indicators and interactions with aim and health. Clip and
renormalize categorical outputs. Controls replace only the timing
histograms, keeping the probability of both firing fixed. Common
uses pooled timing per role, old uses the gun history 8 ticks earlier,
wrong assigns a live teammate's history if possible. Profile still
uses current gun type. Inventory identifies AWP, AK, M4A1-S and M4A4
only where current weapon family at impact agrees. The delayed tests
keep that impact equipment proxy. No claims of intent or perception.
Exploratory follow-up after the firing sequence improved shot order
but lost to direct for damage at impact. Pace extrapolates an approximate
next shot delay from up to two preceding gaps of 4..12 ticks, fallback
6 for rifles or 9 for other groups. Use a four tick delay when no shot
in the last eight ticks. Project shifts the opponent and shooter along
their prior 8 ticks of movement for this delay, and measures nearest
distance from the current bore to projected head, chest and waist.
Fixed freezes movement. Reverse flips it. Tick4 moves both for four
ticks. These are probes with no ballistics, recoil correction or checks
for collisions. They only supplement existing wall and smoke features.
Mixed uses Fixed for the chance of both players firing, then a joint
clock table by the two recent shot ages and weapon proxies, smoothed
with 12 examples from the schedule model. Apply the change in the
six firing probabilities versus Fixed to the previously estimated
conditional damage probabilities. Add this difference to Fixed's
damage prediction and propagate the changes to later outcomes.
Mixed_common substitutes the pooled timing histogram. All comparisons
after the primary test are exploratory. Each alert takes the earliest
qualifying clock per round, ties by victim slot. Order calls the wounded
player shooting strictly first, damage calls their unique hit first.
Lead to successful shot or damage is in seconds. Report survival at
tick +128 and wounded side wins among successes only.
Strict excludes both teams, event and map. Teams retains map,
maps omits the map only. Resample series with fits held fixed.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT
from peonycue16 import slot
from petalitecue16 import first
from rhodonitecue16 import groups, load
from scoroditebank16 import read
from tidetail16 import intervals

UNIT = 10_000_000
END = 8


def firelog(e):
    r, t, i, _, gun, kind, _ = e.T
    assert t.max() < UNIT - 256 and (t >= 0).all()
    m = (gun == 1) & (kind == 2) & (i >= 0)
    return np.unique((10 * r[m] + i[m]) * UNIT + t[m])


def past(seq, key):
    p = np.searchsorted(seq, key, side="right")
    recent = p[..., None] - np.arange(1, 4)
    age = np.where(recent >= 0, key[..., None] - seq[recent.clip(0)], 999).clip(max=999)
    assert (age >= 0).all()
    count = p - np.searchsorted(seq, key - 31)
    return age, count


def future(seq, key):
    p = np.searchsorted(seq, key, side="right")
    lag = np.where(p < len(seq), seq[p.clip(max=len(seq) - 1)] - key, 999)
    assert (lag > 0).all()
    return lag.clip(max=999)


def injuries(z, e):
    # Earliest unique opposing gun link toward either player.
    r, t, i, j, gun, kind, amt = e.T
    yes = (gun == 1) & (kind == 0) & (amt > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    ev = e[yes]
    L, H = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    count = H - L
    n = len(L)
    row = np.repeat(np.arange(n), count)
    ix = np.arange(len(row)) + (H - count.cumsum())[row]
    _, tick, k, v = ev[ix, :4].T
    dt = tick - z["clock"][row]
    a = z["i"][row]
    b = z["j"][row]
    valid = (dt > 0) & (dt <= END) & ((v == a) | (v == b))
    data = np.full((n, 10), 999)
    np.minimum.at(data, (row[valid], k[valid]), dt[valid])
    lag = data.min(1)
    one = (lag <= END) & ((data == lag[:, None]).sum(1) == 1)
    source = data.argmin(1)
    if z["age"] == 0:
        u = np.arange(n)
        np.testing.assert_array_equal(data[u, z["i"]], np.where(z["rel"][:, 0] <= END, z["rel"][:, 0], 999))
        np.testing.assert_array_equal(data[u, z["j"]], np.where(z["rel"][:, 1] <= END, z["rel"][:, 1], 999))
    return np.select([one & (source == z["i"]), one & (source == z["j"]), one], [0, 1, 2], 3), lag


def expose(z, sign, delay, poise):
    # Extrapolate short-run movement toward fixed forward rays.
    u = np.arange(len(z["r"]))[:, None]
    pair = np.c_[z["i"], z["j"]]
    idx = 2 + z["age"] // 8
    now = z["x"][:, idx][u, pair]
    prev = z["x"][:, idx - 1][u, pair]
    diff = (now[..., :3] - prev[..., :3]) * (prev[..., 5:6] > 0)
    rel = now[:, ::-1, :3] - now[..., :3] + sign * (diff[:, ::-1] - diff) * delay[..., None] / 8
    src = 64 - 18 * now[..., 11]
    target = 64 - 18 * now[:, ::-1, 11]
    base = rel.copy()
    base[..., 2] += target - src
    yaw, pitch = np.moveaxis(np.deg2rad(now[..., 3:5]), -1, 0)
    vector = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

    def miss(delta):
        depth = (delta * vector).sum(2)
        delta = delta - depth[..., None] * vector
        return np.where(depth > 0, np.linalg.norm(delta, axis=2), 9999)

    head = miss(base)
    base[..., 2] -= 18
    chest = miss(base)
    base[..., 2] -= 13
    belt = miss(base)
    center = np.minimum(chest, belt)
    risk = np.maximum(np.exp(-head / 9), np.exp(-center / 16))
    sight = poise[:, :, 0]
    fast = poise[:, :, 1]
    still = poise[:, :, 2]
    return np.stack(
        [
            risk,
            np.exp(-head / 8),
            np.exp(-center / 8),
            risk * sight,
            risk * sight * fast,
            risk * still,
            risk * (now[:, ::-1, 5] < 30),
            risk * np.exp(-delay / 6),
        ],
        -1,
    )


def extra(z, b, lag, gap, hist, subtype):
    # Rough cycle length is a modeling choice, not a weapon spec.
    prior = hist[..., 2] - hist[..., 1]
    fallback = np.where(np.isin(subtype, [2, 3, 4, 6]), 6.0, 9.0)
    good = (gap >= 4) & (gap <= 12)
    double = good & (prior >= 4) & (prior <= 12)
    cycle = np.where(double, (gap + prior) / 2, np.where(good, gap, fallback))
    fast = lag <= 8
    due = np.where(fast, (cycle - lag).clip(1, 8), 4.0)
    ready = b["activity"][:, :, 0, 4]
    busy = b["activity"][:, :, 0, 8]
    hit = b["relation"][:, :, 0, 0]
    prob = 1 / (1 + np.exp(due - due[:, ::-1])) * ready
    early = prob * fast * fast[:, ::-1]
    pace = np.stack(
        [
            np.minimum(lag, 8),
            good * fast,
            double * fast,
            due,
            cycle * fast,
            early,
            early * hit,
            prob * hit,
            busy * ready * hit,
            (lag <= 2) * ready,
            (due < 3) * fast,
            (due >= 6) * fast,
            (due + cycle <= 8) * fast,
        ],
        -1,
    )
    n = len(z["r"])
    poise = np.stack([b["loc"][:, :, 0, 4], busy, b["dynamic"][:, :, 0, 7]], -1)
    return {
        **{
            name: np.c_[pace.reshape(n, -1), expose(z, sign, dt, poise).reshape(n, -1)]
            for name, sign, dt in [
                ("project", 1, due),
                ("reverse", -1, due),
                ("fixed", 0, due),
                ("tick4", 1, np.full_like(due, 4.0)),
            ]
        },
        "pace": pace.reshape(n, -1),
    }


def sample(d, raw, bank, e, age):
    b = {k: v[bank["age"] == age] for k, v in bank.items()}
    z = {k: val[b["idx"]] for k, val in raw.items()}
    for key in ("i", "j", "r", "tick", "pair", "win"):
        np.testing.assert_array_equal(b[key], z[key])
    n = len(z["i"])
    u = np.arange(n)[:, None]
    pair = np.c_[z["i"], z["j"]]
    np.testing.assert_array_equal(pair, b["order"][:, :, 0])
    z["age"] = age
    z["clock"] = z["tick"] + age
    z["frame"] = d.iloc[z["r"]].reset_index(drop=True)
    x = z["x"][:, 2 + age // 8]
    alive = x[:, :, 5] > 0
    np.testing.assert_array_equal(alive, (z["now"][:, :, 5] > 0) & (z["lag"] > age))
    peer = rotate(alive)[u, pair]
    seq = firelog(e)
    clock = (10 * z["r"][:, None] + pair) * UNIT + z["clock"][:, None]
    hist, num = past(seq, clock)
    old, _ = past(seq, clock - 8)
    wrong, _ = past(seq, clock + (peer - pair) * UNIT)
    shot = future(seq, clock)
    assert np.all((shot > END) | (shot <= z["remaining"][:, None] - age))
    if age != 8:
        np.testing.assert_array_equal(num, z["n" + str(age)][u, pair])
        np.testing.assert_array_equal(np.where(hist[..., 0] <= 31, hist[..., 0], 64), z["age" + str(age)][u, pair])
    act = b["activity"]
    np.testing.assert_array_equal(act[:, :, 0, 9], num)
    hp, dt = injuries(z, e)
    a, v = shot.T
    both = (a <= END) & (v <= END)
    choice = np.select([both & (a < v), both & (v < a), both, a <= END, v <= END], [3, 4, 5, 1, 2], 0)
    direct = np.eye(6)[choice]
    order = np.c_[direct[:, 1] + direct[:, 3], direct[:, 2] + direct[:, 4], direct[:, 5], direct[:, 0]]
    joint = np.c_[direct[:, :3], both]
    fate = np.eye(4)[(z["pair"] <= 128) @ np.array([1, 2])]
    z.update(shot=shot, hp=hp, dt=dt, choice=choice, both=both)
    truth = dict(
        fire=direct,
        order=order,
        joint=joint,
        damage=np.eye(4)[hp],
        survival=fate,
        trade=b["trade"][:, None].astype(float),
        win=z["win"][:, None].astype(float),
    )
    kit = z["kit"][u, pair]
    kind = kit[..., 12]
    subtype = np.select(
        [(kind == 4) & (kit[..., 6] > 0), *((kind == 5) & (kit[..., k] > 0) for k in [7, 8, 9])],
        [1, 2, 3, 4],
        np.select([kind == 4, kind == 5, kind == 6], [5, 6, 7], 0),
    )
    z.update(subtype=subtype, hist=hist)
    lag = hist[..., 0]
    gap = hist[..., 1] - lag
    parts = [
        act[:, :, 0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13]],
        b["relation"][:, :, 0, [0, 1, 3]],
        b["wall"][:, :, :4],
        b["loc"][:, :, 0, [3, 4]],
        b["relation"][:, :, 1:, :].max(2),
        b["loc"][:, :, 1:, 4].sum(2, keepdims=True),
        np.eye(8)[subtype],
        (x[u, pair, 8] / 30)[..., None],
        np.stack([lag == 0, lag <= 4, (gap <= 7) & (lag <= 8), num > 1], -1),
    ]
    move = b["dynamic"][:, :, 0, [0, 3, 5, 7, 9, 10]].reshape(n, -1)
    core = np.column_stack([b["info"][:, 0, :59], *(v.reshape(n, -1) for v in parts)])
    basic = np.c_[core, move]
    # Indicator responses differ for subjects with an open line,
    # recent fire, low hp or a settled crosshair.
    cross = np.column_stack(
        [
            np.ones(n),
            *(
                q.reshape(n, -1)
                for q in [
                    b["relation"][:, :, 0, 0],
                    act[:, :, 0, 8],
                    act[:, :, 0, 0] / 100,
                    act[:, :, 0, 4],
                    b["loc"][:, :, 0, 4],
                ]
            ),
        ]
    )
    z["extra"] = extra(z, b, lag, gap, hist, subtype)
    return z, truth, basic, core, cross, dict(real=hist, old=old, wrong=wrong)


def profiles(z, clock, split):
    # For a pair that will both fire, estimate the chance each gets
    # their first shot on relative tick 1..8 from training pairs.
    n = len(z["i"])
    role = np.broadcast_to(np.arange(2), (n, 2))
    gun = z["subtype"]

    def code(a, age):
        _, r = np.unique(a.ravel(), return_inverse=True)
        h = r.reshape(n, 2)
        return h, age

    terms = {}
    for tag, rec in clock.items():
        lag = rec[..., 0]
        gap = rec[..., 1] - lag
        recent = np.minimum(lag, 16)
        interval = np.where(lag <= 12, np.minimum(gap, 10), 10)
        terms[tag] = [
            code(role * 17 + recent, 16),
            code((role * 17 + recent) * 8 + gun, 30),
            code(((role * 17 + recent) * 8 + gun) * 11 + interval, 40),
        ]
    sub = {
        "schedule": ("real", 3),
        "age": ("real", 1),
        "weapon": ("real", 2),
        "common": ("real", 0),
        "wrong": ("wrong", 3),
        "old": ("old", 3),
    }
    if split != "strict":
        sub = {k: sub[k] for k in ["schedule", "common", "old"]}
    # Same gun age and broad family pairing can couple firing ticks.
    lag = np.minimum(clock["real"][..., 0], 16)
    family = lag * 8 + gun
    group = family[:, 0] * 136 + family[:, 1]

    def estimate(a, b):
        train = a & z["both"]
        observed = z["shot"][train].ravel() - 1

        def lookup(term, prior):
            key, k = term
            need = key[b]
            height = key.max() + 1
            idx = key[train].ravel() * END + observed
            tab = np.bincount(idx, minlength=height * END).reshape(-1, END)
            count = tab[need]
            return (count + k * prior) / (count.sum(2, keepdims=True) + k)

        base = lookup((role, 1), 1 / END)
        values = {}
        for tag, q in terms.items():
            p = base
            values[tag, 0] = p
            for j, term in enumerate(q, 1):
                p = lookup(term, p)
                values[tag, j] = p
        forecasts = {}
        for tag, idx in sub.items():
            p = values[idx]
            match = p[:, 0, :, None] * p[:, 1, None, :]
            placed = np.c_[
                np.triu(match, 1).sum((1, 2)), np.tril(match, -1).sum((1, 2)), np.trace(match, axis1=1, axis2=2)
            ]
            np.testing.assert_allclose(placed.sum(1), 1)
            forecasts[tag] = placed
        cell = group[train] * 3 + z["choice"][train] - 3
        counts = np.bincount(cell, minlength=136 * 136 * 3).reshape(-1, 3)[group[b]]
        forecasts["pair"] = (counts + 12 * forecasts["schedule"]) / (12 + counts.sum(1, keepdims=True))
        return forecasts

    return estimate


def norm(a):
    p = a.clip(0, 1)
    if a.shape[-1] == 1:
        return p
    mass = p.sum(-1, keepdims=True)
    assert mass.min() > 0
    return p / mass


def apply(tr, te, label, reg=500):
    m = tr.shape[1]
    gram = tr.T @ tr
    gram[1:, 1:] += reg * np.eye(m - 1)
    return te @ np.linalg.solve(gram, tr.T @ label)


def conditional(x, y, a, b, states, cross):
    # Integrate branch-specific corrections learned only on train rows.
    n = states.shape[1]
    m = x.shape[1]
    h = (states[a, :, None] * cross[a, None, :]).reshape(a.sum(), -1)
    xt = np.c_[x[a], h * 5]
    gram = xt.T @ xt
    gram[1:, 1:] += 500 * np.eye(xt.shape[1] - 1)
    beta = np.linalg.solve(gram, xt.T @ y[a])
    base = x[b] @ beta[:m]
    terms = 5 * cross[b] @ beta[m:].reshape(n, cross.shape[1], -1).transpose(1, 0, 2).reshape(cross.shape[1], -1)
    return base[:, None, :] + terms.reshape(len(base), n, -1)


def forecast(z, truth, basic, core, cross, clock, cv, split):
    n = len(z["i"])
    y = np.column_stack(list(truth.values()))
    ends = np.cumsum([v.shape[1] for v in truth.values()])[:-1]

    def normalize(pred):
        return {k: norm(q) for k, q in zip(truth, np.split(pred, ends, axis=-1), strict=True)}

    estimates = {k: {} for k in truth}
    timing = profiles(z, clock, split)

    def record(target, key, value):
        if key not in estimates[target]:
            estimates[target][key] = np.full(truth[target].shape, np.nan)
        estimates[target][key][b] = value

    for a, b in zip(*cv, strict=True):
        tr = basic[a]
        x = np.c_[np.ones(n), ((basic - tr.mean(0)) / tr.std(0).clip(0.025)).clip(-5, 5)]
        pred = normalize(apply(x[a], x[b], y[a]))
        for target, value in pred.items():
            record(target, "direct", value)
        if split == "strict":
            w = core.shape[1] + 1
            p = normalize(apply(x[a, :w], x[b, :w], y[a]))
            for target, value in p.items():
                record(target, "still", value)
        # Exploratory direct projection and cycle controls.
        gram = x[a].T @ x[a] + 500 * np.eye(x.shape[1])
        gram[0, 0] -= 500
        factor = np.linalg.inv(gram)
        coef = factor @ (x[a].T @ y[a])
        base_pred = x[b] @ coef
        resid = y[a] - x[a] @ coef
        for name, q in z["extra"].items():
            if split != "strict" and name not in ("project", "fixed"):
                continue
            tr = q[a]
            r = ((q - tr.mean(0)) / tr.std(0).clip(0.025)).clip(-5, 5)
            crossprod = x[a].T @ r[a]
            update = factor @ crossprod
            scale = r[a].T @ r[a] + 500 * np.eye(q.shape[1]) - crossprod.T @ update
            beta = np.linalg.solve(scale, r[a].T @ resid)
            v = normalize(base_pred + (r[b] - x[b] @ update) @ beta)
            if name == "fixed":
                fixed = v
            for target, value in v.items():
                record(target, name, value)
        damage = norm(conditional(x, truth["damage"], a, b, truth["fire"], cross))
        consequence = normalize(conditional(x, y, a, b, truth["damage"], cross))
        joint = pred["joint"]
        fire = {"six": pred["fire"], "oracle": truth["fire"][b]}
        times = timing(a, b)
        for tag, h in times.items():
            fire[tag] = np.c_[joint[:, :3], joint[:, 3:] * h]
        hp = {"hit": pred["damage"], "oracle_hit": truth["damage"][b]}
        for tag, g in fire.items():
            if tag != "oracle":
                record("fire", tag, g)
                record("order", tag, np.c_[g[:, 1] + g[:, 3], g[:, 2] + g[:, 4], g[:, 5], g[:, 0]])
            hp[tag] = (g[:, :, None] * damage).sum(1)
            record("damage", tag, hp[tag])
        for target in ["survival", "trade", "win"]:
            for tag, h in hp.items():
                record(target, tag, (h[:, :, None] * consequence[target]).sum(1))
        for tag, base in [("mixed", "pair"), ("mixed_common", "common")]:
            use = fixed["joint"]
            fire_mix = np.c_[use[:, :3], use[:, 3:] * times[base]]
            record("fire", tag, fire_mix)
            record(
                "order",
                tag,
                np.c_[fire_mix[:, 1] + fire_mix[:, 3], fire_mix[:, 2] + fire_mix[:, 4], fire_mix[:, 5], fire_mix[:, 0]],
            )
            impact = norm(fixed["damage"] + ((fire_mix - fixed["fire"])[:, :, None] * damage).sum(1))
            record("damage", tag, impact)
            for target in ["survival", "trade", "win"]:
                adjust = ((impact - fixed["damage"])[:, :, None] * consequence[target]).sum(1)
                record(target, tag, norm(fixed[target] + adjust))
    for q in estimates.values():
        for v in q.values():
            assert np.isfinite(v).all() and v.min() >= 0
            if v.shape[1] > 1:
                np.testing.assert_allclose(v.sum(1), 1.0)
    return estimates


def scores(rows, z, truth, estimates, split):
    n = len(z["i"])
    for target, models in estimates.items():
        if target == "joint":
            continue
        ref = truth[target]
        names = list(models)
        err = np.stack([((p - ref) ** 2).sum(1) for p in models.values()], 1)
        for anchor in ("schedule", "project", "mixed"):
            k = names.index(anchor)
            compare(rows, z, split, n, target, err, names, k)


def compare(rows, z, split, n, target, err, names, k):
    for scope, ix in [("all", np.arange(n)), ("first", np.unique(z["r"], return_index=True)[1])]:
        if scope == "first" and split != "strict":
            continue
        x = err[ix]
        gains = intervals(z["frame"].iloc[ix], np.ones(len(ix)), x - x[:, k : k + 1])
        v = x.mean(0)
        for j, name in enumerate(names):
            if j == k:
                continue
            if names[k] == "mixed" and name not in ("fixed", "mixed_common", "schedule", "direct"):
                continue
            if names[k] == "project" and name not in ("fixed", "pace", "reverse", "tick4", "direct"):
                continue
            rows.append(
                dict(
                    split=split,
                    age=z["age"],
                    scope=scope,
                    n=len(ix),
                    target=target,
                    model=names[k],
                    ref=name,
                    brier=v[k],
                    base=v[j],
                    gain=v[j] - v[k],
                    **{key: value[j] for key, value in gains.items()},
                )
            )
            if name in ("direct", "common", "fixed") and scope == "all":
                print(
                    split,
                    z["age"],
                    target,
                    names[k],
                    name,
                    *np.round([v[k], v[j], v[j] - v[k], gains["series_low"][j], gains["series_high"][j]], 6),
                    flush=True,
                )


def calls(rows, z, truth, estimates):
    for target, cut in [("order", 0.65), ("damage", 0.4)]:
        for model in ["direct", "common", "schedule", "fixed", "mixed"]:
            p = estimates[target][model][:, 1]
            call = first(z, p, cut)
            if not len(call):
                continue
            good = call[truth[target][call, 1] > 0]
            lead = z["dt"] if target == "damage" else z["shot"][:, 1]
            rows.append(
                dict(
                    split="strict",
                    age=z["age"],
                    scope="alerts",
                    target=target,
                    model=model,
                    n=len(call),
                    rounds=len(np.unique(z["r"])),
                    cut=cut,
                    hits=len(good),
                    miss=len(call) - len(good),
                    predicted=p[call].mean(),
                    rate=len(good) / len(call),
                    median=np.median(lead[good]) / 64 if len(good) else None,
                    survived=(z["pair"][good, 0] > 128).sum(),
                    wins=z["win"][good].sum(),
                )
            )
            if model in ("schedule", "mixed"):
                compare = "common" if model == "schedule" else "fixed"
                diff = p - estimates[target][compare][:, 1]
                for wanted in (0, 1):
                    use = call[truth[target][call, 1] == wanted]
                    if not len(use):
                        continue
                    for k in use[np.argsort(-diff[use])[:2]]:
                        rec = z["frame"].iloc[k]
                        print(
                            "case",
                            model,
                            target,
                            z["age"],
                            wanted,
                            rec.demo,
                            rec["round"],
                            z["clock"][k],
                            slot(z["i"][k]),
                            slot(z["j"][k]),
                            z["subtype"][k],
                            z["hist"][k].ravel(),
                            "fire",
                            z["shot"][k],
                            "hit",
                            z["hp"][k],
                            z["dt"][k],
                            "death",
                            z["pair"][k],
                            round(p[k], 3),
                            round(p[k] - diff[k], 3),
                            z["win"][k],
                            flush=True,
                        )


def main():
    d, z = load()
    bank = read()
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    rows = []
    for age in (0, 8, 16):
        o, truth, x, c, interactions, hist = sample(d, z, bank, e, age)
        print("clock", age, len(o["r"]), truth["fire"].sum(0), truth["damage"].sum(0), flush=True)
        for split, cv in groups(d, o):
            estim = forecast(o, truth, x, c, interactions, hist, cv, split)
            scores(rows, o, truth, estim, split)
            if split == "strict":
                calls(rows, o, truth, estim)
    pd.DataFrame(rows).to_csv(OUT / "hemimorphitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
