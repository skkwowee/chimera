"""First friendly gunfire and subsequent support. Development only.

Use Yarn's quiet and unhurt helper i, initially nonlethal injury to j,
shared friendly telemetry and estimated screen presence. Zephyr selects
the smallest head or torso angle among potentially visible opponents.
Visibility uses nominal field of view, scope, map rays, smoke estimates
and a flash-field mask. Cannot infer attention, bullet trajectories,
intention, hearing, actual team information or causal effects. No unseen
positions, attacker or enemy IDs in predictors. Overlap allowed. Horizons
end 128 ticks after the forecast or at round end unless specified.

First branch. Require one unique friendly gunner since injury exclusive,
up to the next multiple of eight ticks through +64. Firing might have
started before injury. Open restricts to a gunner silent at -31..0.
Both requires potential contacts for gunner and i. Compare sharing the
same closest contact with distinct ones. For one per episode or round
take earliest eligible forecast, smallest helper angle then distance.
Counter is i dealing gun HP to original attacker before taking opposing
gun HP or death. Deal allows any foe. Joint requires future gun damage
by i and gunner to a common enemy. Split requires both hit without common
enemy. First_kill means enemy death precedes friendly death. Safe requires
both survive. Trade means original attacker dies to the helper's side after
a friendly death. The attacker may not have caused that death. Outcomes only
use future events. Orig and Lead diagnose direct attacker overlap, and
early_damage flags pre-forecast gunner damage dealt since injury.
Geometry adds separate contact features to personal state and observer
tracking. Shared adds same-target interactions, Lag substitutes the last
gunner sample, Past shifts both. Wrong substitutes another living ally
where available. Residual subtracts Geometry forecasts.

Second branch. Landmark at +8,16,24,32. Living j had estimated sight
eight ticks ago, i had none. No friendly gunshots since injury except j
possibly firing in last eight ticks. Fresh means j quiet at -31..0.
Turn and Away require surviving and gaining or losing >10 degrees of
aim over the next 32 ticks toward j's previous contact frozen in place,
holding observer position fixed. Before and During use preceding bins.
Reveal tests later possible sight of that figure at four 8-tick samples.
Open requires helper firing before taking gun HP or dying within 32 ticks.
Support also requires j alive at shot. Jlost means j dies within 128 ticks.

Paired compares j firing vs quiet within map, side, age, prior fire and
j readiness. Greedy 1.6 caliper on scaled prior geometry, turn, spacing,
movement and health, different rounds within pair, no reused injuries.
Current also matches updated contact, HP and rotation. Adjusted subtracts
Now predictions. Exploratory, potential residual imbalance and selection.

For response and vulnerability take earliest eligible time per injury in
each subset, then nearest at pre-bin. Roster adds recent public deaths
to Pre, which already updates health, current counts and helper state.
Visible adds current j contact count. Now adds geometry and persistence.
Shot adds j fire, Prior shifts it eight ticks. Wall checks map obstruction
from j's current eye to remembered head and torso, Reverse mirrors the
horizontal move from the previous pose. Remembered adds orientation,
smoke and motion. Actual and Mirror add respective wall and lost-contact
interactions to Now. Stable means unchanged living roster in the bin.
Persistence and Frozen take the first eligible record before splitting
by contact status. Own restricts to no j contact at that record. Gone
in vulnerability instead takes first eligible with no contact.
Alerts take first threshold crossing per round, highest score on ties.
Lead is median seconds to j death on hits. Half and Second require more
than that many seconds of warning. A is count, B mean forecast in alerts.

Held ridge excludes test teams, tournament and map. Positive Brier gain
favors named model. Descriptive contrasts use A minus B group means.
Series bootstrap intervals hold fits and matching fixed, are exploratory
and do not adjust for multiple comparisons.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from yarnview16 import arrays, records
from zephyrview16 import AGES, angle, eye, geometry


def build():
    d = development()[0]
    z = read()
    with np.load(OUT / "zephyrview-rays-local.npz") as q:
        ep, vis = q["ep"], q["visible"]
    with np.load(OUT / "valeview-events-local.npz") as q:
        fire = q["fire"]
        np.testing.assert_array_equal(q["r"], z["r"][ep])
        np.testing.assert_array_equal(q["tick"], z["tick"][ep])
    with np.load(OUT / "yarnview-local.npz") as q:
        t = {
            k: q[k]
            for k in (
                "r",
                "e",
                "i",
                "j",
                "age",
                "clock",
                "tick",
                "seen",
                "ally_live",
                "ready",
                "health",
                "gap",
                "nearest",
            )
        }
    # First friendly shot in +1..64 ticks. Observe immediately following
    # scheduled frame. One leading gunner, no other ally firing yet.
    side = np.arange(10) // 5 == z["j"][ep, None] // 5
    order = np.where(side, fire, 999)
    lead = order.argmin(1)
    wait = order.min(1)
    first, second = np.sort(order)[:, :2].T
    due = 8 * ((wait + 7) // 8)
    eligible = (due <= 64) & (second > due)
    ind = ep.searchsorted(t["e"])
    keep = np.flatnonzero(eligible[ind] & (due[ind] == t["age"]))
    t = {k: v[keep] for k, v in t.items()}
    m = ind[keep]
    e, r, i, j, age = [t[k] for k in ("e", "r", "i", "j", "age")]
    n = AGES.searchsorted(age)
    s = lead[m]
    assert np.all(i != s)
    t.update(s=s, idx=keep, delay=age - first[m], by_j=s == j, ep=m)
    a = np.arange(len(i))
    pos = z["x"][e, z["off"].searchsorted(age)]
    live = pos[:, :, 5] > 0
    t.update(live=live[a, s], count=live.sum(1))
    fr = side[m] & live & (i[:, None] != np.arange(10)) & (s[:, None] != np.arange(10))
    alt = np.where(fr.any(1), fr.argmax(1), s)
    t["alternative"] = s != alt
    for prefix, g, k in [("helper", i, 0), ("leader", s, 0), ("prev", s, 1), ("old", i, 1), ("peer", alt, 0)]:
        v = vis[n - k, m, g]
        x, enemy, p = geometry(z, e, g, n - k, v)
        t.update({prefix: enemy, prefix + "_x": x, prefix + "_pos": p})
    for key, w in [("leader", "shared"), ("prev", "lag"), ("peer", "wrong")]:
        t[w] = (t[key] == t["helper"]) & (t[key] >= 0)
    t["both"] = (t["leader"] >= 0) & t["seen"]
    t["past"] = (t["prev"] >= 0) & (t["prev"] == t["old"])
    t["alternate"] = t["both"] & ~t["shared"]
    t["close"] = np.linalg.norm(eye(pos[a, s]) - eye(pos[a, i]), axis=1)
    np.testing.assert_array_equal(t["seen"], t["helper"] >= 0)
    return d, z, t


def outcomes(d, z, t):
    # Actual source, opponent identities and future events stay here.
    r, e, i, j, s, age, clock = [t[k] for k in ("r", "e", "i", "j", "s", "age", "clock")]
    foe = z["i"][e]
    full = z["remaining"][e] >= age + 128
    orig = t["helper"] == foe
    lead = t["leader"] == foe
    events = np.load(OUT / "popfire-local.npz")["events"]
    keep = (events[:, 5] == 1) | (
        (events[:, 4] == 1)
        & (events[:, 5] == 0)
        & (events[:, 6] > 0)
        & (events[:, 2] >= 0)
        & (events[:, 3] >= 0)
        & (events[:, 2] // 5 != events[:, 3] // 5)
    )
    events = events[keep]
    low, high = events[:, 0].searchsorted(np.stack([r, r + 1]))
    count = high - low
    k = np.repeat(np.arange(len(low)), count)
    row = np.repeat(low - np.cumsum(count) + count, count) + np.arange(len(k))
    _, tick, who, victim, _, kind, _ = events[row].T
    dt = tick - clock[k]
    gun = kind == 0
    death = (kind == 1) & (victim >= 0)
    forward = (dt > 0) & (dt <= 128)
    friend = (who >= 0) & (who // 5 == i[k] // 5)
    against = victim // 5 != i[k] // 5
    hero = who == i[k]
    anchor = who == s[k]
    hit_source = victim == foe[k]

    def first(test):
        out = np.full(len(r), 999)
        m = test & forward
        np.minimum.at(out, k[m], dt[m])
        return out

    prior = gun & anchor & (dt <= 0) & (dt > -age[k])
    hit_before = np.bincount(k[prior], minlength=len(i)) > 0
    out = first(gun & hero)
    answer = first(gun & hero & hit_source)
    inc = first((gun | death) & (victim == i[k]))
    death_i = first(death & (victim == i[k]))
    death_s = first(death & (victim == s[k]))
    fall = first(death & ~against)
    take = first(death & against)
    source = first(death & hit_source & friend)
    reply = first(gun & friend & ~anchor & hit_source)
    first_hit = first(gun & anchor)
    answer_s = first(gun & anchor & hit_source)
    joint = np.zeros(len(i), bool)
    # Require actual positive opposing gun damage from both focal players
    # against the same enemy in the prospective window, in any order.
    for enemy in range(10):
        pair = gun & (victim == enemy)
        joint |= (first(pair & anchor) <= 128) & (first(pair & hero) <= 128)
    paired = (out <= 128) & (first_hit <= 128)
    with np.load(OUT / "valeview-events-local.npz") as a:
        m = t["ep"]
        fire = a["fire"][m, i] - age
        np.testing.assert_array_equal(
            np.minimum(inc, 129), np.minimum(np.minimum(a["death"][m, i], a["lag"][m, i]) - age, 129)
        )
        np.testing.assert_array_equal(np.minimum(out, 129), np.minimum(a["outgoing"][m, i] - age, 129))
        np.testing.assert_array_equal(np.minimum(answer, 129), np.minimum(a["answer"][m, i] - age, 129))
        clean = a["counts"][m, s, 0] == 0
    t.update(
        clean=clean,
        full=full,
        lead=lead,
        orig=orig,
        hit_before=hit_before,
        fire=fire,
        answer=answer,
        inc=inc,
        fall=fall,
        take=take,
        death_s=death_s,
        death_i=death_i,
    )
    return dict(
        instant=(fire < inc) & (fire <= 8),
        shoot=(fire < inc) & (fire <= 128),
        late=(fire < inc) & (fire <= 128) & (fire > 32),
        counter=answer < inc,
        deal=out < inc,
        other=(out < inc) & ~(answer < inc),
        joint=joint,
        split=paired & ~joint,
        both_hit=paired,
        leader_deal=first_hit <= 128,
        leader_counter=answer_s <= 128,
        any_help=reply <= 128,
        help_first=reply < fall,
        hurt=inc <= 128,
        lost=death_i <= 128,
        lead_lost=death_s <= 128,
        safe=(death_i > 128) & (death_s > 128),
        first_down=fall < take,
        first_kill=take < fall,
        neutralized=source < fall,
        trade=(fall < source) & (source <= 128),
        win=(d.win.to_numpy()[r] == (i < 5)),
    )


def select(t, m, unique):
    q = np.flatnonzero(m)
    if unique == "all":
        return q
    # One forecast per episode or first such forecast per round.
    group = t["r"] if unique == "round" else t["e"]
    order = np.lexsort(tuple(t[k][q] for k in ("e", "i", "close")) + (-t["helper_x"][q, 2], t["clock"][q], group[q]))
    a = q[order]
    return a[np.r_[True, np.diff(group[a]) != 0]]


def contrast(d, r, m):
    # Keep two groups together in each draw even when series counts vary.
    groups, code = np.unique(d.series.to_numpy()[r], return_inverse=True)
    size = len(groups)
    p = np.random.default_rng(16).multinomial(size, np.full(size, 1 / size), size=5000)

    def calc(v):
        # Independent series mass for each arm, shared resampling weights.
        x = np.column_stack([np.bincount(code, weights=weight) for weight in (v * m, m, v * (~m), ~m)])
        boot = p @ x
        a, b, c, e = boot[(boot[:, 1] > 0) & (boot[:, 3] > 0)].T
        lo, hi = np.quantile(a / b - c / e, [0.025, 0.975])
        return dict(
            series=size,
            n=len(r),
            yes=m.sum(),
            no=(~m).sum(),
            a=v[m].mean(),
            b=v[~m].mean(),
            gain=v[m].mean() - v[~m].mean(),
            low=lo,
            high=hi,
        )

    return calc


def score(d, t, y, rows):
    # Compare conditional prediction at a first friendly discharge.
    b, _, x, forms = arrays(*records())
    idx = t["idx"]
    for k in ("r", "e", "i", "age"):
        np.testing.assert_array_equal(t[k], b[k][idx])
    with np.load(OUT / "zephyrview-local.npz") as u:
        np.testing.assert_array_equal(t["e"], u["e"][idx])
        zeph = u["x"][idx]
    z = t["leader_pos"]
    close = np.exp(-t["close"] / 600)
    st = np.c_[
        t["delay"] / 8,
        t["by_j"],
        t["clean"],
        t["live"],
        close,
        z[:, 5:8] / [100, 100, 5000],
        z[:, 8] > 0,
        z[:, 9:12],
        z[:, 14] > 0,
    ]
    core = np.c_[np.ones(len(idx)), x[np.ix_(idx, forms["duration"])], zeph[:, :36], zeph[:, 44:], st]
    geom = t["leader_x"]
    ob = t["helper_x"]

    def compare(u):
        return np.c_[u, u * close, u * geom[:, 2], u * ob[:, 2], u * t["by_j"]]

    both = t["both"]
    shape = np.c_[geom, t["prev_x"], t["peer_x"], t["alternative"], compare(both), t["seen"] * geom[:, 0]]
    blocks = [core, shape]
    sequence = {"personal": np.arange(core.shape[1]), "geometry": np.arange(core.shape[1] + shape.shape[1])}
    for key in ("past", "wrong", "lag", "shared"):
        f = compare(t[key])
        start = sum(v.shape[1] for v in blocks)
        sequence[key] = np.r_[sequence["geometry"], start : start + f.shape[1]]
        blocks.append(f)
    keep = (
        "counter",
        "deal",
        "instant",
        "shoot",
        "help_first",
        "joint",
        "split",
        "both_hit",
        "safe",
        "first_kill",
        "win",
    )
    prob = fit(d, t["r"], np.column_stack(blocks), np.column_stack([y[k] for k in keep]), sequence)
    for scope, mask, unit in [
        ("all", t["r"] >= 0, "all"),
        ("seen", t["seen"], "all"),
        ("both", both, "episode"),
        ("round", both, "round"),
        ("open", both & t["clean"], "episode"),
        ("alt", both & t["alternative"], "episode"),
    ]:
        q = select(t, mask, unit)
        est = bootstrap(d, t["r"][q])
        for a, b0 in [
            ("geometry", "personal"),
            ("shared", "geometry"),
            ("shared", "wrong"),
            ("shared", "lag"),
            ("shared", "past"),
        ]:
            if scope == "alt" and b0 != "wrong":
                continue
            for col, name in enumerate(keep):
                v = y[name][q]
                pa = prob[a][q, col]
                pb = prob[b0][q, col]
                la = (v - pa) ** 2
                lb = (v - pb) ** 2
                rows.append(
                    dict(
                        test="brier",
                        scope=scope,
                        model=a,
                        reference=b0,
                        outcome=name,
                        n=len(q),
                        rate=v.mean(),
                        a=la.mean(),
                        b=lb.mean(),
                        **est(lb - la),
                    )
                )
    np.savez_compressed(
        OUT / "arborview-local.npz",
        **{k: t[k] for k in ("idx", "r", "e", "s", "i", "j", "clock", "age", "by_j", "shared", "both", "live")},
        **y,
        keys=np.array(keep),
        **{"p_" + k: v for k, v in prob.items()},
    )
    return {name: v for name, v in zip(keep, prob["geometry"].T, strict=True)}


def compare(d, t, y, p, rows):
    both = t["both"]
    for scope, mask, unit in [
        ("episode", both, "episode"),
        ("round", both, "round"),
        ("fresh", both & t["clean"], "episode"),
        ("full", both & t["full"], "episode"),
        ("no_hit", both & ~t["hit_before"], "episode"),
        ("j", both & t["by_j"], "episode"),
        ("single", both & (t["helper_x"][:, 0] < 0.3) & (t["leader_x"][:, 0] < 0.3), "episode"),
        ("tight", both & (t["leader_x"][:, 1] < 10 / 70), "episode"),
    ]:
        q = select(t, mask, unit)
        est = contrast(d, t["r"][q], t["shared"][q])
        for k, v in dict(**y, orig=t["orig"], lead=t["lead"], early_damage=t["hit_before"]).items():
            rows.append(dict(test="actual", scope=scope, model="same", reference="distinct", outcome=k, **est(v[q])))
            if k in p:
                rows.append(
                    dict(
                        test="residual",
                        scope=scope,
                        model="same",
                        reference="distinct",
                        outcome=k,
                        **est((v - p[k])[q]),
                    )
                )


def response(d, z):
    from zephyrview16 import gaze, torso

    # Compare the injured teammate opening in the preceding eight ticks
    # with them still quiet. Freeze their last pre-bin potential target.
    with np.load(OUT / "zephyrview-rays-local.npz") as v:
        ep, vis = v["ep"], v["visible"]
    with np.load(OUT / "valeview-events-local.npz") as v:
        fire = v["fire"]
        counts = v["counts"]
        lag = v["lag"]
        answer = v["answer"]
        strike = v["outgoing"]
        death = v["death"]
    with np.load(OUT / "yarnview-local.npz") as v:
        t = {
            k: v[k]
            for k in (
                "r",
                "e",
                "i",
                "j",
                "age",
                "clock",
                "seen",
                "prev_seen",
                "ally_live",
                "ready",
                "step32",
                "loud32",
                "gap",
            )
        }
    e, i, j, age = (t[k] for k in ("e", "i", "j", "age"))
    m = np.searchsorted(ep, e)
    side = np.arange(10) // 5 == z["j"][ep, None] // 5
    other = np.where(side & (np.arange(10) != z["j"][ep, None]), fire, 999).min(1)
    n = AGES.searchsorted(age)
    jf = fire[m, j]
    # Index at +8 to +32 from the injury, eligible as of this clock.
    ok = (
        (age >= 8)
        & (age <= 32)
        & t["ally_live"]
        & ~t["prev_seen"]
        & (jf > age - 8)
        & (other[m] > age)
        & vis[n - 1, m, j].any(1)
    )
    q = np.flatnonzero(ok)
    e, i, j, m, n, age, jf = (a[q] for a in (e, i, j, m, n, age, jf))
    r = t["r"][q]
    obs = vis[n - 1, m, j]
    x, g, pp = geometry(z, e, j, n - 1, obs)
    assert np.all(g >= 0)

    def pose(actor, dt):
        return z["x"][e, z["off"].searchsorted(age + dt), actor]

    anchor = torso(pose(g, -8))
    cur = pose(i, 0)
    prior = pose(i, -8)
    base = anchor - eye(cur)

    def error(dt):
        return angle(gaze(pose(i, dt)), base)

    priorerr = error(-8)
    nowerr = error(0)
    future = error(32)
    oldturn = error(-16) - priorerr
    strong = nowerr - future
    response = fire[m, i] - age
    counter = answer[m, i] - age
    deal = strike[m, i] - age
    hurt = np.minimum(lag[m, i], death[m, i]) - age
    assert np.all((response > 0) & (counter > 0) & (deal > 0) & (hurt > 0))
    new = vis[n, m, i, g]
    reveal = np.stack([vis[n + a0, m, i, g] for a0 in range(1, 5)]).any(0)
    live = (pose(i, 32)[:, 5] > 0) & (z["remaining"][e] > age + 32)
    jnow = pose(j, 0)
    gap = np.linalg.norm(pp[:, :3] - prior[:, :3], axis=1)
    active = jf <= age
    y = dict(
        before=oldturn > 10,
        during=(priorerr - nowerr) > 10,
        new=new,
        reveal=reveal,
        turn=(strong > 10) & live,
        away=(strong < -10) & live,
        remaining=live,
        open=(response <= 32) & (response < hurt),
        late=(response > 32) & (response <= 128) & (response < hurt),
        counter=(counter <= 128) & (counter < hurt),
        deal=(deal <= 128) & (deal < hurt),
        support=(response <= 32) & (response < hurt) & (fire[m, i] < death[m, j]),
        lost=death[m, i] <= age + 128,
        jlost=death[m, j] <= age + 128,
        win=d.win.to_numpy()[r] == (i < 5),
    )
    # Match only telemetry available at or before this clock.
    match = dict(
        jdeath=death[m, j] - age,
        r=r,
        e=e,
        i=i,
        j=j,
        q=q,
        clock=t["clock"][q],
        gap=gap,
        age=age,
        active=active,
        ready=t["ready"][q],
        fresh=counts[m, j, 0] == 0,
        jready=(pp[:, 8] > 0) & (pp[:, 9] == 0),
        jg=vis[n, m, j, g],
        single=obs.sum(1) == 1,
        approx=x[:, 1] * 70,
        angle=priorerr,
        side=i < 5,
        seen=t["seen"][q],
        oldturn=oldturn,
        hp=pp[:, 5],
        health=prior[:, 5],
        camera=nowerr,
        jp=jnow[:, 5],
        change=priorerr - nowerr,
        step=t["step32"][q],
        loud=t["loud32"][q],
        speed=np.linalg.norm(prior[:, :2] - pose(i, -16)[:, :2], axis=1),
    )
    return match, y


def risk_models(d, z, t, y, rows):
    # Fresh injury, focal helper lacks sight before j might shoot.
    # Let ammunition change implicitly reveal shots only in dedicated
    # fire block. Current friendly roster and injury burden are allowed.
    e, i, j, age, r = (t[k] for k in ("e", "i", "j", "age", "r"))
    n = AGES.searchsorted(age)
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        pos = f["ep"].searchsorted(e)
        vis = f["visible"]

    def pose(actor, dt):
        return z["x"][e, z["off"].searchsorted(age + dt), actor]

    def friendly(p):
        return np.c_[p[:, 5:8] / [100, 100, 5000], p[:, 9:12], p[:, 14] > 0]

    def speed(p, q):
        return np.linalg.norm(p[:, :2] - q[:, :2], axis=1) / 32

    def ammo(p):
        return np.c_[p[:, 8] > 0, p[:, 8].clip(0, 30) / 30]

    def aim(actor, delta):
        return geometry(z, e, actor, n + delta, vis[n + delta, pos, actor])[0]

    def strength(mask, shot, dist):
        return np.c_[mask, shot, mask * shot, mask * dist, shot * dist, shot * t["jg"], shot * t["ready"]]

    pre = pose(j, -8)
    at = pose(j, 0)
    old = pose(j, -16)
    own = pose(i, 0)
    dist = np.exp(-t["gap"] / 700)
    y2 = {k: y[k] for k in ("turn", "away", "reveal", "open", "support", "counter", "deal", "lost", "jlost", "win")}
    for_static = np.c_[
        np.ones(len(e)),
        age / 32,
        age == 8,
        age == 16,
        t["fresh"],
        t["side"],
        t["gap"] / 1500,
        dist,
        t["step"],
        t["loud"],
        t["ready"],
        t["speed"] / 32,
        friendly(own),
        ammo(own),
        friendly(pre),
        ammo(pre),
        friendly(at),
        t["hp"] > t["jp"],
        t["angle"] / 180,
        t["camera"] / 180,
        t["oldturn"] / 60,
        t["change"] / 60,
        t["angle"] < 30,
        t["camera"] < 30,
        t["seen"],
        aim(i, 0),
        speed(own, pose(i, -8)),
    ]
    now = aim(j, 0)
    earlier = aim(j, -1)
    before = aim(j, -2)
    position = z["x"][e, z["off"].searchsorted(age)]
    team = np.arange(10) // 5 == i[:, None] // 5
    living = position[:, :, 5] > 0
    meta = np.c_[
        ((t["clock"] - z["start"][e]) / 6400),
        (team & living).sum(1),
        (~team & living).sum(1),
        ((team & living) * position[:, :, 5]).sum(1) / 100,
        at[:, 13],
    ]
    state = np.c_[for_static, meta, earlier, speed(pre, old), speed(at, pre)]
    stale = np.c_[before, (earlier[:, 0] > 0) & (before[:, 0] > 0)]
    current = np.c_[now, t["jg"]]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        shots = f["shots"]
    fresh = shots[pos, j, n + 1]
    np.testing.assert_array_equal(fresh > 0, t["active"])
    a = strength(fresh > 0, fresh.clip(0, 2), dist)
    b = shots[pos, j, n]
    prior = strength(b > 0, b.clip(0, 2), dist)
    old_living = z["x"][e, z["off"].searchsorted(age - 8), :, 5] > 0
    unchanged = (old_living == living).all(1)
    roster = np.c_[((old_living & ~living) & team).sum(1), ((old_living & ~living) & ~team).sum(1), unchanged]
    t.update(stable=unchanged, current=now[:, 0] > 0, clear=at[:, 14] <= 0)
    mat = np.c_[state, stale, current, a, prior]
    left, early, seen, fire, late = np.split(
        np.arange(mat.shape[1]), np.cumsum([h.shape[1] for h in (state, stale, current, a)])
    )
    forms = dict(
        pre=left,
        old=np.r_[left, early],
        now=np.r_[left, seen],
        shot=np.r_[left, seen, fire],
        prior=np.r_[left, seen, late],
    )
    extra = np.arange(mat.shape[1], mat.shape[1] + roster.shape[1])
    mat = np.c_[mat, roster]
    forms["roster"] = np.r_[left, extra]
    forms["visible"] = np.r_[left, extra, seen[0]]
    for key in ("now", "old", "prior", "shot"):
        forms[key] = np.r_[forms[key], extra]
    remembered = last_position(d, z, t)
    frozen = np.arange(mat.shape[1], mat.shape[1] + remembered.shape[1])
    mat = np.c_[mat, remembered]
    forms["remembered"] = np.r_[forms["roster"], frozen]
    forms["plus"] = np.r_[forms["now"], frozen]
    forms["wall"] = np.r_[forms["roster"], frozen[0]]
    control = mat.shape[1]
    gone = ~t["current"]
    mat = np.c_[mat, t["reverse"], t["reverse"] & gone, t["cover"] & gone]
    forms["reverse"] = np.r_[forms["roster"], control]
    forms["actual"] = np.r_[forms["now"], frozen[0], control + 2]
    forms["mirror"] = np.r_[forms["now"], control, control + 1]
    p = fit(d, r, mat, np.column_stack(list(y2.values())), forms)
    vulnerability(d, t, y, {k: v[:, list(y2).index("jlost")] for k, v in p.items()}, rows)
    # For one row per injury, take earliest eligible clock then closest.
    for scope, mask in [
        ("all", r >= 0),
        ("fresh", t["fresh"]),
        ("near", t["fresh"] & (t["gap"] <= 800)),
        ("ready", t["jready"] & t["fresh"]),
    ]:
        k = np.flatnonzero(mask)
        order = k[np.lexsort((i[k], t["gap"][k], age[k], e[k]))]
        q = order[np.r_[True, np.diff(e[order]) != 0]]
        boot = bootstrap(d, r[q])
        for a0, b0 in [("now", "roster"), ("now", "old"), ("shot", "now"), ("shot", "prior")]:
            for col, (name, v) in enumerate(y2.items()):
                la = (p[a0][q, col] - v[q]) ** 2
                lb = (p[b0][q, col] - v[q]) ** 2
                rows.append(
                    dict(
                        test="response",
                        scope=scope,
                        model=a0,
                        reference=b0,
                        outcome=name,
                        n=len(q),
                        rate=v[q].mean(),
                        a=la.mean(),
                        b=lb.mean(),
                        **boot(lb - la),
                    )
                )
    return dict(zip(y2, p["now"].T, strict=True))


def match(d, t, y, p, rows):
    from scipy.spatial import cKDTree

    # Within each map and side choose nearby controls at same age,
    # without reusing an injury across either arm.
    r = t["r"]
    arena = pd.factorize(d["map"].to_numpy()[r])[0]

    def columns(names):
        return np.column_stack([np.clip(t[k] / w, -4, 4) for k, w in names.items()])

    state = columns(dict(approx=6, angle=60, oldturn=30, gap=650, speed=32, hp=60, health=100))
    same = np.c_[arena, t["side"], t["age"], t["jready"], t["fresh"]]
    for scope, include, features in [
        ("pre", r >= 0, state),
        ("fresh", t["fresh"], state),
        ("close", t["fresh"] & (t["gap"] <= 800), state),
        ("current", t["fresh"], np.c_[state, t["jg"], t["seen"], t["change"] / 30, t["jp"] / 60]),
    ]:
        order = include & t["active"]
        control = include & ~t["active"]
        idx = np.flatnonzero(control)
        treat = np.flatnonzero(order)
        data = np.c_[features, 10 * same]
        tree = cKDTree(data[control])
        dist, other = tree.query(data[order], k=16, distance_upper_bound=1.6)
        u, v = np.where(np.isfinite(dist))
        a, b = treat[u], idx[other[u, v]]
        seen = set()
        left, right = [], []
        for k in np.argsort(dist[u, v], kind="stable"):
            l = a[k]
            j = b[k]
            if r[l] == r[j] or t["e"][l] in seen or t["e"][j] in seen:
                continue
            seen.update([t["e"][l], t["e"][j]])
            left.append(l)
            right.append(j)
        L, R = np.array(left), np.array(right)
        assert np.all(same[L] == same[R])
        pick = np.r_[L, R]
        es = contrast(d, r[pick], t["active"][pick])
        for key, v in dict(**y, gap=t["gap"], hp=t["hp"], approx=t["approx"], angle=t["angle"]).items():
            rows.append(dict(test="paired", scope=scope, model="fire", reference="quiet", outcome=key, **es(v[pick])))
            if key in p:
                rows.append(
                    dict(
                        test="adjusted",
                        scope=scope,
                        model="fire",
                        reference="quiet",
                        outcome=key,
                        **es((v - p[key])[pick]),
                    )
                )


def main():
    rows = []
    d, z, t = build()
    y = outcomes(d, z, t)
    p = score(d, t, y, rows)
    compare(d, t, y, p, rows)
    u, b = response(d, z)
    pr = risk_models(d, z, u, b, rows)
    match(d, u, b, pr, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "arborview.csv", index=False, float_format="%.7f")


def vulnerability(d, t, y, p, rows):
    r, i, j, e, age, clock = (t[k] for k in ("r", "i", "j", "e", "age", "clock"))
    stay = t["jg"]
    stable = t["stable"]
    now = y["jlost"]
    open0 = t["current"]
    for scope, mask in [
        ("all", r >= 0),
        ("stable", stable),
        ("steady_hp", stable & (t["hp"] == t["jp"])),
        ("unflashed", stable & t["clear"] & t["single"]),
        ("shot", stable & t["active"]),
        ("quiet", stable & ~t["active"]),
        ("old_line", stable & t["apparent"]),
        ("retained", stable & stay),
        ("gone", stable & ~open0),
    ]:
        k = np.flatnonzero(mask)
        q = k[np.lexsort((i[k], t["gap"][k], age[k], e[k]))]
        q = q[np.r_[True, np.diff(e[q]) != 0]]
        boot = bootstrap(d, r[q])
        for a, b in [
            ("now", "pre"),
            ("now", "roster"),
            ("visible", "roster"),
            ("now", "visible"),
            ("shot", "now"),
            ("remembered", "roster"),
            ("plus", "now"),
            ("wall", "roster"),
            ("plus", "remembered"),
            ("wall", "reverse"),
            ("actual", "now"),
            ("actual", "mirror"),
        ]:
            pa, pb = p[a][q], p[b][q]
            la, lb = (pa - now[q]) ** 2, (pb - now[q]) ** 2
            rows.append(
                dict(
                    test="vulnerability",
                    scope=scope,
                    model=a,
                    reference=b,
                    outcome="jlost",
                    n=len(q),
                    rate=now[q].mean(),
                    a=la.mean(),
                    b=lb.mean(),
                    **boot(lb - la),
                )
            )
        if scope not in ("retained", "gone"):
            both = q[stay[q] | ~open0[q]]
            est = contrast(d, r[both], stay[both])
            for label, v in dict(
                jlost=now,
                instant=t["jdeath"] <= 16,
                late=now & (t["jdeath"] > 32),
                residual=now - p["roster"],
                hp=t["jp"],
                win=y["win"],
                support=y["support"],
            ).items():
                rows.append(
                    dict(
                        test="persistence",
                        scope=scope,
                        model="persist",
                        reference="gone",
                        outcome=label,
                        **est(v[both]),
                    )
                )
    for scope, mask in [
        ("stable", stable),
        ("steady_hp", stable & (t["jp"] == t["hp"])),
        ("stable_fire", stable & t["active"]),
        ("stable_quiet", stable & ~t["active"]),
    ]:
        k = np.flatnonzero(mask)
        q = k[np.lexsort((i[k], t["gap"][k], age[k], e[k]))]
        q = q[np.r_[True, np.diff(e[q]) != 0]]
        for label, m in [
            ("mirror", t["reverse"][q]),
            ("wall", t["cover"][q]),
            ("view", ~t["apparent"][q]),
            ("own", t["cover"][q] & ~open0[q]),
        ]:
            pair = q if label != "own" else q[~open0[q]]
            w = m if label != "own" else t["cover"][pair]
            est = contrast(d, r[pair], w)
            for key, v in dict(
                jlost=now,
                instant=t["jdeath"] <= 16,
                residual=now - p["roster"],
                gone=~open0,
                win=y["win"],
                active=t["active"],
            ).items():
                rows.append(
                    dict(test="frozen", scope=scope, model=label, reference="rest", outcome=key, **est(v[pair]))
                )
    for cut in (0.6, 0.7, 0.8):
        for key in ("roster", "visible", "now", "shot"):
            pred = p[key]
            k = np.flatnonzero(pred >= cut)
            q = k[np.lexsort((e[k], j[k], i[k], -pred[k], clock[k], r[k]))]
            q = q[np.r_[True, np.diff(r[q]) != 0]]
            boot = bootstrap(d, r[q])
            lag = t["jdeath"][q]
            for lab, v in dict(
                jlost=now, half=now & (t["jdeath"] > 32), second=now & (t["jdeath"] > 64), support=y["support"]
            ).items():
                actual = v[q].astype(float)
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        model=key,
                        reference="forecast" if lab == "jlost" else "zero",
                        outcome=lab,
                        n=len(q),
                        rate=actual.mean(),
                        a=actual.sum(),
                        b=pred[q].mean(),
                        lead=np.median(lag[now[q]]) / 64,
                        **boot(actual - (pred[q] if lab == "jlost" else 0)),
                    )
                )
    np.savez_compressed(
        OUT / "arborview-risk-local.npz",
        **{
            k: t[k]
            for k in (
                "q",
                "r",
                "e",
                "i",
                "j",
                "age",
                "clock",
                "active",
                "jp",
                "reverse",
                "cover",
                "screened",
                "turned",
                "apparent",
                "jdeath",
                "stable",
                "jg",
                "current",
                "gap",
                "fresh",
                "step",
                "loud",
            )
        },
        **y,
        **{"p_" + k: v for k, v in p.items()},
    )


def last_position(d, z, t):
    # Frozen contact was estimated on j's screen eight ticks before this
    # landmark. Cast only to that observed pose and use current smoke.
    from perception16 import frame
    from recoverfield16 import rays
    from zephyrview16 import gaze, torso

    e, r, age, j, clock = [t[k] for k in ("e", "r", "age", "j", "clock")]
    key, k, b = np.unique(e * 100 + age, return_index=True, return_inverse=True)
    m = len(k)
    ek = e[k]
    jk = j[k]
    nk = AGES.searchsorted(age[k])
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        index = f["ep"].searchsorted(ek)
        visible = f["visible"][nk - 1, index, jk]
    _, target, prior = geometry(z, ek, jk, nk - 1, visible)
    assert np.all(target >= 0)
    remembered = z["x"][ek, z["off"].searchsorted(age[k] - 8), target]
    at = z["x"][ek, z["off"].searchsorted(age[k]), jk]
    group = np.zeros((m, 10, at.shape[1]), at.dtype)
    group[:, 0] = at
    group[:, 5] = remembered
    group[:, 1] = prior
    group[:, 2] = prior
    group[:, 2, :2] = 2 * prior[:, :2] - at[:, :2]
    path = OUT / "arborview-control-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(key, f["key"])
            wall, smoke, reverse = f["wall"], f["smoke"], f["reverse"]
    else:
        w, s = rays(d.iloc[r[k]].reset_index(drop=True), group, (clock[k] - z["start"][ek]) / 64)
        assert w[:, 1, 5].all()
        wall = w[:, 0, 5]
        reverse = w[:, 2, 5]
        smoke = s[:, 0, 5]
        np.savez_compressed(path, key=key, wall=wall, smoke=smoke, reverse=reverse)
    view = frame(group, group[:, :, 10] > 0)[1][:, 0, 5]
    apparent = wall & ~smoke & view & (at[:, 14] <= 0)
    delta = eye(at) - eye(prior)
    rel = torso(remembered) - eye(prior)
    toward = (delta * rel).sum(1) / np.linalg.norm(rel, axis=1).clip(min=1)
    mis = angle(gaze(at), rel - delta)
    assert (at[:, 5] > 0).all()
    t.update(reverse=~reverse[b], cover=~wall[b], screened=smoke[b], turned=~view[b], apparent=apparent[b])
    return np.c_[~wall, smoke, view, apparent, toward / 32, np.exp(-mis / 8), mis / 180, delta[:, 2] / 32][b]


if __name__ == "__main__":
    main()
