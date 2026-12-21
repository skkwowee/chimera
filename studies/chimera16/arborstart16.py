"""When does early defensive movement anticipate real reinforcements?

Use the regular +10s and +15s preplant pauses separately, one vote per
clock. Predicted movement is never conditioned on future observations.
The focus site stays fixed at the pause. Compare defender progress over
two seconds gated by another defender within 1100 units of a live enemy
at any of the four half-second endpoints. Direct means the mover is
personally close. Lag shifts pressure back two seconds. Other rotates
that gate among living teammates. Rival switches the objective only.

Using replay positions sampled every half second through +5s, count
live players inside the 650-unit directed route boundary. The first
formation to get a second body there strictly earlier wins the race,
including any head start already at the pause. Reinforcement instead
requires both sides to start below two. Entries count new arrivals
only for players initially beyond 750. Ties and non-events stay
negative. Missing +5s pauses are exclusively rounds ending inside
five seconds. No spatial success is assigned there. At +10 and +15
seconds use only exact snapshots and count absent as no success,
including up to two missing continuing snapshots per horizon. All clocks still
count for damage and round results. The site route estimate shares
nav snaps with the predictors but uses unsmoothed nearest nodes for
labels. This is an objective pressure proxy, not site possession.

All combat endpoints use events strictly after the pause. Opposing
firearm HP damage on the earliest tick gives first contact to that
side unless both sides score. Trade is the victim's team killing the
opener within 128 ticks after the first unique opposing firearm death
in five seconds, any weapon. Margin compares all-cause deaths of each
side by horizon or earlier round end. Fit direct ridge predictors on
training clocks only. Pointwise paired series intervals hold fitted
forecasts and exploratory comparisons fixed. No perception, intent
or causal attribution follows from overlapping motion and pressure.

Modes. Hold estimates equal-clock Brier gain on strict development
exclusions by map, tournament and both teams. Equip includes HP,
current manpower, map and freeze gear and site paths, State adds
positions, speed, aim pressure, current and recent proximity to foes
and front matchup measurements. Frozen adds team movement summaries.
Each hold reference other than Equip, State and Frozen adds the named
control to State. Gate adds Zephyr progress to that row's baseline
instead, as a single extra raw column. Win rows apply fixed shifts to
the held Yarn no-step estimate within feasible joint bounds. Zero is
the no-step estimate, Relay the one-second step adjustment.

Observed and residual compare shifts >=+.01 to <=-.01. Matched pairs
use cutoffs +/-.005 within demo and regulation half, then the same
site, then a buy and health caliper, then a broader position caliper.
Pairs minimize scaled distance without replacement and use no future
variables. Positive means movement towards the focus. Residual rows
subtract State predictions. Contributions partition held win gains
by subsequent outcomes only. Every contribution uses all observations
in its denominator. Group mean decompositions are diagnostics only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from larchearly16 import LINK, WIN
from shoalgap16 import estimates
from yarnflow16 import SIDE
from zephyrstart16 import backup, ridge, side, spawn


def trajectories(d, h, ix, r, focus):
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"][ix], r)
        end = f["remaining"][ix]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ok = (group[r + 1] == group[r]) & (d.seconds.to_numpy()[r + 1] == frame.seconds.to_numpy() + 5)
    assert np.array_equal(ok, end > 320)
    next = np.where(ok, r + 1, r)
    x = h[next, -11:, :, :6].copy()
    x[~ok] = 0
    np.testing.assert_array_equal(h[r[ok], -1, :, :6], x[ok, 0])
    # Unsmoothed radar routes to fixed sites, every 32 ticks.
    path = OUT / "arborstart-routes-local.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(r, z["r"])
            dist = z["dist"]
    else:
        meta = frame.iloc[np.repeat(np.arange(len(frame)), 11)].reset_index(drop=True)
        dist = spawn(meta, x[:, :, :, :3].reshape(-1, 10, 3)).reshape(-1, 11, 2, 10).astype("f")
        np.savez(path, r=r, dist=dist)
    live = x[:, :, :, 5] > 0
    v = dist[np.arange(len(r)), :, focus]
    near = (v <= 650) & live
    with np.load(OUT / "oakgrid-local.npz") as g:
        np.testing.assert_array_equal(near[:, -1], g["aux"][ix, :, 0])
        now = g["near"][ix]
    np.testing.assert_allclose(v[ok, 0][live[ok, 0]], now[ok][live[ok, 0]], atol=0.001)
    return near, v, live, end


def combat(r, tick):
    # At both pauses map each regular row to its replay's first round row.
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    key = tick[0]
    now = tick[1]
    n = len(r)
    hit = np.full((n, 10, 10), 9999, int)
    death = np.full((n, 10), 9999, int)
    dmg = np.zeros((n, 2))
    trade = np.zeros(n, bool)
    first = np.full(n, -1, int)
    for q, (k, clock) in enumerate(zip(key, now, strict=True)):
        lo, hi = np.searchsorted(e[:, 0], [k, k + 1])
        _, stamp, i, j, gun, kind, hp = e[lo:hi].T
        lag = stamp - clock
        future = lag > 0
        valid = future & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        fire = valid & (gun > 0) & (kind == 0) & (hp > 0)
        np.minimum.at(hit[q], (i[fire], j[fire]), lag[fire])
        kills = future & (kind == 1) & (j >= 0)
        np.minimum.at(death[q], j[kills], lag[kills])
        five = fire & (lag <= 320)
        np.add.at(dmg[q], i[five] // 5, hp[five])
        gun_kill = kills & valid & (gun > 0) & (lag <= 320)
        if gun_kill.any():
            at = np.flatnonzero(gun_kill & (lag == lag[gun_kill].min()))
            if len(at) == 1:
                slot = at[0]
                first[q] = i[slot] // 5
                trade[q] = (
                    valid
                    & kills
                    & (j == i[slot])
                    & (i != j[slot])
                    & (death[q, i] >= lag)
                    & (lag > lag[slot])
                    & (lag <= lag[slot] + 128)
                ).any()
    with np.load(OUT / "outcomes-local.npz") as g:
        np.testing.assert_array_equal(np.where(death <= 320, death, 0), g["when"][r])
    return hit, death, dmg, first, trade


def race(a, b):
    early = np.arange(a.shape[1])
    return np.where(a, early, 99).min(1) < np.where(b, early, 99).min(1)


def labels(r, f, d, h, ix, tick, focus):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    near, v, live, end = trajectories(d, h, ix, r, focus)
    hit, death, dmg, first, trade = combat(r, (key, tick))
    counts = near.reshape(len(f), 11, 2, 5).sum(3)
    t = counts[:, :, 0]
    c = counts[:, :, 1]
    new = near & (v[:, 0, None, :] > 750)
    reinf = (t[:, 0] < 2) & (c[:, 0] < 2)
    ct = hit[:, 5:].min((1, 2))
    opp = hit[:, :5].min((1, 2))
    deaths = side(death <= 320)
    later = side(death <= 960)
    y = dict(
        CT_win=1 - f.win.to_numpy(),
        CT_first=(ct <= 320) & (ct < opp),
        T_first=(opp <= 320) & (opp < ct),
        CT_first_late=(ct > 64) & (ct <= 320) & (ct < opp),
        CT_first15=(ct <= 960) & (ct < opp),
        CT_HP=dmg[:, 1] > dmg[:, 0],
        CT_open=first == 1,
        CT_clean=(first == 1) & ~trade,
        CT_trades=(first == 0) & trade,
        CT_loses=(first == 0) & ~trade,
        CT_net=deaths[:, 0] > deaths[:, 1],
        T_net=deaths[:, 1] > deaths[:, 0],
        CT_net15=later[:, 0] > later[:, 1],
        T_net15=later[:, 1] > later[:, 0],
        CT_entry=race(new[:, :, 5:].any(2), new[:, :, :5].any(2)),
        T_entry=race(new[:, :, :5].any(2), new[:, :, 5:].any(2)),
        CT_second=race(c >= 2, t >= 2),
        CT_reinforce=race(c >= 2, t >= 2) & reinf,
        CT_before_T=race(c >= 2, t >= 1) & (c[:, 0] < 2) & (t[:, 0] == 0),
        CT_two=c[:, -1] >= 2,
        CT_three=c[:, -1] >= 3,
        CT_more=c[:, -1] > t[:, -1],
        CT_pressure=(c[:, -1] > t[:, -1]) & (t[:, -1] > 0),
        CT_contested=(c[:, -1] >= 2) & (t[:, -1] > 0),
        T_overload=t[:, -1] > c[:, -1],
        CT_gain=(c[:, -1] > c[:, 0]) & (end > 320),
    )
    return y, reinf, c, t, near, hit, death


def sample():
    d, h = development()[:2]
    with np.load(OUT / "islegrid-local.npz") as z:
        allr = z["r"]
        ix = np.flatnonzero(np.isin(d.seconds.to_numpy()[allr], [10, 15]))
        r = allr[ix]
        tick = z["tick"][ix]
        tr = z["strict_train"][:, ix]
        te = z["strict_test"][:, ix]
    f = d.iloc[r].reset_index(drop=True)
    with np.load(OUT / "yarnflow-strict-factors-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        focus = z["focus"][ix]
        danger = z["drive"][ix]
        enabled = ~z["disabled"][ix]
        adjust = (z["watch"][ix] + z["lone"][ix] + z["team"][ix]).sum(1) * enabled
    y, reinf, c, t, near, hit, death = labels(r, f, d, h, ix, tick, focus)
    return d, h, ix, r, f, tr, te, focus, danger, enabled, adjust, y, reinf, c, t, near, hit, death


def later(d, h, ix, r, f, focus):
    # Immediate post-10s observations are complete. For +10s and +15s,
    # report continuing live positions only if there is an exact sample.
    gid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    clocks = d.seconds.to_numpy()
    p = np.load(OUT / "passagegrid-local.npz")
    remaining = p["remaining"][ix]
    extra = {}
    with np.load(OUT / "pressgrid-local.npz") as z:
        routes = z["dist"][:, :, -1, :, 0]
    for lag in [10, 15]:
        pos = pd.MultiIndex.from_arrays([gid, clocks]).get_indexer(pd.MultiIndex.from_arrays([gid[r], clocks[r] + lag]))
        live = h[pos, -1, :, 5] > 0
        missing = (pos < 0) & (remaining > 64 * lag)
        assert missing.sum() <= 2
        at = (routes[pos, focus] <= 650) & live & (pos[:, None] >= 0)
        t, c = side(at).T
        extra[f"CT_two{lag}"] = c >= 2
        extra[f"CT_more{lag}"] = c > t
        extra[f"CT_held{lag}"] = (c >= t) & (t > 0)
        extra[f"T_edge{lag}"] = t > c
        extra[f"CT_empty{lag}"] = (c == 0) & (t > 0)
        extra[f"T_in{lag}"] = t > 0
    return extra


def prepare():
    d, h, ix, r, f, tr, te, focus, danger, enabled, adjust, y, reinf, c, t, near, hit, death = sample()
    y.update(later(d, h, ix, r, f, focus))
    with np.load(OUT / "zephyrstart-local.npz") as z:
        group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        lookup = pd.Index(group[z["r"]]).get_indexer(group[r])
        assert (lookup >= 0).all()
        start = spawn(f, z["xyz"][lookup])
    with np.load(OUT / "wakeroute-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        route = z["dist"][ix]
    with np.load(OUT / "oakgrid-local.npz") as z:
        carrier = z["carrier"][ix]
        now = z["near"][ix]
    n = len(f)
    row = np.arange(n)
    u = h[r, -9:]
    live = u[:, -1, :, 5] > 0
    M = (SIDE[:, None] != SIDE) & live[:, None] & live[:, :, None]
    pos = u[:, :, :, :3]
    pair = np.linalg.norm(pos[:, :, None] - pos[:, :, :, None], axis=-1)
    close = M[:, None] & (pair[:, 1:] <= 1100)
    current = close[:, -4:].any((1, 3))
    prior = close[:, :4].any((1, 3))
    dist = np.where(M, pair[:, -1], 9999)
    peer = rotate(live)
    gate = backup(current)
    wrong = gate[row[:, None], peer]
    ctr = np.where(live[:, 5:], now[:, 5:], 9999).argmin(1) + 5
    pusher = np.where(live[:, :5], now[:, :5], 9999).argmin(1)
    direct = route[row, focus]
    away = route[row, 1 - focus]
    rel = np.exp(-direct / 850) * live[:, None]
    alt = np.exp(-away / 850) * live[:, None]
    facing = rel[:, -1] - rel[:, 0]
    other = alt[:, -1] - alt[:, 0]
    safe = (SIDE == 1) * (1 - danger).clip(0) * enabled[:, None]
    motion = 0.08 * safe * facing
    delta = motion * gate
    with np.load(OUT / "zephyrstart-adjust-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        np.testing.assert_allclose(delta.sum(1), -z["delta"][ix], atol=1e-7)
    # Is support tied to the forward opponent or a separate distraction?
    src = close[:, -4:].any(1)
    within = src[row, :, pusher]
    trigger = backup(within).astype(bool)
    pair_to_front = dist[row, :, pusher]
    k = np.argmin(pair_to_front, axis=1)
    assert (k >= 5).all()
    front = np.arange(10) == ctr[:, None]
    closest = np.arange(10) == k[:, None]
    # Fold-local baselines never see held round predictions.
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0]
    gear = side(buy[:, :, 2])
    diff = gear[:, 1] - gear[:, 0]
    hp = side(u[:, -1, :, 5])
    num = side(live)
    speed = np.linalg.norm(pos[:, -1] - pos[:, -3], axis=2)
    economy = np.c_[
        gear,
        side(buy[:, :, 1]),
        side(buy[:, :, 3]),
        side(buy[:, :, 4]),
        side(buy[:, :, 5]),
        hp,
        num,
        np.tanh(diff / 5500),
        abs(diff),
        pd.get_dummies(f["map"], dtype=float).values,
    ]

    def summary(a):
        return np.c_[side(a), a.reshape(n, 2, 5).max(2), a.reshape(n, 2, 5).min(2)]

    area = now <= 650
    # Eligibility for subgroup scoring uses only current live slots.
    reinf = (side(live & area) < 2).all(1)
    lead_now = side(live & area)[:, 1] > side(live & area)[:, 0]
    y.update(kept=lead_now & y["CT_more10"], gained=~lead_now & y["CT_more10"], lost=lead_now & ~y["CT_more10"])
    equip = np.c_[economy, summary(start[row, focus]), summary(start[row, 1 - focus])]
    nearest = np.exp(-dist.min(2) / 900)
    state = np.c_[
        equip,
        focus,
        summary(rel[:, -1]),
        summary(alt[:, -1]),
        side(live & area),
        summary(nearest),
        side(current),
        side(prior),
        side(danger),
        summary(speed * live),
        (carrier * rel[:, -1]).sum(1),
        rel[row, -1, k],
        rel[row, -1, pusher],
        nearest[row, k],
        nearest[row, ctr],
        nearest[row, pusher],
    ]
    signed = delta.sum(1)
    frozen = np.c_[
        state,
        side(facing),
        side(other),
        side(backup(prior) * facing),
        side(np.maximum(facing, 0)),
        side(np.minimum(facing, 0)),
    ]
    # Spectator-specific pair overlap with the current closest attacker.
    opening = np.stack([hit[:, 5:, :5].min((1, 2)), hit[:, :5, 5:].min((1, 2))], 1)
    first = opening[:, 0] < opening[:, 1]
    helper = gate & ~current & (SIDE == 1) & live
    gun = hit.min(2)
    loss = hit.min(1)

    def candidate(mask, event):
        return (mask & event).any(1)

    y.update(
        CT_line=first & (gun[row, k] <= 320) & (gun[row, k] == opening[:, 0]),
        CT_helper=first & (opening[:, 0] <= 320) & candidate(helper, gun == opening[:, 0, None]),
        CT_cover=candidate(helper, gun <= 320),
        T_lead_dead=death[row, pusher] <= 320,
        CT_point_loss=death[row, k] <= 320,
        CT_point_hit=gun[row, k] <= 320,
        CT_point_hurt=loss[row, k] <= 320,
        CT_hurt=candidate(helper, loss <= 320),
    )
    add = dict(
        gate=signed,
        prior=(motion * backup(prior)).sum(1),
        other=(motion * wrong).sum(1),
        direct=(motion * current).sum(1),
        rival=(0.08 * safe * other * gate).sum(1),
        global_motion=motion.sum(1),
        screen=(delta * ~current).sum(1),
        anchor=(delta * front).sum(1),
        reserve=(delta * ~front).sum(1),
        point=(delta * closest).sum(1),
        others=(delta * ~closest).sum(1),
        lead=(delta * trigger).sum(1),
        rest=(delta * ~trigger).sum(1),
    )

    # Price substitution. Advancing adds less when several defenders
    # already cover the objective. Defense need not scale linearly.
    index = np.arange(10)

    def product_except(values):
        return np.prod(np.where((index[:, None] != index) & (SIDE == 1), 1 - values[:, None, :], 1), axis=2)

    solo = product_except(rel[:, -1])
    past = product_except(rel[:, 0])
    other_site = product_except(alt[:, -1])
    ability = (u[:, -1, :, 5] / 100 + np.minimum(u[:, -1, :, 7] / 5000, 1)) / 2
    coverage = product_except(rel[:, -1] * ability)
    closest_T = np.where(live[:, :5], direct[:, -1, :5], 9999).min(1)
    runner = direct[:, -1] <= closest_T[:, None]
    on_time = direct[:, 0] <= closest_T[:, None]
    diff_ld = direct[:, -1] - closest_T[:, None]
    shift = direct[:, 0] - direct[:, -1]
    overlap = np.exp(-(abs(diff_ld) / 650))
    for key, weight in dict(
        exclusive=solo,
        held=1 - solo,
        thin=2 * solo,
        thin_gear=1.5 * coverage,
        opposite=2 * other_site,
        both=solo + past,
        weak=2 - 2 * solo,
        price=2 * ability,
        early=runner,
        late=~runner,
        was_early=on_time,
        edge=2 * overlap,
        pass_now=(runner != on_time),
        direct_fast=abs(shift) > 180,
        joint=1 + solo,
        stepup=2 * (now <= 650),
        stay=2 * (now > 650),
        focus_near=2 * (rel[:, -1] >= alt[:, -1]),
        focus_far=2 * (rel[:, -1] < alt[:, -1]),
        ahead=2 * (facing > 0),
        yielding=2 * (facing < 0),
        twice=np.full_like(solo, 2),
    ).items():
        add[key] = (delta * weight).sum(1)
    closestCT = np.where(live[:, 5:], direct[:, -1, 5:], 9999).min(1)
    startingCT = np.where(live[:, 5:], start[row, focus, 5:], 9999).min(1)
    startingT = np.where(live[:, :5], start[row, focus, :5], 9999).min(1)
    match = dict(
        focus=focus,
        x=np.c_[
            gear / 8000,
            (hp[:, 1] - hp[:, 0]) / 125,
            closest_T / 800,
            closestCT / 500,
            startingCT / 400,
            startingT / 400,
            side(live & area)[:, 1],
            dist.min((1, 2)) / 650,
        ],
    )

    group = dict(
        all=np.ones(n, bool),
        clean=(hp == 500).all(1),
        balanced=(abs(diff) <= 3000),
        clean_equal=(hp == 500).all(1) & (abs(diff) <= 3000),
        uneven=abs(diff) > 3000,
        any_close=gate[:, 5:].any(1),
        respond=(gate[:, 5:].any(1) & reinf),
        hot=trigger[:, 5:].any(1),
        split=gate[:, 5:].any(1) & ~trigger[:, 5:].any(1),
    )
    group.update(ahead_now=lead_now, not_ahead_now=~lead_now)
    add.update(
        keep=signed * lead_now,
        recover=signed * (~lead_now),
        keep_more=signed * (1 + lead_now),
        recover_more=signed * (2 - lead_now),
    )
    return f, r, ix, tr, te, dict(equip=equip, state=state, frozen=frozen), add, group, y, adjust, match


def score(rows, mode, when, f, group, ref, key, Y, p, q, names):
    keep = group
    s = Y[keep]
    a = p[keep]
    b = q[keep]
    e = (a - s) ** 2
    other = (b - s) ** 2
    dif = e - other
    ci, n, pos = estimates(f[keep], dif)
    for j, label in enumerate(names):
        rows.append(
            dict(
                mode=mode,
                clock=when,
                label=label,
                ref=ref,
                model=key,
                n=len(s),
                events=s[:, j].sum(),
                rate=s[:, j].mean(),
                p=a[:, j].mean(),
                q=b[:, j].mean(),
                base=e[:, j].mean(),
                score=other[:, j].mean(),
                gain=dif[:, j].mean(),
                low=ci[0, j],
                high=ci[1, j],
                series=n,
                up=pos[j],
            )
        )


def fit_rows(rows, when, f, sel, tr, te, Y, names, design, add):
    frame = f[sel].reset_index(drop=True)
    y = Y[sel]
    allrows = np.ones(len(y), bool)
    train = tr[:, sel]
    test = te[:, sel]
    assert np.all(test.sum(0) == 1) and not (train & test).any()
    pred = {}
    for base in ["equip", "state", "frozen"]:
        x = design[base][sel]
        use = ["gate"] if base != "state" else ["gate", "prior", "direct", "rival", "other", "global_motion", "screen"]
        models = {base: x}
        for tag in use:
            models[tag] = np.c_[x, add[tag][sel] * 100]
        for k, u in models.items():
            ph = np.empty_like(y)
            for a, b in zip(train, test, strict=True):
                if b.any():
                    ph[b] = ridge(u, y, a, b)
            pred[k] = ph.clip(0.001, 0.999)
        score(rows, "hold", when, frame, allrows, base, "gate", y, pred[base], pred["gate"], names)
        if base == "state":
            for tag in use[1:]:
                score(rows, "hold", when, frame, allrows, tag, "gate", y, pred[tag], pred["gate"], names)
            pr = pred["state"].copy()
    return pr


def descriptive(rows, when, f, sel, Y, names, add, pred, group):
    frame = f[sel].reset_index(drop=True)
    y = Y[sel]
    # Comparing large, opposite known-at-clock shifts, without conditioning on outcomes.
    for key in ["gate", "screen", "reserve", "anchor"]:
        a = add[key][sel]
        plus = a >= 0.01
        minus = a <= -0.01
        if min(plus.sum(), minus.sum()) < 25:
            continue
        g = pd.factorize(frame.series)[0]
        n = g.max() + 1
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, 5000)
        for method, val in [("observed", y), ("residual", y - pred)]:

            def stats(mask, val=val, boot=boot, n=n, g=g):
                sums = np.zeros((n, y.shape[1]))
                np.add.at(sums, g[mask], val[mask])
                values = boot @ sums / (boot @ np.bincount(g[mask], minlength=n)).clip(min=1)[:, None]
                return val[mask].mean(0), values

            up, ba = stats(plus)
            down, bb = stats(minus)
            ci = np.quantile(ba - bb, [0.025, 0.975], axis=0)
            for j, label in enumerate(names):
                rows.append(
                    dict(
                        mode=method,
                        clock=when,
                        label=label,
                        ref=key + "_negative",
                        model=key + "_positive",
                        n=plus.sum(),
                        ref_n=minus.sum(),
                        events=y[plus, j].sum(),
                        ref_events=y[minus, j].sum(),
                        p=down[j],
                        q=up[j],
                        gain=up[j] - down[j],
                        low=ci[0, j],
                        high=ci[1, j],
                        series=n,
                    )
                )


def win(rows, when, f, sel, ix, Y, adjust, add, group):
    frame = f[sel].reset_index(drop=True)
    y = Y[sel, :1]
    ids = ix[sel]
    with np.load(OUT / "umberjoint-strict-clock-local.npz") as a:
        joint = a["blend"][ids]
        v = joint @ WIN + adjust[sel]
        law = joint @ LINK
    with np.load(OUT / "yarnflow-strict-clock-local.npz") as a:
        p = dict(relay=1 - a["relay_short"][ids] @ WIN, zero=1 - a["relay_none"][ids] @ WIN)

    def ct(delta):
        return 1 - (v - delta).clip(law[:, 3], 1 - law[:, 2])

    np.testing.assert_allclose(ct(0), p["zero"], atol=1e-6)
    for k, a in add.items():
        p[k] = ct(a[sel])
    for scope, m in group.items():
        g = m[sel]
        if g.sum() < 20:
            continue
        pairs = [("zero", "gate"), ("relay", "gate")]
        if scope == "all":
            pairs.extend([("relay", k) for k in ["keep", "recover", "keep_more", "recover_more", "twice"]])
        if scope == "all":
            pairs.extend([(k, "gate") for k in add if k != "gate"] + [("zero", k) for k in add if k != "gate"])
        for a, b in pairs:
            score(rows, "win_" + scope, when, frame, g, a, b, y, p[a][:, None], p[b][:, None], ["CT_win"])
    return p


def matched(rows, f, sel, Y, names, add, pred, match):
    # Within-demo same half makes player side and map fixed and keeps
    # both clocks inside the same bootstrap cluster. Current setup but
    # not future outcomes determines an optimal one-to-one pairing.
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    time = f.seconds.to_numpy()[sel][0]
    frame = f[sel].reset_index(drop=True)
    x = match["x"][sel]
    y = Y[sel]
    delta = add["gate"][sel]
    half = frame["round"].to_numpy() <= 12
    frame = frame.assign(half=half, focus=match["focus"][sel])
    for tag in ("same_side", "same_site", "buy", "position"):
        extra = [] if tag == "same_side" else ["focus"]
        pairs = []
        for ids in frame.groupby(["series", "demo", "half", *extra]).indices.values():
            valid = frame["round"].to_numpy()[ids] <= 24
            a = ids[valid & (delta[ids] >= 0.005)]
            b = ids[valid & (delta[ids] <= -0.005)]
            if not len(a) or not len(b):
                continue
            dist = cdist(x[a], x[b])
            buy = cdist(x[a, :3], x[b, :3])
            banned = np.zeros_like(dist, dtype=bool)
            if tag in ("buy", "position"):
                banned |= buy > 1.5
            if tag == "position":
                banned |= dist > 2.5
            r, c = linear_sum_assignment(dist + 1000 * banned)
            pairs.extend((a[i], b[j]) for i, j in zip(r, c, strict=True) if not banned[i, j])
        if len(pairs) < 10:
            continue
        a, b = np.array(pairs).T
        for mode, val in [("matched", y), ("matched_residual", y - pred)]:
            dif = val[a] - val[b]
            ci, n, pos = estimates(frame.iloc[a], dif)
            for j, label in enumerate(names):
                if label not in (
                    "CT_win",
                    "CT_more10",
                    "CT_more15",
                    "CT_first",
                    "CT_net15",
                    "T_net15",
                    "CT_entry",
                    "CT_reinforce",
                    "CT_two",
                ):
                    continue
                rows.append(
                    dict(
                        mode=mode,
                        clock=time,
                        label=label,
                        ref=tag,
                        model="opposite",
                        n=len(a),
                        ref_n=len(b),
                        events=y[a, j].sum(),
                        ref_events=y[b, j].sum(),
                        q=val[a, j].mean(),
                        p=val[b, j].mean(),
                        gain=dif[:, j].mean(),
                        low=ci[0, j],
                        high=ci[1, j],
                        series=n,
                        up=pos[j],
                        mean_gap=np.linalg.norm(x[a] - x[b], axis=1).mean(),
                    )
                )


def decompose(rows, when, sel, f, p, Y, match):
    """Attribution of held loss differences only. Never calibrate from these groups.

    With w = q - p and e = y - p, Brier gain = 2we - w². Apply this
    identity to group means to get the between-group term. Remainder
    is twice within-group covariance minus within-group variance.
    Rebuild means inside each series bootstrap draw, with no smoothing.
    """
    frame = f[sel].reset_index(drop=True)
    y = Y[sel, 0]
    s = pd.factorize(frame.series)[0]
    n = s.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, 5000)
    mult = np.r_[np.ones((1, n), int), boot]
    z = match["x"][sel]
    site = match["focus"][sel]
    gear = np.digitize(z[:, 1] - z[:, 0], [-0.375, 0.375])
    for key, group in dict(
        all=[np.ones(len(y))],
        map=[frame["map"]],
        map_site=[frame["map"], site],
        map_site_buy=[frame["map"], site, gear],
        demo_site=[frame.series, frame.demo, site],
    ).items():
        g = pd.factorize(pd.MultiIndex.from_arrays(group))[0]
        count = np.zeros((n, g.max() + 1))
        np.add.at(count, (s, g), 1)

        def build(x, s=s, g=g, count=count, mult=mult):
            a = np.zeros_like(count)
            np.add.at(a, (s, g), x)
            return mult @ a

        size = mult @ count
        for name in ["zero", "relay"]:
            q = p["gate"]
            a = p[name]
            residual = y - a
            w = q - a
            allgain = (mult @ np.bincount(s, weights=w * (2 * residual - w))) / size.sum(1)
            between = (build(w) * build(2 * residual - w) / size.clip(1)).sum(1) / size.sum(1)
            for label, val in dict(between=between, within=allgain - between).items():
                lo, hi = np.quantile(val[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        mode="decompose_" + label,
                        clock=when,
                        label="CT_win",
                        ref=name,
                        model=key,
                        n=len(y),
                        groups=g.max() + 1,
                        gain=val[0],
                        low=lo,
                        high=hi,
                        series=n,
                    )
                )


def where_gain(rows, when, sel, f, p, Y, names):
    """Contributions to unconditional held Brier improvement by realized outcomes."""
    frame = f[sel].reset_index(drop=True)
    y = Y[sel, 0]
    obs = dict(zip(names, Y[sel].T.astype(bool), strict=True))
    sets = dict(
        change=["kept", "gained", "lost"],
        damage5=["CT_first", "T_first"],
        net5=["CT_net", "T_net"],
        net15=["CT_net15", "T_net15"],
        area10=["CT_more10", "T_edge10"],
        entry=["CT_entry", "T_entry"],
        reinforce=["CT_reinforce"],
    )
    for k, keys in sets.items():
        blocks = [obs[name] for name in keys]
        assert (np.sum(blocks, axis=0) <= 1).all()
        blocks = np.stack([*blocks, ~np.any(blocks, axis=0)], 1)
        for ref in ("zero", "relay"):
            dif = (p[ref] - y) ** 2 - (p["gate"] - y) ** 2
            ci, n, pos = estimates(frame, blocks * dif[:, None])
            for j, tag in enumerate(keys + ["rest"]):
                m = blocks[:, j]
                rows.append(
                    dict(
                        mode="contribution_" + k,
                        clock=when,
                        label=tag,
                        ref=ref,
                        model="gate",
                        n=m.sum(),
                        events=y[m].sum(),
                        rate=y[m].mean(),
                        gain=np.mean(m * dif),
                        low=ci[0, j],
                        high=ci[1, j],
                        series=n,
                        up=pos[j],
                    )
                )


def main():
    f, r, ix, tr, te, design, add, group, y, adjust, match = prepare()
    names = list(y)
    assert names[0] == "CT_win"
    Y = np.column_stack(list(y.values())).astype(float)
    rows = []
    for when in (10, 15):
        sel = f.seconds.to_numpy() == when
        pred = fit_rows(rows, when, f, sel, tr, te, Y, names, design, add)
        descriptive(rows, when, f, sel, Y, names, add, pred, group)
        matched(rows, f, sel, Y, names, add, pred, match)
        p = win(rows, when, f, sel, ix, Y, adjust, add, group)
        decompose(rows, when, sel, f, p, Y, match)
        where_gain(rows, when, sel, f, p, Y, names)
        np.savez(OUT / f"arborstart-{when}-local.npz", r=r[sel], state_pred=pred, names=names, labels=Y[sel], **p)
    pd.DataFrame(rows).to_csv(OUT / "arborstart.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
