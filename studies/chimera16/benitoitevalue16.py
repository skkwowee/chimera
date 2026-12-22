"""Benitoite. Apply Brookite Smooth unchanged at one second.

Refit the same estimators and 5000 buy rule on an earlier prefix.
At exactly 64 ticks after a qualifying Salal injury include every
live player whose HP fell further since that injury. Require the
round still ongoing with both sides alive and HP consistent with
the death log. Do not require any survival or wound at +128. Lag
angles by 32 ticks. The historical damage lookback remains 128 ticks.
Replay inventory is freshly sampled at +64. No later equipment.
No new forecast fitting choices. Use Brookite's run function directly.
The raw decisions follow Hiddenite, Andradite, Spodumene and Tanzanite,
with the time-dependent parts reproduced here to keep earlier studies
unchanged. Use estimated lines of sight and both teams' hidden data.

Primary strict first-per-round T win Brier of Smooth vs Field. Smooth
uses Cross from full live angles when team buys differ by at least
5000. Else average Cross and the same-tick mean of wounded actors'
Field estimates, in T orientation. Cycle and Old change only Cross
angles to those of another living teammate and the same player's
earlier pose. Quiet omits angle features. Angle ablations retain the
same Pool component. Strict excludes teams, map and event. Clean also
excludes shared players. Only development, overlapping transfer panels.
Series intervals hold refits fixed. Drop3 omits three most favorable
series for each comparison. Positive gains improve Brier or log loss.

Pick the first clock before any retrospective stratification. Future
all-cause deaths in ticks 1..16, 17..32 or later are for evaluation
only. Clear32 includes no death by 32 even if the round has ended.
Open32 additionally requires the round remain live at 32. These are
post-outcome diagnostics, not deployable selection rules. No causal
or actual perception inference.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from brookitevalue16 import OUT, SPLIT, boot, degrees, frame, geometry, rotate, run, v
from cedarview16 import events
from history16 import development
from zoisitekit16 import DemoParser, sources
from zones16 import ZONE


def samples(z):
    t, d, r = z["t"], z["d"], z["r"]
    e = t["e"]
    now = t["clock"] + 64
    order = t["order"]
    n = len(r)
    row = np.arange(n)
    with np.load(OUT / "refugegrid-local.npz") as f:
        np.testing.assert_array_equal(t["clock"], f["tick"][e])
        rem = f["remaining"][e] - 64
        plant = f["plant"][e] - now
        idx = f["off"].searchsorted(64)
        assert f["off"][idx] == 64
        cur = f["x"][e, idx][row[:, None], order]
    hp = cur[:, :, 5]
    initial = t["pos"][:, :, 3, 5]
    live = hp > 0
    agree = (live == (t["dt"] > 64)).all(1)
    use = (rem > 0) & live.reshape(n, 2, 5).any(2).all(1) & agree
    injured = (hp < initial) & live
    a, j = np.where(use[:, None] & injured)
    print(
        "clock, wound clocks, observations, mismatch",
        use.sum(),
        len(np.unique(a)),
        len(a),
        sum((rem > 0) & ~agree),
        flush=True,
    )
    r0 = r[a]
    who = order[a, j]

    ev, fall, _, _ = events(d, t)
    dt = fall[r0] - now[a, None]
    next_death = np.where(dt > 0, dt, 10**8).min(1)
    y = dict(win=np.where(j < 5, z["y"][a], 1 - z["y"][a]))
    order = order[a]
    tick = now[a]
    r = r0
    own = ev[(ev[:, 2] >= 0) & (ev[:, 4] == 1)]
    dmg = own[(own[:, 5] == 0) & (own[:, 3] >= 0) & (own[:, 6] > 0) & (own[:, 2] // 5 != own[:, 3] // 5)]
    fire = own[own[:, 5] == 2]

    def age(tab, hit):
        source = tab[:, 0].astype(np.int64) * 10 + tab[:, 2]
        q = r[:, None] * 10 + order
        if hit:
            source = source * 10 + tab[:, 3]
            q = q * 10 + who[:, None]
        stamp = np.sort(source * 10**8 + tab[:, 1])
        query = q * 10**8 + tick[:, None]
        return np.minimum(9999, query - np.r_[-(10**15), stamp][stamp.searchsorted(query, side="right")])

    recent = age(dmg, True)
    fireage = age(fire, False)

    age = recent.min(1)
    fire = fireage[np.arange(len(j)), j]
    # Geometry sees only current poses. Reuse one sample for all wounded slots.
    ids, ix = np.unique(a, return_inverse=True)
    g = geometry(d, cur[ids, None], z["r"][ids], z["clock"][ids, None] + 1)[:, 0]
    slot = np.arange(10)
    friend = (slot // 5 == j[:, None] // 5) & (slot != j[:, None]) & live[a]
    enemy = (slot // 5 != j[:, None] // 5) & live[a]

    def peak(x, mask=enemy):
        return (x * mask).max(1)

    p = g[ix, j]
    q = g[ix, :, j]
    expo = peak(q[:, :, 6])
    tone = peak(p[:, :, 6])
    pos = cur[a, j]
    time = z["clock"][a] + 1
    attack = who < 5
    old = initial[a, j] / 100
    value = hp[a, j] / 100

    def side(mask):
        total = lambda x: (mask * x).sum(1)
        return np.c_[
            mask.sum(1),
            total(hp[a]) / 100,
            total(cur[a, :, 7]) / 4500,
            total(injured[a]),
            peak(p[:, :, 0], mask),
            peak(p[:, :, 1] * p[:, :, 0], mask),
        ]

    peers = side(friend)
    opponents = side(enemy)
    gone = t["live"][a] & ~live[a]
    same_team = slot // 5 == j[:, None] // 5
    losses = np.c_[(gone & same_team).sum(1), (gone & ~same_team).sum(1)]
    # Remove current HP only. Report lag of last gun injury but never the amount.
    raw = np.c_[
        attack,
        time,
        (attack * 2.0 - 1) * np.exp(-np.maximum(115 - time, 0) / 20),
        plant[a] <= 0,
        attack * (plant[a] <= 0),
        (-plant[a]).clip(0) / 64,
        peers,
        opponents,
        losses,
        old,
        old <= 0.3,
        pos[:, 6] / 100,
        pos[:, 7] / 4500,
        pos[:, 8],
        pos[:, 9],
        pos[:, 14],
        j == t["hero"][a],
        j == t["threat"][a],
        np.exp(-age / 24),
        age <= 8,
        age > 127,
        np.exp(-fire / 24),
        expo,
        tone,
        peak(q[:, :, 3]),
        peak(p[:, :, 3]),
        peak(q[:, :, 0] * q[:, :, 3]),
        peak(p[:, :, 0] * p[:, :, 4]),
        expo * tone,
        np.linalg.norm(pos[:, :3] - t["pos"][a, j, 3, :3], axis=1) / 500,
    ]
    assert np.isfinite(raw).all()

    x = dict(
        a=a,
        j=j,
        r=r0,
        tick=tick,
        who=who,
        d=d,
        hp=value,
        basic=raw,
        target=y,
        expo=expo,
        recent=recent,
        fireage=fireage,
        delay=next_death,
        left=rem[a],
    )
    return x, cur[a], g[ix]


def prepare(z):
    x, pos, g = samples(z)
    t = z["t"]
    a, j, r, who, tick = [x[k] for k in ("a", "j", "r", "who", "tick")]
    n = len(a)
    row = np.arange(n)
    slots = np.arange(10)
    t["order"][a]
    cur = pos
    live = cur[:, :, 5] > 0
    rival = live & (slots // 5 != j[:, None] // 5)
    friend = live & ~rival & (slots != j[:, None])
    recent = x.pop("recent")
    fireage = x.pop("fireage")
    seen = recent < 128
    past = seen & rival
    new = ~seen & rival
    q = g[row, :, j]
    p = g[row, j]

    def best(col):
        return (g[:, :, :, col] * friend[:, :, None]).max(1)

    ready = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0)
    here = np.stack(
        [q[:, :, k] for k in (0, 1, 2, 3, 4, 6, 7)]
        + [p[:, :, 6], ready, ready * q[:, :, 6], best(0), best(3), best(6), best(7)],
        axis=2,
    ).astype(float)
    gear = np.stack([cur[:, :, 5] / 100, cur[:, :, 7] / 4500, np.exp(-fireage / 24)], axis=2)

    def peak(mask):
        return (here * mask[:, :, None]).max(1)[:, [0, 5, 9, 12]]

    health = x["hp"]
    ownraw = np.c_[
        x["basic"],
        health,
        health <= 0.30,
        (0.30 - health).clip(0),
        x["expo"] * (health <= 0.30),
        past.sum(1),
        new.sum(1),
        peak(past),
        peak(new),
    ]
    # Select the rival only on estimates available at the decision.
    danger = (
        here[:, :, 5] * (1 + here[:, :, 8]) + 0.3 * here[:, :, 0] + 0.15 * here[:, :, 4] + 0.15 * np.exp(-recent / 24)
    )
    top = np.where(rival, danger, -1).argmax(1)

    primary = np.c_[here[row, top, :10], gear[row, top], past[row, top]]
    support = dict(preempt=here[row, top, 10:])
    slot = slots
    own = live & ~rival
    threat = top
    others = rival & (slot != threat[:, None])
    count = own.sum(1)
    away = rival.sum(1)
    equal = count == away
    # Only current state below.
    armed = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0)
    cost = pos[:, :, 7].clip(0, 6000) / 4500
    weak = pos[:, :, 5] <= 30
    edge = g[:, :, :, 6] * (0.4 + 0.6 * armed[:, :, None])
    adjacent = g[:, :, :, 0]
    opposite = slot[None, :, None] // 5 != slot[None, None, :] // 5
    pressure = (edge * opposite).max(1)
    approach = (adjacent * opposite).max(1)

    def summary(mask, pressure):
        return np.c_[
            (pressure * mask).max(1),
            (pressure * mask).sum(1),
            (approach * mask).max(1),
            ((pressure > 0.15) & mask).sum(1),
            (pressure * mask * weak).sum(1),
        ]

    # Candidate helping player selected without any future shot.
    aim = edge[row, :, threat]
    priority = aim + 0.3 * adjacent[row, :, threat] + 0.1 * g[row, :, threat, 4]
    helper = np.where(friend, priority, -1).argmax(1)
    can = friend.any(1)
    risk = (edge[row, :, helper] * others).max(1) * can
    near = (adjacent[row, :, helper] * others).max(1) * can
    danger = (pressure * others).max(1)
    behind = np.c_[
        risk, near, risk * aim[row, helper], cost[row, helper] * can, danger, (edge[row, :, j] * others).max(1)
    ]
    level = np.c_[
        count == 1,
        away == 1,
        (count - away) / (count + away),
        equal,
        np.minimum(count, away),
        (cost * own).sum(1) / count - (cost * rival).sum(1) / away,
    ]
    diffuse = np.c_[summary(friend, pressure), summary(others, pressure)]
    extras = np.c_[behind, diffuse, level]

    x.update(raw=ownraw, primary=primary, support=support, extras=extras)
    return x, pos


@lru_cache(maxsize=1)
def inventory_data(rows, starts, clocks):
    # The only cross-run memory is the equipment extract at the specified clocks.
    d = development()[0]
    r, start, clock = [np.asarray(arr) for arr in (rows, starts, clocks)]
    groups = d.iloc[r].groupby((d.series.astype(str) + "/" + d.demo).to_numpy()[r]).indices
    jobs = {k: p for p, k in sources() if k in groups}
    assert len(jobs) == len(groups)
    # Collapse observed items into presence indicators.
    items = [
        {"awp"},
        {"ak-47"},
        {"m4a4", "m4a1-s"},
        {"aug", "famas", "galil ar", "sg 553", "ssg 08"},
        {"smoke grenade"},
        {"flashbang"},
        {"high explosive grenade", "incendiary grenade", "molotov"},
        {"c4 explosive", "c4"},
    ]

    cols = ["health", "has_defuser", "has_helmet", ZONE]
    out = np.zeros((len(r), 10, 13))
    for k, (key, idx) in enumerate(groups.items()):
        raw = DemoParser(str(jobs[key])).parse_ticks(
            ["team_num", "inventory", "active_weapon_name", *cols],
            ticks=np.unique(np.r_[start[idx], clock[idx]]).tolist(),
        )
        table = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        people = np.zeros((len(idx), 10), np.uint64)
        for s in np.unique(start[idx]):
            f = table.loc[s]
            names = [p for side in (2, 3) for p in sorted(f.index[(f.team_num == side) & (f.health > 0)])]
            assert len(names) == 10
            people[start[idx] == s] = names
        tab = table.reindex(pd.MultiIndex.from_arrays([np.repeat(clock[idx], 10), people.ravel()]))
        packs = [set(str(i).lower() for i in g) if isinstance(g, list) else set() for g in tab.inventory]
        held = np.array([[bool(inventory & group) for group in items] for inventory in packs])
        active = tab.active_weapon_name.fillna("").str.lower().isin(["c4", "c4 explosive"])
        out[idx] = np.c_[tab[cols].to_numpy(dtype=float, na_value=0), held, active].reshape(len(idx), 10, -1)
        if k % 15 == 0:
            print("demo", k + 1, len(jobs), flush=True)
    return out


def setup():
    z = v.setup()
    x, pos = prepare(z)
    t = z["t"]
    a = x["a"]
    ids, ix = np.unique(a, return_inverse=True)
    with np.load(OUT / "refugegrid-local.npz") as f:
        start = f["start"][t["e"][ids]]
    raw = inventory_data(tuple(z["r"][ids]), tuple(start), tuple(t["clock"][ids] + 64))
    current = raw[ix[:, None], t["order"][a]]
    np.testing.assert_array_equal(current[:, :, 0], pos[:, :, 5])
    live = pos[:, :, 5] > 0
    opponent = (np.arange(10) // 5 != x["j"][:, None] // 5) & live
    own = live & ~opponent
    clock = z["clock"][a] + 1
    sign = 2.0 * (x["who"] < 5) - 1
    hp = pos[:, :, 5] / 100

    def net(arr):
        return ((own.astype(float) - opponent.astype(float)) * arr).sum(1)

    def status():
        kit = (current[:, :, 1] > 0) & live
        inside = (current[:, :, 3] > 0) & live
        carrier = (current[:, :, 11] > 0) & live
        drew = (current[:, :, 12] > 0) & live
        planted = x["basic"][:, 3] > 0
        late = np.exp(-np.maximum(115 - clock, 0) / 20)
        missing = ~carrier.any(1) & ~planted
        arm = inside & carrier
        return np.c_[
            sign * missing,
            sign * missing * late,
            sign * arm.any(1),
            sign * drew.any(1),
            sign * (arm & drew).any(1),
            sign * kit.any(1),
            sign * kit.any(1) * planted,
            net(inside),
            net(kit),
            net((1 - hp) * carrier),
        ]

    def inventory(f):
        awp, ak, m4, small, smoke, flashbang, other = f[:, :, 4:11].transpose(2, 0, 1)
        strong = awp + ak + m4 + small
        helmet = f[:, :, 2]
        counts = np.c_[
            net(awp),
            net(ak),
            net(m4),
            net(small),
            net(smoke),
            net(flashbang),
            net(other),
            net(helmet),
            net(strong) / live.sum(1),
            ((own * strong).sum(1) == 0) * 1.0 - ((opponent * strong).sum(1) == 0),
        ]
        return counts

    x["blocks"] = dict(objective=status(), field=inventory(current))
    return z, x


def board(z, x):
    t = z["t"]
    key = np.c_[x["r"], x["tick"]]
    _, u, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    a = x["a"][u]
    r = x["r"][u]
    n = len(r)
    row = np.arange(n)
    sign = 2.0 * (x["who"] < 5) - 1
    win = z["d"].win.to_numpy(float)[r]
    np.testing.assert_array_equal(win[inv], np.where(sign > 0, x["target"]["win"], 1 - x["target"]["win"]))
    team = {k: val * sign[:, None] for k, val in x["blocks"].items()}
    for k in ["objective", "field"]:
        np.testing.assert_allclose(team[k], team[k][u][inv], atol=1e-6)
    with np.load(OUT / "refugegrid-local.npz") as f:
        work = f["x"][t["e"][a]]
        prior, lag, cur = [work[:, f["off"].searchsorted(k)] for k in (0, 32, 64)]
    np.testing.assert_array_equal(cur[inv, x["who"], 5] / 100, x["hp"])
    clock = z["clock"][a] + 1
    g = geometry(z["d"], cur[:, None], r, clock[:, None])[:, 0]
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0].astype(float)
    hp, armor, cost = cur[:, :, 5:8].transpose(2, 0, 1)
    active = hp > 0
    hp = hp / 100
    cost = cost / 4500
    ago = prior[:, :, 5] / 100
    start = buy[:, :, 2] / 4500
    rich = buy[:, :, 12:16].sum(2) > 0
    slot = np.arange(10)
    mask = (slot < 5) * 2.0 - 1

    def diff(value):
        return (value * mask).sum(1)

    def count(value):
        return value.reshape(n, 2, 5).sum(2)

    def peak(value):
        a, b = value.reshape(n, 2, 5).max(2).T
        return a - b

    nt, nc = count(active).T
    total = nt + nc
    lead = nt - nc
    material = (0.55 + 0.45 * np.sqrt(hp)) * (0.5 + 0.5 * cost.clip(0, 1.5)) * active
    gap = diff(material)
    average = count(active * cost) / count(active)
    late = np.exp(-np.maximum(115 - clock, 0) / 18)
    plant = x["basic"][u, 3]
    assert nt.min() > 0 and nc.min() > 0
    basic = np.c_[
        clock,
        late * (1 - plant),
        plant,
        x["basic"][u, 5],
        nt,
        nc,
        lead,
        lead / total,
        np.tanh(lead),
        np.minimum(nt, nc),
        diff(hp),
        diff(active * armor),
        diff(active * cost),
        diff(active * (cost >= 0.67)),
        diff(active * (hp <= 0.3)),
        gap,
        gap / total,
        np.tanh(gap),
        average,
        late * lead,
        lead * average.min(1),
        lead * np.minimum(nt, nc),
        lead * plant,
    ]
    bought = np.c_[team["field"][u], team["objective"][u]]

    def path(gear, premium):
        residual = (cost - gear) * active
        return np.c_[
            diff(gear),
            diff(premium),
            diff(buy[:, :, 3] / 5000),
            diff(gear * active),
            diff(premium * active),
            diff((gear < 0.5) * active),
            diff(gear * (1 - hp)),
            diff(premium * hp),
            diff(residual.clip(0)),
            peak(residual.clip(0)),
            diff(residual.clip(max=0)),
            lead * abs(diff(gear)),
            gap * abs(diff(gear)),
            diff(gear) * (lead == 0),
        ]

    wrong = (slot // 5) * 5 + (slot + 1) % 5
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0)
    opposite = slot[:, None] // 5 != slot[None, :] // 5

    def fight(angles):
        trial = cur.copy()
        trial[:, :, 3:5] = angles
        view = (
            frame(trial, trial[:, :, 10] > 0)[1]
            & (g[:, :, :, 1] > 0)
            & (g[:, :, :, 2] == 0)
            & (trial[:, :, 14, None] <= 0)
            & opposite
        )
        aim = np.exp(-degrees(trial) / 15) * view
        force = aim * (0.25 + 0.75 * ready[:, :, None])
        inbound = force.max(1)
        outgoing = force.max(2)
        weakness = 1 - hp
        danger = inbound * (1 - outgoing)
        vulnerable = (force > 0.2).sum(1)
        hurt = active & (hp < ago)
        return np.c_[
            diff(hp - ago),
            diff((ago > 0) & ~active),
            diff(hurt),
            diff(active * ready),
            diff(view.any(1)),
            diff(inbound),
            peak(inbound),
            diff(outgoing),
            peak(outgoing),
            diff(danger),
            peak(danger),
            diff(weakness * inbound),
            diff(vulnerable >= 2),
            diff(danger * cost),
            diff(outgoing * cost),
            diff(hurt * inbound),
        ]

    def mutual():
        aligned = g[:, :, :, 6] * opposite * (0.25 + 0.75 * ready[:, :, None])
        reply = aligned.transpose(0, 2, 1)
        # Aims on one player by other teammates make disengagement harder.
        remaining = (reply.sum(2)[:, :, None] - reply).clip(0, 1)
        free = aligned * (1 - remaining)
        solo = free * (1 - reply)
        wounded = (hp < ago) & active
        return np.c_[
            diff(free.max(2)),
            diff(solo.max(2)),
            peak(solo.max(2)),
            diff((free * cost[:, None, :]).max(2)),
            diff((free * (1 - hp[:, None, :])).max(2)),
            diff((free * wounded[:, None, :]).max(2)),
            diff(free.max(2) * wounded),
            diff(free.max(2) * cost),
        ]

    spin = rotate(active)
    print("distinct", n, "clocks vs", len(inv), flush=True)
    return dict(
        cycle=fight(cur[row[:, None], spin, 3:5]),
        mutual=mutual(),
        basic=basic,
        inventory=bought,
        path=path(start, rich),
        peer=path(start[:, wrong], rich[:, wrong]),
        live=fight(cur[:, :, 3:5]),
        lag=fight(lag[:, :, 3:5]),
        uneven=abs(diff(start)) >= 5000 / 4500,
        start=diff(start),
        gap=gap,
        y=win,
        sign=sign,
        inv=inv,
        u=u,
        first=np.unique(r, return_index=True)[1],
    )


def main():

    z, x = setup()
    b = board(z, x)
    ix = np.arange(len(x["r"]))
    inv = b["inv"]
    y = b["y"][inv]
    first = v.first(x["r"], x["tick"], -ix)
    np.testing.assert_array_equal(first, b["u"][b["first"]])
    uneven = b["uneven"][inv]
    delay = x["delay"][first]
    left = x["left"][first]
    shared = np.bincount(inv)[inv] > 1
    groups = dict(
        first=first,
        all=ix,
        clock=b["u"],
        instant=first[delay <= 16],
        soon=first[(delay > 16) & (delay <= 32)],
        clear16=first[delay > 16],
        clear32=first[delay > 32],
        clear64=first[delay > 64],
        open32=first[(delay > 32) & (left > 32)],
        open64=first[(delay > 64) & (left > 64)],
        early_uneven=first[uneven[first]],
        early_even=first[~uneven[first]],
        early_shared=first[shared[first]],
        early_single=first[~shared[first]],
        late=ix[z["clock"][x["a"]] >= 65],
    )
    results = []
    for s in SPLIT:
        pred = run(z, x, b, s)
        spread = abs(pred["field"] - pred["pool"])
        for name, i in groups.items():
            if s != "strict" and name not in ("first", "all", "clear32", "clear64"):
                continue
            ci = boot(x, i)
            series = pd.factorize(x["d"].series.to_numpy()[x["r"][i]])[0]
            for key, ref in [
                ("smooth", k) for k in ("field", "pool", "cross", "smooth_quiet", "smooth_cycle", "smooth_old")
            ] + [("cross", k) for k in ("field", "cycle", "old", "quiet")]:
                p = pred[key][i]
                q = pred[ref][i]
                e = (p - y[i]) ** 2
                base = (q - y[i]) ** 2
                px = np.where(y[i] > 0, p, 1 - p)
                qx = np.where(y[i] > 0, q, 1 - q)
                log = (np.log(px.clip(1e-9)) - np.log(qx.clip(1e-9))).mean()
                selected = np.argsort(np.bincount(series, base - e))[-3:]
                trimmed = (base - e)[~np.isin(series, selected)].mean()
                results.append(
                    dict(
                        log=log,
                        drop3=trimmed,
                        split=s,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=len(i),
                        rounds=np.unique(x["r"][i]).size,
                        score=e.mean(),
                        base=base.mean(),
                        obs=y[i].mean(),
                        mean=p.mean(),
                        disagreement=spread[i].mean(),
                        **ci(base - e),
                    )
                )
        print(s, [round(float(w["gain"]), 6) for w in results if w["split"] == s and w["scope"] == "first"], flush=True)
        if s == "strict":
            for k in [
                (pred["smooth"] - pred["smooth_cycle"]) * (y * 2 - 1),
                np.abs(pred["cross"] - pred["cycle"]),
                np.abs(pred["board"] - pred["cross"]),
                spread,
                abs(pred["board"] - pred["field"]),
            ]:
                subset = first[(delay > 32) & (left > 32)]
                j = subset[k[subset].argmax()]
                print(
                    "example",
                    x["delay"][j],
                    x["d"].iloc[x["r"][j]][["series", "demo", "round"]].to_dict(),
                    x["tick"][j],
                    b["start"][inv[j]],
                    b["gap"][inv[j]],
                    x["who"][inv == inv[j]],
                    y[j],
                    {k: round(float(p[j]), 3) for k, p in pred.items()},
                    pred["field"][inv == inv[j]],
                    flush=True,
                )
    pd.DataFrame(results).to_csv(OUT / "benitoitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
