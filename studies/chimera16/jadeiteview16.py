"""Jadeite. Does a new anonymous screen predict an exposed player?

Development only. Broaden Enstatite to all live players on both sides.
For each round use the first eligible fresh opposing firearm wound
from Refugegrid and evaluate one second later (+64). Require active
preplant play with both sides alive at reading. Repeat separately at
+128. Do not condition on an ally falling, camera contact with any
particular rival, a nearby shooter or future survival. Include the
original shooter and victim if still alive. Labels allow round end
and planting. The two landmarks overlap and are not independent tests.

Contact means any rival with an estimated clear head or chest ray,
smoke-clear chest, in the listener's scope-adjusted camera frame
with no reported flash. Fresh means Contact now but none at the
snapshot 16 ticks earlier. Held means both snapshots positive and
Lost means only the earlier one. These flags need not refer to the
same opponent. Busy means gunfire by the player or opposing gun damage
taken in the preceding 32 ticks through the reading. Quiet is neither.
Cold also excludes both shooter and victim of the initial wound.
No actual perception, communication, intent, threat or causal claim.
No raw enemy pose or identity enters a prediction. Reciprocal
screens, a current screen of a later killer and matching teammate
screens are retrospective spectator diagnostics only.

Primary test is Look vs Base for Failure among Quiet players at +64.
Failure means death by enemy gunshot in the next 48 ticks without
dealing positive gun damage to any rival in that window. Also measure
any death, own shot, gun damage dealt, opposing gun kill and a kill
while surviving to the same horizon. Trade means the gun killer of
the responder is in turn gun-killed by a teammate within 96 ticks of
that death, by round end. These are unconditional indicators. The
fatal shooter's presence, support and timing are labels only.

Binary rate fits use training cases per stratum, adding five weighted
cases at the training mean. Base bins side, recent firing, damage,
low health and equipment. Look additionally splits by Contact. Lag
uses the earlier flag, Peer the nearest living teammate's current flag.
Pair uses both snapshots. Only drops Base and retains just Contact.
Base and Look always use the same cohort. A movement control uses
ridge logistic models with public counts, friendly health, gear,
readiness, signed yaw and displacement. Add Contact only to Move,
then earlier contact and its interaction with busy status to History.
A follow-up adds Center, anonymous presence in the central five and
fifteen horizontal degrees either side of the camera axis. Check only
on-screen contacts. No raw coordinates or opponent ID enter the model.

Win also uses one forecast per round and side from a separate model.
Use public sides, time, numbers and friendly status, equipment, motion
and activity aggregates. Add current and previous numbers of friendly
players with a contact and break out the fresh and busy subgroups.
Round labels are not replicated per teammate in these win scores.
Residual group contrasts compare observed Win to the held base team
forecast. The separately labeled Spectator model gives these counts
from both sides. Spectator_center includes opposing center counts too. Only those
spectator diagnostics use opposing camera estimates. Focus augments
Contacts using the two anonymous center counts for the friendly team.
Prior counts concern players still alive at reading.

In a follow-up, forecast Fresh from 16 ticks earlier on players with
no screen at that earlier snapshot. Membership still conditions on
surviving to the main reading. Early uses poses only through the
earlier snapshot and defines Busy there by firing or taking any
damage in 32 ticks. Compare activity, resource and movement controls
with anonymous step and gun sectors, nominal distances 1,100 and 2,000,
excluding self and suppressing eight-tick bins with any other friendly
source. Interpolate between archived positions at 16, 32 and 64 ticks
before main reading. Round resultant direction about early facing to
30 degrees. Rotate by 90 for control. Main contact and all later actions
are labels only. Estimated sound is not verified hearing. Logistic
fits use Tantalite ridge 300 with 14 steps for players and 22 for teams.

Strict excludes event, both teams and map. Teams permits map. Maps
excludes map alone. Tantalite ridge 300, training scales. Positive
gain is reference minus model Brier except group residuals. Intervals
use 5,000 paired series draws holding predictions fixed. Calls retain
one highest score per round over threshold, first row on ties. Lead
is seconds to death on hits. Examples use absolute reading tick then
offsets at 64 Hz and one-based team slots. Exploratory.
"""

import numpy as np
import pandas as pd
from aragonitebank16 import read as bank_read
from enstatiteview16 import OUT, bootstrap, first, folds, frame, load, logits, norm, scale, window, wrap
from scipy.special import expit

FILE = OUT / "jadeiteview.csv"
KEYS = ("failure", "death", "fire", "hit", "kill", "safe_kill", "trade")


def readings(z, age):
    ids = np.flatnonzero(z["age"] == age)
    ids = ids[np.lexsort((z["tick"][ids], z["r"][ids]))]
    keep = ids[np.unique(z["r"][ids], return_index=True)[1]]
    return {
        k: v[keep]
        for k, v in z.items()
        if k in ("x", "tick", "activity", "r", "live", "seen", "kit", "sec", "i", "j", "win")
    }


def labels(q, t, raw, fall, screen):
    """All future fields below serve only as labels and diagnostics."""
    u, i = t["u"], t["i"]
    a, e = window(raw, q["r"], q["tick"], 48)
    _, tick, src, dst, gun, kind, hp = e.T
    event = tick - q["tick"][a]
    active = (src >= 0) & (gun == 1)
    opposing = active & (dst >= 0) & (src // 5 != dst // 5)
    hit = opposing & (kind == 0) & (hp > 0)
    kill = opposing & (kind == 1)

    def earliest(flag, person=src):
        val = np.full((len(q["r"]), 10), 999)
        np.minimum.at(val, (a[flag], person[flag]), event[flag])
        return val[u, i]

    answer = earliest(active & (kind == 2))
    deal = earliest(hit)
    own_kill = earliest(kill)
    dies = earliest(kill, dst)
    by = np.full((len(q["r"]), 10), -1)
    by[a[kill], dst[kill]] = src[kill]
    killer = by[u, i]
    gun_death = killer >= 0
    death = t["loss"] <= 48
    np.testing.assert_array_equal(t["loss"][gun_death], dies[gun_death])
    # Any later enemy gun kill of that killer in the allowed trade interval.
    rr, _, s, d, g, k, _ = raw.T
    valid = (s >= 0) & (d >= 0) & (s // 5 != d // 5) & (g == 1) & (k == 1)
    paid = np.zeros_like(fall, bool)
    paid[rr[valid], d[valid]] = True
    delay = fall[t["r"], killer] - t["tick"] - t["loss"]
    trade = gun_death & paid[t["r"], killer] & (delay > 0) & (delay <= 96)
    failure = gun_death & (deal > 48)
    assert not (gun_death & ~death).any()
    t.update(
        answer=answer, deal=deal, own_kill=own_kill, seen_killer=gun_death & screen[u, i, killer], gun_death=gun_death
    )
    y = dict(
        failure=failure,
        death=death,
        fire=answer <= 48,
        hit=deal <= 48,
        kill=own_kill <= 48,
        safe_kill=(own_kill <= 48) & ~death,
        trade=trade,
    )
    return y


def assemble(z, d, raw, fall, age):
    q = readings(z, age)
    r = q["r"]
    u, i = np.where(q["live"])
    side = i // 5
    team = side[:, None] == np.arange(10)[None, :] // 5
    cur = q["x"][:, 0]
    past = q["x"][:, 1]

    def sight(x, j):
        return q["seen"][:, j] & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0)

    screens = sight(cur, 0)
    prior = sight(past, 1)
    look = screens[u, i].any(1)
    lag = prior[u, i].any(1)
    friend = q["live"][u] & team
    mates = friend & (i[:, None] != np.arange(10)[None, :])
    dist = norm(cur[u, :, :3] - cur[u, i, None, :3])
    dist[~mates] = np.inf
    peer = screens[u, dist.argmin(1)].any(1) & mates.any(1)
    shared = (screens[u, i] & ((screens[u] & mates[:, :, None]).any(1))).any(1)
    reciprocal = (screens[u, i] & screens[u, :, i]).any(1)
    # Horizontal camera sectors only for targets already on the estimated screen.
    viewer, subject = np.where(screens[u, i])
    delta = cur[u[viewer], subject, :2] - cur[u[viewer], i[viewer], :2]
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    error = abs(wrap(bearing - cur[u[viewer], i[viewer], 3]))
    centering = np.full(len(u), 999.0)
    np.minimum.at(centering, viewer, error)
    central = centering <= 5
    inner = centering <= 15
    assert not (inner & ~look).any()
    act = q["activity"][u, i]
    fired = act[:, 0] < 32
    hurt = act[:, 2] < 32
    busy = fired | hurt
    fresh = look & ~lag
    here = cur[u, i]
    old = past[u, i]
    speed = norm(here[:, :2] - old[:, :2]) * 4
    yaw = wrap(here[:, 3] - old[:, 3])
    own = friend.sum(1)
    other = q["live"][u].sum(1) - own
    gear = here[:, 7]
    hp = here[:, 5]
    turn = abs(yaw) > 10
    win = d.win.to_numpy()[r[u]] != side
    np.testing.assert_array_equal(win, q["win"][u] != side)
    t = dict(
        u=u,
        r=r[u],
        tick=q["tick"][u],
        i=i,
        side=side,
        win=win,
        look=look,
        old=lag,
        peer=peer,
        busy=busy,
        fresh=fresh,
        held=look & lag,
        lost=~look & lag,
        shared=shared,
        reciprocal=reciprocal,
        cold=~busy & (i != q["i"][u]) & (i != q["j"][u]),
        turned=turn,
        loss=fall[r[u], i] - q["tick"][u],
    )
    assert (t["loss"] > 0).all()
    y = labels(q, t, raw, fall, screens)
    truth = np.column_stack([y[k] for k in KEYS]).astype(float)
    codes = side + 2 * fired + 4 * hurt + 8 * (hp <= 40) + 16 * (gear >= 2500)
    bins = dict(
        base=codes,
        only=look.astype(int),
        look=codes + 32 * look,
        lag=codes + 32 * lag,
        peer=codes + 32 * peer,
        pair=codes + 32 * look + 64 * lag,
    )
    move = np.c_[
        side,
        q["sec"][u],
        own,
        other,
        fired,
        hurt,
        hp,
        gear,
        here[:, 6],
        here[:, 8],
        here[:, 9] > 0,
        here[:, 10] > 0,
        here[:, 14] > 0,
        speed,
        yaw.clip(-60, 60),
        abs(yaw).clip(0, 90),
        act[:, 0].clip(max=64),
        act[:, 2].clip(max=64),
        dist.min(1).clip(max=1800),
    ]
    t.update(central=central, inner=inner)
    actions = dict(
        move=move,
        view=np.c_[move, look],
        center=np.c_[move, look, central, inner],
        history=np.c_[move, look, lag, look & lag, look & busy, fresh & ~busy],
    )
    # Equal weight per round-side, regardless of the number of surviving teammates.
    team_index = u * 2 + side
    rows = np.arange(len(r) * 2)
    a = rows // 2
    who = rows % 2

    def total(v):
        return np.bincount(team_index, weights=v, minlength=len(rows))

    count = total(np.ones(len(i)))
    assert (count > 0).all()
    opponent = count[rows ^ 1]
    aggregate = np.c_[
        who,
        q["sec"][a],
        count,
        opponent,
        count - opponent,
        total(hp),
        total(gear),
        total(here[:, 6]),
        total(hp <= 40),
        total(gear >= 2500),
        total(here[:, 14] > 0),
        total(fired),
        total(hurt),
        total(turn),
        total(speed) / count,
        total(q["kit"][u, i, 0] > 0),
    ]
    team_x = dict(
        team=aggregate,
        contacts=np.c_[aggregate, total(look)],
        previous=np.c_[aggregate, total(lag)],
        sequence=np.c_[aggregate, total(look), total(lag), total(fresh), total(fresh & ~busy), total(look & busy)],
    )
    team_x["spectator"] = np.c_[team_x["contacts"], total(look)[rows ^ 1]]
    center = np.c_[total(central), total(inner)]
    team_x["focus"] = np.c_[team_x["contacts"], center]
    team_x["spectator_center"] = np.c_[team_x["spectator"], center, center[rows ^ 1]]
    team_y = (q["win"][a] != who).astype(float)[:, None]
    np.testing.assert_array_equal(win, team_y[team_index, 0])
    t.update(team_index=team_index)
    print(
        "age", age, "rounds", len(r), "active", len(i), "fresh", fresh.sum(), "failure", y["failure"].sum(), flush=True
    )
    return r, t, y, truth, bins, actions, team_x, team_y


def estimate(r, t, truth, bins, actions, team_x, team_y, group, cv, run_action):
    p = {k: np.full_like(truth, np.nan) for k in bins}
    if run_action:
        p.update({k: np.full_like(truth, np.nan) for k in actions})
    win = {k: np.full(len(team_y), np.nan) for k in team_x}
    for a, b in cv:
        left, right = a[group], b[group]
        tr, te = left[t["u"]], right[t["u"]]
        assert not (tr & te).any() and np.isnan(p["base"][te]).all()
        prior = truth[tr].mean(0)
        for k, code in bins.items():
            width = code.max() + 1
            n = np.bincount(code[tr], minlength=width)
            y = np.column_stack([np.bincount(code[tr], weights=target[tr], minlength=width) for target in truth.T])
            p[k][te] = ((y + 5 * prior) / (n[:, None] + 5))[code[te]]
        if run_action:
            for k, x in actions.items():
                v, z = scale(x, tr, te)
                p[k][te] = expit(z @ logits(v, truth[tr], steps=14))
        tr, te = np.repeat(left, 2), np.repeat(right, 2)
        assert len(tr) == len(r) * 2
        for k, x in team_x.items():
            v, z = scale(x, tr, te)
            win[k][te] = expit(z @ logits(v, team_y[tr], steps=22)).ravel()
    assert all(np.isfinite(v).all() for v in (*p.values(), *win.values()))
    return p, win


def masks(t):
    fresh = t["fresh"]
    quiet = ~t["busy"]
    return dict(
        all=t["r"] >= 0,
        quiet=quiet,
        busy=t["busy"],
        current=t["look"],
        fresh=fresh,
        held=t["held"],
        lost=t["lost"],
        none=~t["look"] & ~t["old"],
        quiet_fresh=quiet & fresh,
        busy_fresh=~quiet & fresh,
        quiet_held=quiet & t["held"],
        quiet_clear=quiet & ~t["look"] & ~t["old"],
        busy_held=~quiet & t["held"],
        cold=t["cold"],
        cold_fresh=t["cold"] & fresh,
        central=t["central"],
        edge=t["look"] & ~t["inner"],
        quiet_central=quiet & t["central"],
        quiet_edge=quiet & t["look"] & ~t["inner"],
        shared=t["shared"],
        solo=t["look"] & ~t["shared"],
        mutual=t["reciprocal"],
        oneway=t["look"] & ~t["reciprocal"],
        fresh_turn=fresh & t["turned"],
        fresh_still=fresh & ~t["turned"],
        t=(t["side"] == 0) & quiet,
        ct=(t["side"] == 1) & quiet,
    )


def scores(d, age, r, t, y, truth, p, win, team_y, split, rows):
    ci = bootstrap(d, np.repeat(r, 2))
    for model, ref in (
        ("contacts", "team"),
        ("sequence", "team"),
        ("previous", "team"),
        ("contacts", "previous"),
        ("sequence", "contacts"),
        ("spectator", "contacts"),
        ("spectator", "team"),
        ("focus", "contacts"),
        ("focus", "team"),
        ("spectator_center", "focus"),
        ("spectator_center", "team"),
    ):
        loss = (win[model] - team_y[:, 0]) ** 2
        base = (win[ref] - team_y[:, 0]) ** 2
        rows.append(
            dict(
                kind="team",
                age=age,
                split=split,
                scope="all",
                n=len(loss),
                rounds=len(r),
                model=model,
                ref=ref,
                target="win",
                score=loss.mean(),
                base=base.mean(),
                pred=win[model].mean(),
                observed=team_y.mean(),
                **ci(base - loss),
            )
        )
    if split == "strict":
        calls(d, age, t, y, p, win, rows)
    losses = {k: (v - truth) ** 2 for k, v in p.items()}
    print(age, split, {k: round(float(v[:, 0].mean()), 6) for k, v in losses.items()}, flush=True)
    for name, m in masks(t).items():
        if m.sum() < 1:
            continue
        meta = dict(age=age, split=split, scope=name, n=m.sum(), rounds=len(np.unique(t["r"][m])))
        ci = bootstrap(d, t["r"][m])
        if split == "strict":
            risk = win["team"][t["team_index"][m]]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: int(y[k][m].sum()) for k in KEYS},
                    win=t["win"][m].sum(),
                    reciprocal=t["reciprocal"][m].sum(),
                    shared=t["shared"][m].sum(),
                    killed_by_seen=t["seen_killer"][m].sum(),
                    pred=risk.mean(),
                    observed=t["win"][m].mean(),
                    **ci(t["win"][m] - risk),
                )
            )
        if name not in ("all", "quiet", "busy", "cold", "fresh", "quiet_fresh", "held", "busy_fresh", "t", "ct"):
            continue
        if split != "strict" and name not in ("all", "quiet"):
            continue
        for model, ref in (
            ("look", "base"),
            ("look", "lag"),
            ("look", "peer"),
            ("pair", "look"),
            ("only", "base"),
            ("only", "look"),
            ("view", "move"),
            ("center", "view"),
            ("center", "move"),
            ("history", "view"),
            ("view", "look"),
        ):
            if model not in p:
                continue
            if name not in ("all", "quiet", "busy", "cold") and model not in ("look", "view"):
                continue
            for j, key in enumerate(KEYS):
                if name not in ("all", "quiet") and key not in ("failure", "fire", "hit", "safe_kill"):
                    continue
                loss = losses[model][m, j]
                base = losses[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        model=model,
                        ref=ref,
                        target=key,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, j].mean(),
                        observed=truth[m, j].mean(),
                        **ci(base - loss),
                    )
                )


def calls(d, age, t, y, p, win, rows):
    r = t["r"]
    for scope, mask in dict(all=r >= 0, quiet=~t["busy"]).items():
        for model in ("look", "pair", "only", "view", "center"):
            if model not in p:
                continue
            q = p[model][:, 0]
            for cut in (0.05, 0.1, 0.15, 0.2, 0.3):
                idx = first(r, t["tick"], q, mask & (q >= cut))
                if not len(idx):
                    continue
                hit = idx[y["failure"][idx]]
                rows.append(
                    dict(
                        kind="call",
                        age=age,
                        split="strict",
                        scope=scope,
                        model=model,
                        target="failure",
                        cut=cut,
                        rounds=len(np.unique(r[mask])),
                        n=len(idx),
                        hits=len(hit),
                        miss=len(idx) - len(hit),
                        observed=len(hit) / len(idx),
                        pred=q[idx].mean(),
                        lead=np.median(t["loss"][hit]) / 64 if len(hit) else np.nan,
                        fresh=t["fresh"][idx].sum(),
                        held=t["held"][idx].sum(),
                        win=t["win"][idx].sum(),
                    )
                )
    if age != 64:
        return
    q = p["look"][:, 0]
    idx = first(r, t["tick"], q, ~t["busy"] & (q >= 0.1))
    for label, select in dict(hit=y["failure"], miss=~y["failure"], counter=y["safe_kill"]).items():
        sub = idx[t["fresh"][idx] & select[idx]]
        if not len(sub):
            continue
        a = sub[np.argmax(q[sub])]
        ex = d.iloc[r[a]]
        print(
            "example",
            label,
            ex.pair,
            ex["map"],
            ex["round"],
            int(t["tick"][a]),
            "CT" if t["side"][a] else "T",
            t["i"][a] % 5 + 1,
            {k: round(float(v[a, 0]), 4) for k, v in p.items()},
            "win forecast",
            round(float(win["team"][t["team_index"][a]]), 4),
            {
                k: int(t[k][a])
                for k in ("loss", "answer", "deal", "own_kill", "shared", "reciprocal", "seen_killer", "win")
            },
            {k: int(y[k][a]) for k in KEYS},
            flush=True,
        )


def early(z, d, raw, age, t, y, r, group, plan, rows):
    """Quarter-second earlier observer. Current membership is a spectator condition."""
    q = readings(z, age)
    use = ~t["old"]
    u = t["u"][use]
    i = t["i"][use]
    assert (q["x"][u, 1, i, 5] > 0).all()
    n = len(u)
    pos = q["x"][u, 1, i].astype(float)
    past = q["x"][u, 2, i].astype(float)
    mark = q["tick"][u] - 16
    a, e = window(raw, r[u], mark - 32, 32)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = mark[a] - tick
    own = i[a]

    def count(flag):
        return np.bincount(a[flag], minlength=n)

    fired = count((src == own) & (gun == 1) & (kind == 2))
    hurt = count((dst == own) & (kind == 0) & (hp > 0))
    busy = (fired + hurt) > 0
    valid = (src >= 0) & (src != own) & (((gun == 1) & (kind == 2)) | (kind == 3))
    a, lag, src, own, step = [v[valid] for v in (a, lag, src, own, kind == 3)]
    # Last two archived intervals ending at the early landmark, no later poses.
    left = np.where(lag <= 16, 1, 2)
    fraction = np.where(lag <= 16, lag / 16, (lag - 16) / 32)

    def location(who):
        start = q["x"][u[a], left, who, :3]
        end = q["x"][u[a], left + 1, who, :3]
        return start + (end - start) * fraction[:, None]

    delta = location(src) - location(own)
    in_range = norm(delta) <= np.where(step, 1100, 2000)
    band = (~step) * 4 + lag // 8
    friend = (src // 5 == own // 5) & in_range
    mask = np.zeros((n, 8), bool)
    mask[a[friend], band[friend]] = True
    vector = np.zeros((n, 8, 2))
    v = delta[:, :2] / norm(delta[:, :2]).clip(0.01)[:, None]
    np.add.at(vector, (a[in_range], band[in_range]), v[in_range])
    on = (norm(vector) > 1e-5) & ~mask
    az = np.rad2deg(np.arctan2(vector[:, :, 1], vector[:, :, 0]))
    angle = 30 * np.rint(wrap(az - pos[:, 3, None]) / 30)
    drift = pos[:, :2] - past[:, :2]
    speed = norm(drift)
    yaw = wrap(pos[:, 3] - past[:, 3])
    heading = np.rad2deg(np.arctan2(drift[:, 1], drift[:, 0]))
    movement = np.deg2rad(heading - pos[:, 3])
    live = q["x"][u, 1, :, 5] > 0
    own_team = i[:, None] // 5 == np.arange(10)[None, :] // 5
    teammate = live & own_team & (i[:, None] != np.arange(10)[None, :])
    distance = norm(q["x"][u, 1, :, :3] - pos[:, None, :3])
    distance[~teammate] = np.inf
    state = np.c_[
        i // 5,
        q["sec"][u] - 0.25,
        (live & own_team).sum(1),
        (live & ~own_team).sum(1),
        pos[:, 5:10],
        pos[:, 10] > 0,
        pos[:, 14] > 0,
        speed,
        abs(yaw),
        speed * np.cos(movement),
        speed * np.sin(movement),
        fired,
        hurt,
        distance.min(1).clip(max=1800),
    ]

    def bundle(alpha, lo):
        present = on[:, lo : lo + 4]
        az = alpha[:, lo : lo + 4]
        c = np.cos(np.deg2rad(az))
        return np.c_[
            present[:, :2].sum(1),
            present[:, 2:].sum(1),
            (present * np.exp(5 * (c - 1))).max(1),
            (present * np.cos(np.deg2rad(az + yaw[:, None]))).sum(1),
        ]

    step = bundle(angle, 0)
    shot = bundle(angle, 4)
    forms = dict(
        state=state,
        step=np.c_[state, step],
        gun=np.c_[state, shot],
        audio=np.c_[state, step, shot],
        counts=np.c_[state, step[:, :2], shot[:, :2]],
        rotated=np.c_[state, bundle(angle + 90, 0), bundle(angle + 90, 4)],
    )
    targets = ("screen", "fire", "hit", "death", "failure")
    truth = np.column_stack([t["look"][use]] + [y[k][use] for k in targets[1:]]).astype(float)
    for split, cv in plan.items():
        if split != "strict" and age != 64:
            continue
        p = {k: np.full_like(truth, np.nan) for k in forms}
        for a, b in cv:
            tr, te = a[group[u]], b[group[u]]
            assert not (tr & te).any()
            for k, x in forms.items():
                v, z = scale(x, tr, te)
                p[k][te] = expit(z @ logits(v, truth[tr], steps=14))
        assert all(np.isfinite(x).all() for x in p.values())
        print(
            "early",
            age,
            split,
            {k: round(float(((v[:, 0] - truth[:, 0]) ** 2).mean()), 6) for k, v in p.items()},
            flush=True,
        )
        for scope, m in dict(all=i >= 0, quiet=~busy, busy=busy).items():
            ci = bootstrap(d, r[u[m]])
            meta = dict(age=age, split=split, scope=scope, n=m.sum(), rounds=len(np.unique(r[u[m]])))
            for model, ref in (
                ("audio", "state"),
                ("step", "state"),
                ("gun", "state"),
                ("audio", "counts"),
                ("audio", "rotated"),
                ("audio", "gun"),
                ("audio", "step"),
            ):
                for j, key in enumerate(targets):
                    loss = (p[model][m, j] - truth[m, j]) ** 2
                    base = (p[ref][m, j] - truth[m, j]) ** 2
                    rows.append(
                        dict(
                            kind="early",
                            **meta,
                            model=model,
                            ref=ref,
                            target=key,
                            score=loss.mean(),
                            base=base.mean(),
                            pred=p[model][m, j].mean(),
                            observed=truth[m, j].mean(),
                            **ci(base - loss),
                        )
                    )


def main():
    d, _, _, raw, fall = load()
    z = bank_read()
    rows = []
    for age in (64, 128):
        r, t, y, truth, bins, actions, team_x, team_y = assemble(z, d, raw, fall, age)
        group, plan = folds(d, r)
        early(z, d, raw, age, t, y, r, group, plan, rows)
        for split, cv in plan.items():
            p, win = estimate(r, t, truth, bins, actions, team_x, team_y, group, cv, age == 64 or split == "strict")
            scores(d, age, r, t, y, truth, p, win, team_y, split, rows)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
