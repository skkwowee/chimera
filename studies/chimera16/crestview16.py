"""Personal exposure forecasts at preplant clocks. Offline development only.

Every living slot is a query. Own history uses stance, movement, held
item, HP and armor, releases, flash estimate and round clock. Static
map probes come from mapopen16 (hypothetical nav samples, independent
of opponents). View adds screen-level potential presence flags using
the sampled scope, nominal FOV, raycasts, smoke and flash estimates
from sightpast16. No unseen opponent state, enemy count, identity,
aim, distance, path or teammate measurements enter personal forecasts.

Listen appends a binary step proxy in each of the last two half-seconds.
For each other slot, compare the latest player_sound step in the bin
to its reported radius using interpolated listener positions. Aggregate
all sources including teammates with OR, discarding source coordinates,
identity, team and counts. No message means zero even for demos with
missing sounds. No demo-wide availability or future flags are inputs.
These are potential cues, not listener receipts. Nonself weapon_fire
is omitted because we have no validated audibility proxy for it.

Outcomes in ticks 1..128 after cutoff include the first positive enemy
firearm HP damage to self and separately any death before round end.
No future survival filter. Early endings without an event score zero.
Series intervals hold test predictions fixed. Ridge refits exclude
test teams, tournament and map. Positive Brier gain favors the named
model. Interval estimates are pointwise across exploratory tests.
Clock is an exploratory follow-up after observing poor calibration
at the first quiet pause per player-round. Phase adds clock bands
under 20, 20 to 39, and 40 to 59 seconds with state interactions.
Clock adds step features and their phase interactions. Clock_wrong
substitutes a teammate's step bits. Initial uses the earliest paired
team_quiet pause per side per round.

Quiet means no self gunfire or health loss in the last second and no
sampled enemy in own potential sight at 0, .5 and 1 s ago. Active adds
interactions of recent binary steps with concurrent motion and state.
After pairs steps at ages 32..63 ticks with movement over the next
half second. Early substitutes exposure from one second earlier. Wrong,
wrong_view, peer_after and wrong_action are deliberately invalid listener
controls using a cyclic live teammate's proxy where available. They
never enter personal scores. Conservative uses the preceding listener
pose instead of interpolation. Short uses 75% of the reported radius.
Alert numbers denote percentage thresholds. Keep the first qualifying
pause per player per round in each scope. Lead counts successes with
at least one second before damage or death. Median is in seconds.
Onset and earlier denote exposure only in newest or previous half-second.

Matched and delayed are retrospective comparisons within one team
at exactly the same clock. Each group has quiet players with and
without a step proxy. Average within each subgroup then weight all
eligible team clocks equally. Gain is their event-rate difference.
Delayed requires first event in ticks 64..128. Earlier events are
failures. Residual subtracts predicted difference from observed.
Team_quiet restricts to no step emission by any of the five teammates,
including a recently eliminated player. This restriction is evaluation
only. CT, T, stationary and moving add filters within team_quiet. Stable
requires no own step in the prior second, loaded gun-like item, no
reload or estimated residual flash. Stationary adds less than 25 units
of horizontal displacement in half a second to stable. Moving applies
the complementary motion test to stable. No result estimates a causal
effect or a player's ability to act on these estimates.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from prismcue16 import ridge
from rotateroute16 import bootstrap


def audit(d, pre, foot, fire):
    """Check that latest steps and discharge counts align to raw clocks."""
    start = np.zeros(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        times = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[ix] = times[d["round"].to_numpy()[ix] - 1, 0]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    row = pd.Series(np.arange(len(d))).groupby(seq).transform("min").to_numpy()[pre]
    tick = start[pre] + d.seconds.to_numpy(int)[pre] * 64
    raw = np.load(OUT / "popfire-local.npz")["events"]
    stride = 10_000_000
    assert raw[:, 1].max() < stride - 1000
    query = (10 * row[:, None] + np.arange(10) + 1) * stride + tick[:, None]
    for kind in (3, 2):
        ev = raw[(raw[:, 2] >= 0) & (raw[:, 5] == kind)]
        if kind == 2:
            ev = ev[ev[:, 4] == 1]
        stamp = np.unique((10 * ev[:, 0] + ev[:, 2] + 1) * stride + ev[:, 1])
        if kind == 2:
            stamp = np.sort((10 * ev[:, 0] + ev[:, 2] + 1) * stride + ev[:, 1])
        for age in range(4):
            now = query - 32 * age
            after = np.searchsorted(stamp, now, side="right")
            before = np.searchsorted(stamp, now - 32, side="right")
            if kind == 3:
                m = foot[pre, -1 - age]
                np.testing.assert_array_equal(m[..., 0], after - before)
                lag = now - stamp[after - 1]
                np.testing.assert_array_equal(m[..., 1], np.where(after > before, lag, 0))
            else:
                np.testing.assert_array_equal(fire[pre, -1 - age], after - before)


def anonymous(h, pre, foot):
    received = []
    conservative = []
    short = []
    for age in range(4):
        # Last sound bin ends exactly at last pose. Duration is 32 ticks.
        m = foot[pre, -1 - age]
        f = m[:, None, :, 1, None] / 32
        now = h[pre, -1 - age, :, None, :3]
        older = h[pre, -2 - age, :, None, :3]
        pos = now * (1 - f) + older * f
        near = np.linalg.norm(pos - m[:, None, :, 3:6], axis=-1) <= m[:, None, :, 2]
        heard = near & (m[:, None, :, 0] > 0) & ~np.eye(10, dtype=bool)
        received.append(heard.any(2))
        source = (m[:, None, :, 0] > 0) & ~np.eye(10, dtype=bool)
        earlier = np.linalg.norm(older - m[:, None, :, 3:6], axis=-1) <= m[:, None, :, 2]
        conservative.append((earlier & source).any(2))
        reduced = np.linalg.norm(pos - m[:, None, :, 3:6], axis=-1) <= 0.75 * m[:, None, :, 2]
        short.append((reduced & source).any(2))
    return [np.stack(v, axis=2) for v in (received, conservative, short)]


def features(d, h):
    from gapfresh16 import rotate

    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    live = h[pre, -1, :, 5] > 0
    s, i = np.where(live)
    r = pre[s]
    peer = rotate(live)[s, i]
    foot = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    audit(d, pre, foot, fire)
    sound, conservative, short = anonymous(h, pre, foot)
    past = np.load(OUT / "pastview-local.npz")
    flash = past["flash"][r, -3:, i]
    # Collapse immediately, retaining no opponent IDs or exact counts.
    enemy = (np.arange(10) // 5)[:, None] != (np.arange(10) // 5)
    view = (past["possible"][pre, -5:] & enemy).any(-1).transpose(0, 2, 1)[..., ::-1]
    mine = h[r, -5:, i]
    assert (mine[:, :, 5] > 0).all()
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -3:, i]
    item, ammo, reload = ready[:, -1].T
    hp = mine[:, :, 5]
    loss = hp[:, -3:-1] - hp[:, -1, None]
    hit = loss[:, 0] > 0
    elapsed = d.seconds.to_numpy()[r] / 100
    shots = fire[r, -4:, i]
    fired = shots[:, -2:].any(1)
    personal = np.c_[
        np.ones(len(i)),
        i >= 5,
        elapsed,
        elapsed**2,
        hp[:, -1] / 100,
        mine[:, -1, 6] / 100,
        loss / 100,
        loss > 0,
        shots.clip(max=5) / 5,
        shots > 0,
        fired & hit,
        hp[:, -1] < 40,
    ]
    motion = np.diff(mine[:, :, :2], axis=1) / 125
    speed = np.linalg.norm(motion, axis=2).clip(max=1.1)
    yaw = np.deg2rad(mine[:, -1, 3])
    fwd = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    along = (fwd * motion[:, -1]).sum(1)
    across = np.abs(fwd[:, 0] * motion[:, -1, 1] - fwd[:, 1] * motion[:, -1, 0])
    turn = abs((np.diff(mine[:, :, 3], axis=1) + 180) % 360 - 180) / 90
    slow = speed[:, -1] < 0.2
    own_steps = foot[r, -4:, i, 0] > 0
    moving = np.c_[
        own_steps,
        speed,
        turn,
        along,
        abs(along),
        across,
        slow,
        speed[:, -1] - speed[:, -2],
        mine[:, -2:, 11],
        abs(mine[:, -1, 4]) / 45,
        slow * fired,
        hit * slow,
    ]
    weapon = (item >= 4) & (ammo > 0) & (reload == 0)
    blind = flash[:, -1] > 0
    utility = np.c_[
        np.eye(6)[item],
        weapon,
        reload > 0,
        ammo.clip(0, 30) / 30,
        (ready[:, -2, 0] != item),
        flash.clip(0, 2) / 2,
        flash > 0,
        blind * fired,
        blind * slow,
        weapon * slow,
    ]
    with np.load(OUT / "mapopen-local.npz") as z:
        np.testing.assert_array_equal((z["r"], z["j"]), np.where(h[:, -1, :, 5] > 0))
        probe = z["x"][~h[z["r"], -1, :, 13].any(1)].astype(float)
        np.testing.assert_array_equal(z["r"][~h[z["r"], -1, :, 13].any(1)], r)
    here = probe[:, 1:4] / [20, 20, 6]

    def project(j):
        plus = probe[:, j : j + 6] / [10, 10, 3, 10, 10, 3]
        opening = plus[:, 0] > 0
        return np.c_[plus, opening, plus[:, 3] > 0, opening * weapon, opening * fired, opening * (along < 0)]

    def screen(b):
        current, earlier = b[:, :2].T
        return np.c_[
            b,
            current & earlier,
            ~current & earlier,
            current * fired,
            current * hit,
            current * along,
            current * across,
            current * weapon,
            current * slow,
            current * turn[:, -1],
            current * (i >= 5),
        ]

    def ears(a):
        v = view[s, i, 0]
        return np.c_[
            a,
            a[:, 0] & a[:, 1],
            a[:, 0] & ~a[:, 1],
            a[:, 0] * fired,
            a[:, 0] * hit,
            a[:, 0] * slow,
            a[:, 0] * v,
            a[:, 0] * blind,
            a[:, 0] * here[:, 0],
            a[:, 0] * (i >= 5),
        ]

    own = view[s, i]
    cue = sound[s, i]

    def reaction(a):
        return np.c_[
            a[:, 0] * along,
            a[:, 0] * across,
            a[:, 0] * turn[:, -1],
            a[:, 0] * (speed[:, -1] - speed[:, -2]),
            a[:, 0] * own_steps[:, -1],
            a[:, 0] * probe[:, 5].clip(max=10) / 10,
            a[:, 0] * weapon,
            a[:, 0] * elapsed,
            (a[:, 0] & ~a[:, 1]) * slow,
        ]

    def after(a, index):
        drift = speed[:, index] - speed[:, index - 1]
        return (
            a[:, None]
            * np.c_[
                speed[:, index],
                turn[:, index],
                drift,
                abs(drift),
                speed[:, index] < 0.2,
                mine[:, index, 11],
                own_steps[:, index],
                mine[:, index, 5] / 100,
            ]
        )

    # Exploratory follow-up to poor opening calibration. Permit quiet
    # player movement, weapon and cue risks to vary by round phase.
    phase = np.digitize(d.seconds.to_numpy()[r], [20, 40, 60])
    first = np.eye(4)[phase, :3]
    quiet = ~(hit | fired | own[:, :3].any(1))

    def phase_terms(a):
        return (first[:, :, None] * a[:, None, :] * quiet[:, None, None]).reshape(len(i), -1)

    def clock_steps(a):
        return phase_terms(np.c_[a, a[:, 0] & a[:, 1], a[:, 0] * weapon, a[:, 0] * own_steps[:, -1]])

    blocks = dict(
        phase=phase_terms(
            np.c_[np.ones(len(i)), i >= 5, speed[:, -1], slow, own_steps[:, -1], weapon, blind, probe[:, 5] > 0]
        ),
        clock_steps=clock_steps(cue[:, :2]),
        clock_wrong=clock_steps(sound[s, peer, :2]),
        conservative=ears(conservative[s, i, :2]),
        short=ears(short[s, i, :2]),
        personal=personal,
        moving=moving,
        kit=utility,
        here=here,
        forward=project(5),
        back=project(12),
        seen=screen(own),
        peer=screen(view[s, peer]),
        steps=ears(cue[:, :2]),
        old=ears(cue[:, 2:]),
        other=ears(sound[s, peer, :2]),
        response=reaction(cue[:, :2]),
        fake=reaction(sound[s, peer, :2]),
        after=after(cue[:, 1], -1),
        before=after(cue[:, 1], -3),
        peer_after=after(sound[s, peer, 1], -1),
    )
    ids = {}
    start = 0
    for k, a in blocks.items():
        ids[k] = np.arange(start, start + a.shape[1])
        start += a.shape[1]
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()

    def cols(*keys):
        return np.concatenate([ids[k] for k in keys])

    base = ("personal", "moving", "kit")
    plus = (*base, "here", "forward")
    forms = dict(
        phase=cols(*plus, "seen", "phase"),
        clock=cols(*plus, "seen", "phase", "steps", "clock_steps"),
        clock_wrong=cols(*plus, "seen", "phase", "other", "clock_wrong"),
        conservative=cols(*plus, "seen", "conservative"),
        short=cols(*plus, "seen", "short"),
        personal=cols("personal"),
        moving=cols("personal", "moving"),
        kit=cols(*base),
        static=cols(*base, "here"),
        map=cols(*plus),
        reverse=cols(*base, "here", "back"),
        view=cols(*plus, "seen"),
        early=cols(*plus, "seen", "old"),
        wrong=cols(*plus, "seen", "other"),
        listen=cols(*plus, "seen", "steps"),
        wrong_view=cols(*plus, "peer"),
        active=cols(*plus, "seen", "steps", "response"),
        wrong_action=cols(*plus, "seen", "steps", "fake"),
        after=cols(*plus, "seen", "steps", "response", "after"),
        before=cols(*plus, "seen", "steps", "response", "before"),
        peer_after=cols(*plus, "seen", "steps", "response", "peer_after"),
    )
    t = dict(
        r=r,
        i=i,
        seen=own[:, 0],
        recent=own[:, :3].any(1),
        hit=hit,
        fired=fired,
        step=cue[:, :2].any(1),
        own_steps=own_steps[:, -2:].any(1),
        new=cue[:, 0] & ~cue[:, 1],
        old=cue[:, 1] & ~cue[:, 0],
        other=peer != i,
        blind=blind,
        weapon=weapon,
        open=probe[:, 5] > 0,
        slow=slow,
    )
    return t, x, forms


def targets(t):
    r, i = t["r"], t["i"]
    damage = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, i, 0]
    fatal = np.load(OUT / "outcomes-local.npz")["when"][r, i]
    return dict(hurt=damage, death=fatal)


def team_contrast(d, t, outcome, lag, pred):
    """Evaluation only. Match observations in the same replay, team and pause."""
    r = t["r"]
    slot = t["i"]
    quiet = ~(t["hit"] | t["fired"] | t["recent"])
    y = (lag > 0) & (lag <= 128)
    late = y & (lag >= 64)
    side = 2 * r + slot // 5
    m = 2 * len(d)
    # Only retrospective. Was the entire team step-silent, even including
    # players who just died? No source ID is fed into personal forecasts.
    events = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0]
    no_team = ~events.reshape(len(d), 2, 2, 5).any(axis=(1, 3)).ravel()[side]
    assert not (no_team & t["own_steps"]).any()
    stable = ~t["own_steps"] & ~t["blind"] & t["weapon"]
    air = t["step"]
    rows = []
    levels = dict(
        all=quiet,
        stable=quiet & stable,
        team_quiet=quiet & no_team,
        initial=quiet & no_team,
        team_active=quiet & ~no_team,
        CT=quiet & no_team & (slot >= 5),
        T=quiet & no_team & (slot < 5),
        stationary=quiet & no_team & stable & t["slow"],
        moving=quiet & no_team & stable & ~t["slow"],
    )
    for label, keep in levels.items():
        left = keep & air
        right = keep & ~air
        g = np.bincount(side[left], minlength=m)
        f = np.bincount(side[right], minlength=m)
        have = np.flatnonzero((g > 0) & (f > 0))
        if label == "initial":
            group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[have // 2] * 2 + have % 2
            by_time = np.argsort(d.seconds.to_numpy()[have // 2], kind="stable")
            have = have[by_time[np.unique(group[by_time], return_index=True)[1]]]
        if len(have) < 50:
            continue

        def avg(val, mask, counts, have=have):
            return np.bincount(side[mask], val[mask], minlength=m)[have] / counts[have]

        def diff(val, left=left, right=right, g=g, f=f, avg=avg):
            return avg(val, left, g) - avg(val, right, f)

        compare = bootstrap(d, have // 2)
        for key, v in (("matched", y), ("delayed", late)):
            rows.append(
                dict(
                    target=outcome,
                    scope=label,
                    task=key,
                    model="observed",
                    ref="other",
                    n=len(have),
                    rate=avg(v, left, g).mean(),
                    other_rate=avg(v, right, f).mean(),
                    **compare(diff(v)),
                )
            )
        for model in ("view", "listen", "active", "clock"):
            p = pred[model]
            rows.append(
                dict(
                    target=outcome,
                    scope=label,
                    task="residual",
                    model=model,
                    n=len(have),
                    rate=diff(y).mean(),
                    estimate=diff(p).mean(),
                    **compare(diff(y - p)),
                )
            )
    return rows


def evaluate(d, t, outcome, lag, pred):
    r = t["r"]
    i = t["i"]
    y = (lag > 0) & (lag <= 128)
    q = np.arange(len(r))
    quiet = ~(t["hit"] | t["fired"] | t["recent"])
    masks = dict(
        all=r >= 0,
        quiet=quiet,
        current=t["seen"],
        no_current=~t["seen"],
        stepping=quiet & t["own_steps"],
        silent_self=quiet & ~t["own_steps"],
        peer=quiet & t["other"],
        exposed=quiet & t["open"],
        clear=quiet & ~t["blind"],
        T=quiet & (i < 5),
        CT=quiet & (i >= 5),
    )
    tests = [
        ("clock", "phase"),
        ("clock", "clock_wrong"),
        ("clock", "listen"),
        ("moving", "personal"),
        ("kit", "moving"),
        ("map", "kit"),
        ("map", "static"),
        ("map", "reverse"),
        ("view", "map"),
        ("view", "wrong_view"),
        ("listen", "view"),
        ("listen", "early"),
        ("listen", "wrong"),
        ("conservative", "view"),
        ("short", "view"),
        ("listen", "conservative"),
        ("listen", "short"),
        ("active", "listen"),
        ("active", "wrong_action"),
        ("after", "active"),
        ("after", "before"),
        ("after", "peer_after"),
    ]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    unit = seq * 10 + i
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")

    def first(mask):
        take = order[mask[order]]
        ix = take[np.unique(unit[take], return_index=True)[1]]
        return np.isin(q, ix)

    masks["first"] = first(quiet)
    rows = []
    for label, m in masks.items():
        compare = bootstrap(d, r[m])
        for name, ref in tests:
            if label not in ("all", "quiet", "first") and not (name == "listen" and ref in ("view", "wrong", "early")):
                continue
            p = pred[name][m]
            v = (p - y[m]) ** 2
            u = (pred[ref][m] - y[m]) ** 2
            rows.append(
                dict(
                    target=outcome,
                    scope=label,
                    task="brier",
                    model=name,
                    ref=ref,
                    n=m.sum(),
                    events=y[m].sum(),
                    rate=y[m].mean(),
                    estimate=p.mean(),
                    base=u.mean(),
                    brier=v.mean(),
                    **compare(u - v),
                )
            )

    def counts(label, m, model, task, nmax):
        n = m.sum()
        if not n:
            return
        right = m & y
        lead = right & (lag >= 64)
        rows.append(
            dict(
                target=outcome,
                scope=label,
                model=model,
                task=task,
                n=n,
                events=right.sum(),
                rate=right.sum() / n,
                false=n - right.sum(),
                median=np.median(lag[right]) / 64 if right.any() else np.nan,
                lead=lead.sum(),
                series=d.series.iloc[r[m]].nunique(),
                units=len(np.unique(unit[m])),
                eligible=nmax,
                estimate=pred[model][m].mean(),
            )
        )

    for name, mask in [("all", q >= 0), ("quiet", quiet)]:
        for model in ("view", "listen", "active", "clock"):
            for threshold in (0.1, 0.2, 0.4) if name == "all" else (0.05, 0.1, 0.2):
                calls = first(mask & (pred[model] >= threshold))
                counts(name, calls, model, "alert" + str(int(100 * threshold)), len(np.unique(unit[mask])))
    for split, m in dict(
        quiet=quiet,
        opening=quiet & t["open"],
        closed=quiet & ~t["open"],
        slow=quiet & t["slow"],
        fast=quiet & ~t["slow"],
        still=quiet & t["slow"] & ~t["own_steps"] & ~t["blind"],
        flash=quiet & t["blind"],
        ready=quiet & t["weapon"] & ~t["blind"],
        not_ready=quiet & ~t["weapon"] & ~t["blind"],
    ).items():
        for key, a in dict(none=~t["step"], steps=t["step"], onset=t["new"], earlier=t["old"]).items():
            counts(split, m & a, "listen", key, m.sum())
    return rows + team_contrast(d, t, outcome, lag, pred)


def main():
    d, h = development()[:2]
    t, x, forms = features(d, h)
    rows = []
    scores = {}
    for task, lag in targets(t).items():
        y = (lag > 0) & (lag <= 128)
        pred = ridge(d, t["r"], x, y, forms)
        rows.extend(evaluate(d, t, task, lag, pred))
        scores.update({task + "_" + key: v for key, v in pred.items() if key in ("view", "listen", "active", "clock")})
        print(task, len(t["r"]), y.sum(), flush=True)
    np.savez_compressed(OUT / "crestview-local.npz", **scores, **t)
    pd.DataFrame(rows).to_csv(OUT / "crestview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
