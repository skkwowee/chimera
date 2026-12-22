"""Lavender. Before a contested tap, can we see a peek developing?

Development only, same full-tick archive as Kalmia. Each live defusing
flag rising edge with at least one T alive counts, including retries.
The observation clock for a start is 16 ticks before its first flag.
Which CT will start is unknown. Use the closest live CT and closest live
T to C4, both chosen at the observation clock. Forecasts on starts are
conditional on a future start, not alerts. Separately assess honest
16-tick risk clocks with a live CT within 135, a live T and no active
defuse. These too include all attempts, short rounds and no-tap outcomes.
Ends is any flag ending in <=64 ticks. It need not be forced or caused
by a gun. A joint positive on regular clocks requires a start in the
following 16 ticks and that first attempt ending within one second.
Confirming a start uses the observed flag, not an audio event.

The target of a peek is a fixed point 45 units above C4. Test actual
horizontal movement towards an opening estimated before the flag. Roll
16 travel directions in clipped 31.25-unit steps, up to 250 units, with
head and torso collision probes. A route is the shortest observed step
opening a ray, breaking ties by alignment toward C4. Smoke is estimated
from centers existing by observation time and held fixed, no flash data.
Rays cannot confirm vision or a legal path. An additional evolving label lets actual subsequent smoke events
modify the geometry outcome only. For survival truncation
freeze movement at the last live pose and allow no later shots or rays.

Primary reaction test on hidden, probe-reachable nearest Ts. Compare
signed travel along that route in ticks +16..64 against a paired non-tap
minus the same contrast over -64..-16. Select non-taps with no active
flag in -64..+64, another round of the same series. Use a control round
at most once. Match using only prefix variables. Bootstrap whole series
with observed matching held fixed. Other subsets and metrics exploratory.
Calls about reactions are retrospective associations. CT proximity,
positional urgency and audio can differ even after matching.

Prediction uses ridge logistic, strict folds excluding both opponents,
event and map. Series intervals keep predictions fixed. Refit allows the
same map, and geometry controls ignore smoke or use a 0.5 s older pose.
Each split trains only on development folds apart from test rows.
Regular risk clocks start 2 s after plant. The pseudo-onset is +16
ticks from each clock. Swing means the T has a ray in ticks +17..80.
Fresh requires that the ray was absent through +16 inclusive. Evolving
updates smoke only in this label. Open_fire requires a ray, emitted
gunfire and horizontal aim within 15 degrees at the same tick. Wall
is a smoke-blind version of Swing. Named and Hurt measure actual first
firearm HP from the selected T to the selected CT and to any CT in
ticks +1..80. Damage uses +17..80 against the eventual defuser.
No predicted cue means actual intent or awareness.

Grid suffix transfers a regular fit to conditional clocks. Off excludes
training windows with a contested start over the first 16 ticks. Joint
multiplies the fitted chance of a contested start by the conditional
chance of a short hold. Alerts use first threshold crossing per plant
on regular clocks, or each case at conditional starts. Second counts
successful calls with at least one second to the measured event. Swing
can include a currently open line. Use Fresh for early warning.

Balanced additionally matches through the last tick before onset, only
for the reaction audit. Map replaces same-series matching by same map
and resamples all contributing series jointly, keeping matched pairs
fixed. First in paired tables excludes a recent tap or earlier sight
but may include a later retry. First in conditional tables is the first
live flag of the round. Gap-free poses use one-tick forward fill where
isolated missing ticks occur. When no probe opens, signed displacement
along the route is zero by definition.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from exactbridge16 import partners
from fuseclock16 import rounds
from history16 import OUT, development
from quincecue16 import odds
from scipy.optimize import linear_sum_assignment
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

OFF = np.arange(-96, 65)
CUT = 80
TAP = 96


def sample(d):
    with np.load(OUT / "fusekit-local.npz") as f:
        clocks = dict(zip(f["r"], f["clock"], strict=True))
    with np.load(OUT / "fusecover-events-local.npz") as f:
        log = f["events"]
    rows = []
    for r, plant, bomb, x, e in rounds(d):
        gaps = np.flatnonzero((x == 0).all((1, 2)))
        assert (gaps > 0).all() and (np.diff(gaps) > 1).all()
        x[gaps] = x[gaps - 1]
        live = x[:, :, 0] > 0
        flag = live[:, 5:] & (x[:, 5:, 1] > 0)
        any_flag = flag.any(1)
        assert flag.sum(1).max() <= 1
        t0, ct = np.where(flag & ~np.vstack([np.zeros(5, bool), flag[:-1]]))
        ct += 5
        starts = {t: j for t, j in zip(t0, ct, strict=True) if live[t, :5].any()}
        durations = {t: int(flag[t:, j - 5].cumprod().sum()) for t, j in starts.items()}
        near = np.where(live, np.linalg.norm(x[:, :, 2:5] - bomb, axis=-1), np.inf)
        grid = np.arange(128, len(x), 16)
        grid = grid[(near[grid, 5:].min(1) <= 135) & live[grid, :5].any(1) & ~any_flag[grid]]
        if not len(grid) and not starts:
            continue
        at, src, dst, gun, kind = log[log[:, 0] == r, 1:].T
        damage = (kind == 0) & (src >= 0) & (src < 5) & (dst >= 5) & (gun == 1)
        for real, h in [(True, t - 16) for t in starts] + [(False, a) for a in grid]:
            t = h + 16
            i = near[h, :5].argmin()
            j = 5 + near[h, 5:].argmin()
            assert h >= 80 and live[h, i] and live[h, j]
            step = e[h - 31 : h + 1, :, 6].any(0)
            fire = e[h - 63 : h + 1, :, 4].any(0)
            prev = t0[t0 <= h]
            idx = t if real else next((a for a in starts if h < a <= t), None)
            onset = idx is not None
            hold = durations[idx] if onset else 999
            owner = starts[idx] if onset else -1
            released = bool(
                onset
                and hold <= 64
                and idx + hold < len(x)
                and live[idx + hold, owner]
                and not e[idx : idx + hold + 1, owner, 2].any()
            )
            zero = t + OFF
            clock = zero.clip(max=len(x) - 1)
            alive = live[clock, i] & (zero < len(x))
            assert alive[: CUT + 1].all()
            trajectory = x[clock, i].copy()
            trajectory[~alive] = trajectory[alive][-1]
            t_fire = e[clock, i, 4] & alive
            elapsed = at - t
            # Observed T damage to the CT selected at the prefix, not
            # necessarily the player who later starts defusing.
            named = damage & (src == i) & (dst == j) & (at > h) & (at <= h + 80)
            all_hurt = damage & (src == i) & (at > h) & (at <= h + 80)
            incoming = damage & (elapsed > 0) & (elapsed <= 64) & (dst == owner)
            dt = elapsed[incoming].min(initial=999)
            chosen = elapsed[incoming & (src == i)].min(initial=999)
            sham = not real and t < len(x) and live[t, i] and live[t, 5:].any() and not any_flag[t - 64 : t + 65].any()
            gap = t - np.flatnonzero(any_flag[:t]).max(initial=-999)
            rows.append(
                dict(
                    r=r,
                    plant=plant,
                    bomb=bomb,
                    t=t,
                    tick=plant + t,
                    time=clocks[r] + h / 64,
                    i=i,
                    j=j,
                    owner=owner,
                    nt=live[h, :5].sum(),
                    nc=live[h, 5:].sum(),
                    ct=near[h, j],
                    tt=near[h, i],
                    cd=near[h - 32, j] - near[h, j],
                    td=near[h - 32, i] - near[h, i],
                    hp=x[h, i, 0],
                    chp=x[h, j, 0],
                    prior=len(prev),
                    last=min(h - prev[-1], 320) if len(prev) else 320,
                    olddefuse=any_flag[h],
                    shot=fire.any(),
                    selfshot=fire[i],
                    step=step[j],
                    tstep=step[i],
                    contact=np.linalg.norm(x[h, i, 2:5] - x[h, j, 2:5]),
                    trajectory=trajectory,
                    alive=alive,
                    fire=t_fire,
                    real=real,
                    sham=sham,
                    gap=gap,
                    first=not np.any(t0 < t),
                    delay=idx - h if onset else 999,
                    onset=onset,
                    ends=hold <= 64,
                    released=released,
                    hold=hold,
                    hit=dt,
                    chosen=chosen,
                    named=(at[named] - h).min(initial=999),
                    all_hurt=(at[all_hurt] - h).min(initial=999),
                    win=int(d.win.iloc[r]),
                    before=gap > 64,
                )
            )
    z = {k: np.stack([item[k] for item in rows]) for k in rows[0]}
    real = z["real"]
    assert real.sum() == 140 and len(np.unique(z["r"][real])) == 103
    assert z["first"][real].sum() == 103
    assert np.array_equal(z["ends"], z["released"])
    assert (~real).sum() == 1504 and z["onset"][~real].sum() == 138
    assert np.all(z["delay"][z["onset"]] <= 16)
    print(
        "starts",
        real.sum(),
        "regular",
        (~real).sum(),
        "eligible starts",
        z["onset"][~real].sum(),
        "repeats",
        (~z["first"][real]).sum(),
        "controls",
        z["sham"].sum(),
        flush=True,
    )
    return z


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-6)


def geom(d, z):
    n = len(z["r"])
    frame = d.iloc[z["r"]].reset_index(drop=True)
    bank = [clouds(frame.assign(seconds=z["time"] - lag)) for lag in [0, 0.5]]
    # axes, room scores and distance for each sampled future opening
    theta = np.arange(16) * np.pi / 8
    paths = np.c_[np.cos(theta), np.sin(theta), np.zeros(16)]
    travel = np.zeros((n, 16, 3))
    still = np.zeros((n, 3), bool)
    lines = np.zeros((n, len(OFF)), bool)
    solid = lines.copy()
    for name, k in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = z["trajectory"][k]
        target = z["bomb"] + [0, 0, 45]
        eye = x[:, :, 2:5].copy()
        eye[:, :, 2] += 64 - 18 * x[:, :, 7]
        body = x[:, :, 2:5].copy()
        body[:, :, 2] += 45 - 14 * x[:, :, 7]

        def ray(a, idx, age=0, scene=scene, target=target):
            dest = target[idx]
            wall = clear(scene, a, dest)
            return wall & ~obscured(bank[age], idx, a, dest), wall

        r, t = np.where(z["alive"][k])
        lines[k[r], t], solid[k[r], t] = ray(eye[r, t], k[r])
        for age, m in enumerate((CUT, CUT - 32)):
            clean, raw = ray(eye[:, m], k, age)
            still[k, age] = clean
            if age == 0:
                still[k, 2] = raw
            r, j = np.indices((len(k), 16))
            r = r.ravel()
            j = j.ravel()
            dto = 31.25 * paths[j]
            for step in range(1, 9):
                if len(r) == 0:
                    break
                a = eye[r, m] + dto * (step - 1)
                b = body[r, m] + dto * (step - 1)
                valid = clear(scene, a, a + dto) & clear(scene, b, b + dto)
                r, j, dto = r[valid], j[valid], dto[valid]
                if len(r) == 0:
                    break
                clean, raw = ray(eye[r, m] + dto * step, k[r], age)
                for col, vis in [(age, clean)] + ([(2, raw)] if age == 0 else []):
                    use = vis & (travel[k[r], j, col] == 0)
                    travel[k[r[use]], j[use], col] = step
        del mesh, scene, tri
    assert np.array_equal(lines[:, CUT], still[:, 0])
    # Sensitivity label only: replay the actual smoke center schedule
    # instead of using the same fixed snapshot in the target as inputs.
    updated = lines.copy()
    r, t = np.where(solid & (OFF[None, :] > -16))
    events = frame.iloc[r][["series", "demo", "round"]].reset_index(drop=True)
    cloud = clouds(events.assign(seconds=z["time"][r] + (OFF[t] + 16) / 64))
    pose = z["trajectory"][r, t]
    eye = pose[:, 2:5].copy()
    eye[:, 2] += 64 - 18 * pose[:, 7]
    updated[r, t] = ~obscured(cloud, np.arange(len(r)), eye, z["bomb"][r] + [0, 0, 45])
    return lines, still, travel, paths[:, :2], updated, solid


def route(z, g, col):
    _, still, travel, paths, _, _ = g
    x = z["trajectory"]
    pos = CUT - 32 if col == 1 else CUT
    a = x[:, pos, 2:4]
    toward = unit(z["bomb"][:, :2] - a)
    moving = a - x[:, pos - 16, 2:4]
    step = travel[:, :, col]
    mask = step > 0
    costs = np.where(mask, step, 99) - 0.25 * (toward @ paths.T)
    chosen = np.argmin(costs, axis=1)
    axis = paths[chosen]
    can = mask.any(1) & ~still[:, col]
    axis = axis * can[:, None]
    theta = np.deg2rad(x[:, pos, 5])
    aim = np.c_[np.cos(theta), np.sin(theta)]
    bank = np.c_[
        still[:, col],
        can,
        mask.mean(1),
        np.where(mask, 9 - step, 0).max(1),
        (moving * axis).sum(1),
        (aim * axis).sum(1),
        (toward * axis).sum(1),
    ]
    return axis, bank


def measurements(z, g):
    x = z["trajectory"]
    xy = x[:, :, 2:4]
    a = xy[:, CUT]
    angle = np.deg2rad(x[:, :, 5])
    heading = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    toward = unit(z["bomb"][:, None, :2] - xy)
    error = np.degrees(np.arccos((heading * toward).sum(2).clip(-1, 1)))
    axis, now = route(z, g, 0)
    stale, old = route(z, g, 1)
    _, raw = route(z, g, 2)
    radial = toward[:, CUT]
    normal = np.c_[-axis[:, 1], axis[:, 0]]
    lateral = unit(axis - radial * (axis * radial).sum(1, keepdims=True))
    drift = a - xy[:, CUT - 16]

    def project(a, b, vec=axis):
        return ((xy[:, TAP + b] - xy[:, TAP + a]) * vec).sum(1)

    vis = g[0]
    close = vis[:, TAP + 1 :].any(1)
    firing = z["fire"]
    open_tick = np.where((OFF > 0) & vis, OFF, 999).min(1)
    targets = (error <= 15) & firing
    frame = dict(
        tail=project(-16, -1),
        tail_speed=np.linalg.norm(xy[:, TAP - 1] - a, axis=1),
        tail_ct=project(-16, -1, radial),
        tail_light=vis[:, CUT:TAP].any(1),
        time=z["t"] / 64,
        tt=z["tt"],
        ct=z["ct"],
        nt=z["nt"],
        nc=z["nc"],
        cd=z["cd"],
        td=z["td"],
        step=z["step"],
        prior=z["prior"] > 0,
        gun=z["shot"],
        speed=np.linalg.norm(drift, axis=1),
        yaw=error[:, CUT],
        closing=project(-32, -16),
        reachable=now[:, 1] > 0,
        clear=now[:, 0] > 0,
        openstep=now[:, 3],
        bend=now[:, 6],
        width=now[:, 2],
        prior_ray=vis[:, CUT - 48 : CUT + 1].any(1),
    )
    base = np.column_stack(
        [z[k] for k in ("t", "nt", "nc", "ct", "tt", "hp", "chp", "last", "prior", "olddefuse", "contact")]
    )
    cues = np.c_[base, z["cd"], z["td"], frame["speed"], frame["yaw"], z["shot"], z["step"], z["selfshot"], z["tstep"]]
    fixed = np.c_[cues, frame["clear"], frame["prior_ray"]]
    fields = dict(
        direct=base,
        cues=cues,
        static=fixed,
        fan=np.c_[fixed, now[:, 1:]],
        old=np.c_[fixed, old[:, 1:]],
        clear=np.c_[fixed, raw[:, 1:]],
    )
    changes = {}
    for label, lo, hi, pre in [
        ("early", 0, 16, -32),
        ("mid", 16, 32, -48),
        ("last", 32, 64, -64),
        ("late", 16, 64, -64),
        ("quarter", 0, 8, -24),
        ("lead", -16, 0, -32),
    ]:
        changes[label] = (project(lo, hi), project(pre, pre + hi - lo))
    for label, vec in (("stale", stale), ("normal", normal), ("toward", radial), ("lateral", lateral)):
        changes[label] = project(16, 64, vec), project(-64, -16, vec)

    def measure(lo, hi):
        v = xy[:, TAP + hi] - xy[:, TAP + lo]
        u = slice(TAP + lo + 1, TAP + hi + 1)
        return dict(
            launch=project(lo, hi) > 35,
            reverse=project(lo, hi) < -35,
            travel=np.linalg.norm(v, axis=1),
            signed=np.clip(project(lo, hi), -80, 80),
            aim=error[:, TAP + lo] - error[:, TAP + hi],
            shot=firing[:, u].any(1),
            angle_shot=targets[:, u].any(1),
            light=vis[:, u].any(1),
            stable=(vis[:, u] & (error[:, u] <= 15)).sum(1) >= 4,
            crossed=(vis[:, u] & (error[:, u] <= 15)).any(1),
        )

    after, before = measure(16, 64), measure(-64, -16)
    for k in after:
        changes[k] = after[k], before[k]
    target = dict(
        ends=z["ends"],
        onset=z["onset"],
        swing=close,
        motion=changes["launch"][0],
        fire=firing[:, TAP + 1 :].any(1),
        open_fire=(targets[:, TAP + 1 :] & vis[:, TAP + 1 :]).any(1),
        damage=z["hit"] < 999,
    )
    # Regular clocks: new exposure or a directed live response. Sight
    # here is a fixed target proxy. The named HP label uses actual
    # firearm damage and never requires a ray or a particular yaw.
    target.update(
        named=z["named"] < 999,
        hurt=z["all_hurt"] < 999,
        wall=g[-1][:, TAP + 1 :].any(1),
        evolving=g[-2][:, TAP + 1 :].any(1) & ~g[-2][:, CUT : TAP + 1].any(1),
        fresh=close & ~vis[:, CUT : TAP + 1].any(1),
    )
    z["angle_tick"] = np.where((OFF > 0) & vis & targets, OFF + 16, 999).min(1)
    z["clear"] = frame["clear"]
    z["old_visible"] = frame["prior_ray"]
    return pd.DataFrame(frame), changes, fields, target, open_tick


def pair(d, z, frame, select, allow_map=False, tail=False):
    widths = dict(
        time=5,
        tt=320,
        ct=58,
        nt=1,
        nc=1,
        cd=75,
        td=60,
        step=0.8,
        prior=1,
        gun=0.8,
        speed=28,
        yaw=32,
        closing=28,
        openstep=3,
        bend=0.7,
        width=0.4,
        prior_ray=1,
    )
    if tail:
        widths.update(tail=12, tail_speed=12, tail_ct=12, tail_light=0.5)
    a = frame[list(widths)].to_numpy(float) / np.array(list(widths.values()))
    r = z["r"]
    ser = d.series.to_numpy()[r]
    arena = d["map"].to_numpy()[r]
    id0 = np.flatnonzero(z["real"] & select)
    id1 = np.flatnonzero(z["sham"] & select)
    rounds, grp = np.unique(r[id1], return_inverse=True)
    cost = np.full((len(id0), len(rounds) + len(id0)), 1e8)
    clock = np.zeros((len(id0), len(rounds)), int)
    for k, c in enumerate(id0):
        ok = r[id1] != r[c]
        ok &= arena[id1] == arena[c] if allow_map else ser[id1] == ser[c]
        loss = ((a[c] - a[id1]) ** 2).sum(1)
        if not allow_map:
            loss += 2 * (arena[id1] != arena[c])
        loss[~ok] = 1e9
        rank = np.lexsort((loss, grp))
        used = rank[np.r_[True, np.diff(grp[rank]) != 0]]
        cost[k, : len(rounds)] = loss[used]
        clock[k] = id1[used]
    i, j = linear_sum_assignment(cost)
    good = cost[i, j] < 1e8
    i, j = i[good], j[good]
    m, n = id0[i], clock[i, j]
    assert (r[m] != r[n]).all() and len(np.unique(r[n])) == len(n)
    if not allow_map:
        np.testing.assert_array_equal(ser[m], ser[n])
    return m, n, np.sqrt(cost[i, j])


def interval(ser, a, b, c, e):
    ids, code = np.unique(np.r_[ser[a], ser[b]], return_inverse=True)
    n = len(ids)
    left, right = code[: len(a)], code[len(a) :]
    draw = np.random.default_rng(99).multinomial(n, np.ones(n) / n, size=4000)

    def means(g, v):
        num = draw @ np.bincount(g, v, minlength=n)
        den = draw @ np.bincount(g, minlength=n)
        return num / np.where(den == 0, np.nan, den)

    delta = means(left, c) - means(right, e)
    ci = np.nanquantile(delta, [0.025, 0.975])
    return dict(gain=c.mean() - e.mean(), low=ci[0], high=ci[1], series=n)


def paired(d, z, frame, changes, rows):
    ser = d.series.to_numpy()[z["r"]]
    eligible = frame.reachable.to_numpy()
    for name, sel in dict(
        series=eligible,
        map=eligible,
        balanced=eligible,
        balanced_map=eligible,
        all=~frame.clear.to_numpy(),
        first=eligible & ~frame.prior_ray.to_numpy() & (z["gap"] > 64),
        quiet=eligible & ~z["shot"],
    ).items():
        a, b, cost = pair(d, z, frame, sel, name in ("map", "balanced_map"), name.startswith("balanced"))
        print("pair", name, len(a), len(np.unique(ser[a])), np.median(cost).round(2), flush=True)
        if len(a) < 4:
            continue
        for field in frame:
            u = frame[field].to_numpy(float)
            rows.append(
                dict(
                    task="balance",
                    scope=name,
                    label=field,
                    n=len(a),
                    observed=u[a].mean(),
                    control=u[b].mean(),
                    **interval(ser, a, b, u[a], u[b]),
                )
            )
        for key, (post, pre) in changes.items():
            u, v = post.astype(float), pre.astype(float)
            diff = interval(ser, a, b, u[a] - v[a], u[b] - v[b])
            fit = interval(ser, a, b, u[a], u[b])
            rows.append(
                dict(
                    task="change",
                    scope=name,
                    label=key,
                    n=len(a),
                    observed=u[a].mean(),
                    prior=v[a].mean(),
                    control=u[b].mean(),
                    before=v[b].mean(),
                    **diff,
                    level=fit["gain"],
                    level_low=fit["low"],
                    level_high=fit["high"],
                )
            )
            if key in ("late", "early", "launch", "light", "lateral", "toward", "travel", "lead"):
                print(key, np.round([u[a].mean(), u[b].mean(), v[a].mean(), v[b].mean(), *list(diff.values())[:3]], 3))
    for name, sel in dict(all=eligible, first=eligible & (z["gap"] > 64), retry=eligible & ~z["first"]).items():
        q = z["real"] & sel
        for key, (post, pre) in changes.items():
            delta = post[q].astype(float) - pre[q].astype(float)
            rows.append(
                dict(
                    task="within",
                    scope=name,
                    label=key,
                    n=q.sum(),
                    observed=post[q].mean(),
                    prior=pre[q].mean(),
                    gain=delta.mean(),
                    **stats(d.iloc[z["r"][q]], delta),
                )
            )


def model(d, z, fields, target, strict):
    # Each test includes clocks sampled on the 16-tick grid and the
    # conditional (-16) landmark for actual taps. Never train a forecast
    # using labels from a test series. Do not mix the two clocks.
    real = z["real"]
    mask = ~real
    all_rows = np.ones(len(real), bool)
    names = ("fan", "cues", "direct", "static", "old", "clear") if strict else ("fan", "cues", "static")
    bank = {}
    seen = np.zeros(len(real), bool)
    for train, test in partners(d, z["r"], 0, "both", strict):
        assert not np.any(seen & test)
        seen |= test
        for name in names:

            def fit(where, y, te, train=train, name=name):
                tr = train & where
                assert tr.any()
                if np.unique(y[tr]).size < 2:
                    return np.full(te.sum(), (y[tr].sum() + 1) / (tr.sum() + 2))
                return odds(fields[name], tr, te, y, penalty=60)

            for key, sel, labels in [
                (
                    "regular",
                    mask,
                    ("onset", "ends", "swing", "named", "hurt", "open_fire", "wall", "fresh", "evolving")
                    if strict
                    else ("onset", "ends", "swing", "named", "open_fire"),
                ),
                (
                    "conditional",
                    real,
                    ("ends", "swing", "fire", "damage", "named", "open_fire", "fresh", "evolving")
                    if strict
                    else ("ends", "swing", "fire", "damage"),
                ),
            ]:
                te = test & sel
                if not te.any():
                    continue
                for label in labels:
                    pred = fit(sel, target[label], te)
                    tab = bank.setdefault((key, label), {})
                    tab.setdefault(name, np.zeros(len(real)))[te] = pred
                    if key == "regular" and label == "ends" and name in ("fan", "cues"):
                        q = bank[(key, "onset")][name][te]
                        conditional = fit(mask & target["onset"], target["ends"], te)
                        tab.setdefault(name + "_joint", np.zeros(len(real)))[te] = q * conditional
                    if (
                        key == "conditional"
                        and label in ("swing", "fire", "open_fire", "named", "fresh", "evolving")
                        and name in ("fan", "cues", "static")
                    ):
                        # Can non-tap-specific timing predict the response?
                        regular = fit(mask, target[label], te)
                        tab.setdefault(name + "_grid", np.zeros(len(real)))[te] = regular
                        if label == "swing" and name == "fan":
                            tab.setdefault("off", np.zeros(len(real)))[te] = fit(
                                mask & ~target["onset"], target[label], te
                            )
    assert (seen == all_rows).all()
    return bank


def report(d, z, frame, target, bank, opened, strict, rows):
    split = "strict" if strict else "teams_event"
    for (sample, label), pred in bank.items():
        y = target[label]
        use = z["real"] if sample == "conditional" else ~z["real"]
        scopes = {"all": use}
        if strict and sample == "conditional":
            scopes.update(first=use & z["first"], retry=use & ~z["first"], reach=use & frame.reachable.to_numpy())
        if strict and label in ("swing", "fresh", "named", "wall", "open_fire", "hurt"):
            scopes.update(hidden=use & ~z["clear"], hidden_before=use & ~z["clear"] & ~z["old_visible"])
        for scope, q in scopes.items():
            checks = [("fan", k) for k in pred if k != "fan"]
            if "fan_joint" in pred:
                checks += [("fan_joint", "cues"), ("fan_joint", "cues_joint")]
            if scope != "all":
                checks = [("fan", "cues"), ("fan", "static")]
            if "fan_grid" in pred:
                checks += [("fan_grid", "cues_grid"), ("fan_grid", "static_grid")]
            for key, ref in checks:
                fit = (y[q] - pred[key][q]) ** 2
                base = (y[q] - pred[ref][q]) ** 2
                diff = base - fit
                rows.append(
                    dict(
                        task=sample,
                        scope=scope,
                        label=label,
                        split=split,
                        model=key,
                        ref=ref,
                        n=q.sum(),
                        events=y[q].sum(),
                        prediction=pred[key][q].mean(),
                        rate=y[q].mean(),
                        score=fit.mean(),
                        prior_score=base.mean(),
                        gain=diff.mean(),
                        **stats(d.iloc[z["r"][q]], diff),
                    )
                )
                if scope == "all" and ref == "cues":
                    print(
                        split,
                        sample,
                        label,
                        key,
                        "n",
                        q.sum(),
                        y[q].sum(),
                        np.round(
                            [base.mean(), fit.mean(), diff.mean(), rows[-1]["series_low"], rows[-1]["series_high"]], 5
                        ),
                        flush=True,
                    )
        if not strict:
            continue
        if label in ("wall", "fire", "evolving"):
            continue
        for key in ("fan", "cues", "fan_joint", "fan_grid"):
            if key not in pred:
                continue
            for threshold in (0.1, 0.2, 0.3, 0.5, 0.65, 0.75):
                for scope in ["hidden", "all"] if label in ("swing", "fresh", "open_fire", "named") else ["all"]:
                    q = use & (pred[key] >= threshold)
                    if scope == "hidden":
                        q &= ~z["clear"]
                    if not q.any():
                        continue
                    pos = np.flatnonzero(q)
                    if sample == "regular":
                        # First crossing per plant, not best in hindsight.
                        first = np.unique(z["r"][pos], return_index=True)[1]
                        pos = pos[first]
                    hit = pos[y[pos]]
                    if label == "ends":
                        lead = z["delay"][hit] + z["hold"][hit]
                    elif label in ("swing", "fresh"):
                        lead = 16 + opened[hit]
                    elif label == "onset":
                        lead = z["delay"][hit]
                    elif label == "named":
                        lead = z["named"][hit]
                    elif label == "open_fire":
                        lead = z["angle_tick"][hit]
                    elif label == "hurt":
                        lead = z["all_hurt"][hit]
                    elif label == "damage":
                        lead = 16 + z["hit"][hit]
                    else:
                        lead = np.array([], int)
                    rows.append(
                        dict(
                            task=sample + "_alerts",
                            label=label,
                            scope=scope,
                            model=key,
                            threshold=threshold,
                            n=len(pos),
                            prediction=pred[key][pos].mean(),
                            events=len(hit),
                            rate=y[pos].mean(),
                            lead=np.median(lead) / 64 if len(lead) else np.nan,
                            second=(lead >= 64).sum() if len(lead) else np.nan,
                        )
                    )


def describe(d, z, frame, changes, target, opened, bank, rows):
    f = frame
    real = z["real"]
    for name, sel in dict(
        all=real,
        first=real & z["first"],
        retry=real & ~z["first"],
        reachable=real & f.reachable,
        shut=real & ~f.reachable & ~f.clear,
        still=real & f.clear,
        grid=~real,
    ).items():
        idx = np.flatnonzero(sel)
        hits = z["hit"][idx]
        inc = z["hold"][idx]
        nearest = z["chosen"][idx]
        row = dict(
            task="audit",
            scope=name,
            n=len(idx),
            plants=len(np.unique(z["r"][idx])),
            starts=z["onset"][idx].sum(),
            events=z["ends"][idx].sum(),
            released=z["released"][idx].sum(),
            fast=(inc <= 16).sum(),
            hit=(hits < 999).sum() if name != "grid" else np.nan,
            hit_during=((hits < 999) & (hits <= inc)).sum() if name != "grid" else np.nan,
            nearest=(nearest < 999).sum() if name != "grid" else np.nan,
            sight=target["swing"][idx].sum(),
            shot=target["fire"][idx].sum(),
            gun=target["open_fire"][idx].sum(),
            ended_before_sight=((inc < opened[idx]) & (opened[idx] < 999)).sum() if name != "grid" else np.nan,
            nearest_ct=(z["owner"][idx] == z["j"][idx]).sum(),
            winner=z["win"][idx].sum(),
        )
        rows.append(row)
        print(
            "audit",
            name,
            *[
                row[k]
                for k in (
                    "n",
                    "starts",
                    "events",
                    "released",
                    "fast",
                    "hit",
                    "hit_during",
                    "nearest",
                    "sight",
                    "shot",
                    "gun",
                    "ended_before_sight",
                    "nearest_ct",
                    "winner",
                )
            ],
        )
    # Does training on windows without an imminent tap systematically
    # underpredict actual openings on the contested tap cases?
    swing = bank[("conditional", "swing")]["fan"]
    for key in ("fan", "fan_grid", "off"):
        ps = bank[("conditional", "swing")][key]
        for name, q in (("all", real), ("hidden", real & ~z["clear"]), ("reachable", real & f.reachable.to_numpy())):
            residual = target["swing"][q] - ps[q]
            rows.append(
                dict(
                    task="residual",
                    model=key,
                    scope=name,
                    n=q.sum(),
                    observed=target["swing"][q].mean(),
                    prediction=ps[q].mean(),
                    gain=residual.mean(),
                    **stats(d.iloc[z["r"][q]], residual),
                )
            )
    ends = bank[("conditional", "ends")]["fan"]
    contact = bank[("conditional", "damage")]["fan"]
    for k in np.flatnonzero(real & f.reachable & ((z["hit"] < 999) | target["swing"] | (swing >= 0.5))):
        meta = d.iloc[z["r"][k]]
        print(
            "tap",
            z["r"][k],
            meta.demo,
            meta["round"],
            z["tick"][k],
            "T",
            z["i"][k],
            "CT",
            z["j"][k],
            z["owner"][k],
            "retry",
            int(not z["first"][k]),
            "p",
            np.round([swing[k], ends[k], contact[k]], 3),
            "movement",
            np.round([changes["late"][1][k], changes["early"][0][k], changes["late"][0][k]]),
            "grid_p",
            round(bank[("conditional", "swing")]["fan_grid"][k], 3),
            "ray",
            opened[k],
            "hold",
            z["hold"][k],
            "hit",
            z["hit"][k],
            z["chosen"][k],
            "win",
            z["win"][k],
        )


def main():
    d = development()[0]
    z = sample(d)
    g = geom(d, z)
    frame, changes, fields, target, opened = measurements(z, g)
    rows = []
    paired(d, z, frame, changes, rows)
    for strict in (True, False):
        pred = model(d, z, fields, target, strict)
        report(d, z, frame, target, pred, opened, strict, rows)
        if strict:
            describe(d, z, frame, changes, target, opened, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "lavendercue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
