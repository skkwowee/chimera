"""Personal advance warning for a teammate at development preplant pauses.

For each living ally j with support, i is the nearest other living teammate
at the pause (3D, deterministic ties). Any slot may be i or j. Some observers
are nearest to several allies and others to none. No unseen opponent locations
or IDs enter predictors. Public live counts, teammate pose, inventory and
team telemetry are assumed. Isleview loud and Bayview step estimate local
activity without a friendly match in the same 125ms bin, latest half second.
Loud uses retained nonstep player_sound messages of radius >=800. Step uses
all step messages. Neither establishes hearing. Shot means a firearm event
from i or j. Sight is estimated enemy presence, including map, smoke, nominal
FOV and flash modeling. Quiet excludes firing, injury and sampled sight over
the past second. No assumption of actual perception or communication.

Late requires j first take opposing firearm HP damage in ticks 64..192 from
one unique attacker. None requires late and no different teammate damaging
that attacker with a gun in the next 1..64 ticks. Help and me mean responses
by any teammate or specifically i. Earlier or tied incoming strikes count as
failures, as do rounds ending without a strike. Round end after a strike
without reply counts as unanswered. Clean adds observer survival through
the hit and no firearm discharge by either i or j, nor incoming gun damage
to i, before tick 64. Other players may have been fighting. These criteria
enter only labels. Angle is yaw deviation toward ally. Advance requires
ally travel >55 along the initial-to-target direction defined by the current
pair, cross >55 perpendicular, change positive if separating over .5 s.

Shared adds both players' step/loud/shot flags and limited interactions to
state, motion, team totals and quiet. Wrong swaps the observer's cue with
the next nearest teammate's where available. Lag and old use previous bins.
Static tests exposure to 64 nav points within 1500 of the closest node,
project extrapolates ally displacement by half a second, capped at 125,
aborting on blocked path. Back reverses this. Cover adds observer static
access and yaw within 35 degrees vs mirror opposite. Hypothetical lanes
ignore smoke, flash and elevation angle. Rays are cached separately.

Direct ridge forecasts use all opportunities. Conditional reply models fit
on late strikes in training, with prospectively applied outputs. Factor risk
is predicted late times one minus predicted reply. Screen adds explicit
sight, flash, shots and clock phases to shared. Mix adds interactions. Now
ranks by any unique hit by 3s. Compact and clear share a smaller feature
set, trained on none and clean respectively. Clear ablations omit current
step, loud or discharge flags retaining quiet. Past substitutes steps half
a second older. Pool uses whether either and both receive a step proxy.

Each split excludes test teams, event and map. Brier gain positive favors
the named model. Series bootstrap intervals hold fits and thresholds fixed.
Call, ready and budget evaluate first qualifying alert per observer-round,
highest probability at ties, unless target-round specified. Fixed thresholds
are prospective rules. Budget selects thresholds from held score distributions
only for retrospective equal-volume comparison. Correct is delayed unanswered
except ready and budget_ready (clean) and chance calls (me). Estimates always
refer to the selected model's own objective. Lead is median seconds on
success. Cal gain is observed minus predicted. Budget_delta gain is a rate
difference, early being undesirable. Behavior and support are descriptive,
support conditioned on late injury. All comparisons exploratory.

Local deck label fields only: lag, valid, src, answer, mine, responder,
full, istruck, ifall and trigger. Slots are zero-based. Missing times use
999 except ifall uses 0 for no death by 5s. Trigger is first i or j fire by
3s, istruck first i gun damage by 3s. Answer and mine are delays from j hit
to supporting fire damage up to one second. Responder -2 means a tie.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from coveview16 import identities
from defuseaudit16 import round_limits
from forkangle16 import Angles
from groveview16 import clock
from history16 import OUT, development
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import clear


def pairs(d, h):
    with np.load(OUT / "isleview-local.npz") as f:
        z = {
            key: f[key]
            for key in [
                "r",
                "i",
                "count",
                "loud",
                "earlier",
                "step",
                "quiet",
                "turn",
                "brake",
                "shot",
                "older",
                "armed",
            ]
        }
    take = np.flatnonzero(z["count"] >= 2)
    r, j = z["r"][take], z["i"][take]
    loc = np.full((len(d), 10), -1)
    loc[z["r"], z["i"]] = np.arange(len(z["r"]))
    a = np.arange(10)
    good = (a // 5 == j[:, None] // 5) & (a != j[:, None]) & (loc[r] >= 0)
    dist = np.linalg.norm(h[r, -1, :, :3] - h[r, -1, j, None, :3], axis=2)
    rank = np.argsort(np.where(good, dist, np.inf), axis=1)
    i = rank[:, 0]
    second = np.where(z["count"][take] > 2, rank[:, 1], i)
    assert np.all((i != j) & (loc[r, i] >= 0))
    return r, i, j, second, loc, z


def sample(scene, tree, pose, old, peer):
    body = pose[:, :3].copy()
    body[:, 2] += 45 - 14 * pose[:, 11]
    _, root = tree.query(pose[:, :3])
    node, inv = np.unique(root, return_inverse=True)
    choices = []
    for k in node:
        ids = np.sort(tree.query_ball_point(tree.data[k], 1500))
        choices.append(np.random.default_rng(int(k)).choice(ids, 64, replace=len(ids) < 64))
    points = tree.data[np.stack(choices)[inv]] + [0, 0, 64]
    keep = np.linalg.norm(points - body[:, None], axis=2) > 100

    def ray(start):
        return (
            clear(scene, np.broadcast_to(start[:, None], points.shape).reshape(-1, 3), points.reshape(-1, 3)).reshape(
                keep.shape
            )
            & keep
        )

    def aligned(pose):
        delta = points - pose[:, None, :3]
        return abs(wrap(np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - pose[:, None, 3]))

    eye = peer[:, :3].copy()
    eye[:, 2] += 64 - 18 * peer[:, 11]
    support = ray(eye)
    forward = aligned(peer)
    focus = aligned(pose) <= 35
    now = ray(body)
    prior = old[:, :3].copy()
    prior[:, 2] += 45 - 14 * old[:, 11]
    was = ray(prior)
    move = pose[:, :3] - old[:, :3]
    move[:, 2] = 0
    move *= np.minimum(1, 125 / np.linalg.norm(move, axis=1).clip(min=1))[:, None]

    def project(sign):
        end = body + move * sign
        moving = np.linalg.norm(move, axis=1) > 1
        moving[moving] = clear(scene, body[moving], end[moving])
        end[~moving] = body[~moving]
        return ray(end) & ~now

    def summarize(mask):
        return np.column_stack(
            [
                a.sum(1)
                for a in (
                    mask,
                    mask & focus,
                    mask & support,
                    mask & focus & support,
                    mask & support & (forward <= 35),
                    mask & support & (forward >= 145),
                )
            ]
        )

    return np.stack([summarize(view) for view in [now, now & ~was, project(1), project(-1)]], axis=1)


def rays(d, h, r, i, j):
    path = OUT / "jettyview-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            for k, v in dict(r=r, i=i, j=j).items():
                np.testing.assert_array_equal(f[k], v)
            return f["x"]
    out = np.zeros((len(i), 4, 6), np.uint8)
    for name, idx in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geo = Angles(name, tree)
        ids = np.flatnonzero(np.isin(r, idx))
        for start in range(0, len(ids), 4096):
            b = ids[start : start + 4096]
            out[b] = sample(geo.scene, tree, h[r[b], -1, j[b]], h[r[b], -2, j[b]], h[r[b], -1, i[b]])
        print(name, len(ids), flush=True)
        del geo
    np.savez_compressed(path, r=r, i=i, j=j, x=out)
    return out


def outcomes(d, r, i, j):
    # Label-only actor matching. No source metadata enters a forecast.
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    keys = np.full(seq.max() + 1, len(d))
    np.minimum.at(keys, seq, np.arange(len(d)))
    tick = clock(d)[r]
    q = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, j, 0]
    first = np.where((q > 0) & (q <= 192), q, 999)
    lag = first.min(1)
    valid = (lag <= 192) & ((first == lag[:, None]).sum(1) == 1)
    src = np.where(valid, first.argmin(1), -1)
    answer = np.full(len(i), 999)
    mine = np.full(len(i), 999)
    responder = np.full(len(i), -1)
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 5] == 0) & (log[:, 4] == 1) & (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 6] > 0)]
    assert (np.diff(log[:, 0]) >= 0).all()
    for k in np.flatnonzero(valid):
        key = keys[seq[r[k]]]
        a, b = np.searchsorted(log[:, 0], [key, key + 1])
        _, ts, f, v = log[a:b, :4].T
        delta = ts - tick[k] - lag[k]
        assert ((delta == 0) & (f == src[k]) & (v == j[k])).any()
        ok = (v == src[k]) & (f // 5 == i[k] // 5) & (f != j[k]) & (delta > 0) & (delta <= 64)
        answer[k] = delta[ok].min(initial=999)
        mine[k] = delta[ok & (f == i[k])].min(initial=999)
        if ok.any():
            names = np.unique(f[ok & (delta == answer[k])])
            responder[k] = names[0] if len(names) == 1 else -2
    free = round_limits(d)[r] >= lag + 64
    late = valid & (lag >= 64)
    early = lag < 64
    y = dict(
        late=late,
        none=late & (answer > 64),
        help=late & (answer <= 64),
        me=late & (mine <= 64),
        early=early,
        anytime=valid,
    )
    return y, dict(lag=lag, valid=valid, src=src, answer=answer, mine=mine, responder=responder, full=free)


def norm(u):
    return np.linalg.norm(u, axis=-1)


def design(d, h):
    r, i, j, k, loc, z = pairs(d, h)
    field = rays(d, h, r, i, j).astype(float)
    now, opened, projected, reverse = field.transpose(1, 0, 2)
    a, b, c = loc[r, i], loc[r, j], loc[r, k]
    n = len(r)
    team = r * 2 + i // 5
    sec = d.seconds.to_numpy()[r]
    count = z["count"][b]
    opp = (h[r, -1, :, 5] > 0).sum(1) - count
    pos = h[r, -1, j]
    observer = h[r, -1, i]
    delta = pos[:, :3] - observer[:, :3]
    gap = norm(delta)
    change = gap - norm(h[r, -2, j, :3] - h[r, -2, i, :3])
    direction = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    angle = abs(wrap(direction - observer[:, 3]))
    aim = abs(wrap(pos[:, 3] - observer[:, 3]))
    orientation = abs(wrap(direction - pos[:, 3]))

    def speed(slot, offset):
        return h[r, offset, slot, :2] - h[r, offset - 1, slot, :2]

    v = speed(j, -1)
    w = speed(i, -1)
    closing = (delta[:, :2] * v).sum(1) / gap.clip(min=1)
    lateral = abs(v[:, 0] * delta[:, 1] - v[:, 1] * delta[:, 0]) / gap.clip(min=1)
    jopen = opened[:, 1] > 0
    covered = now[:, 4] > 0
    shared = now[:, 2] > 0
    t = dict(
        r=r,
        i=i,
        j=j,
        gap=gap,
        change=change,
        angle=angle,
        ahead=angle < 90,
        shared=shared,
        covered=covered,
        jopen=jopen,
        projected=projected[:, 1] > 0,
        uncovered=projected[:, 0] > projected[:, 2],
        cross=lateral > 55,
        advance=closing > 55,
        travel=norm(v),
        count=count,
        jangle=orientation,
        aim=aim,
        far=gap > 600,
        near=gap <= 300,
    )
    for key in ["turn", "step", "loud", "shot", "quiet", "armed"]:
        t[key] = z[key][a]
        t["j" + key] = z[key][b]
    with np.load(OUT / "bayview-local.npz") as cache:
        np.testing.assert_array_equal(cache["r"], z["r"])
        np.testing.assert_array_equal(cache["i"], z["i"])
        past = cache["past"]

    def totals(mask):
        return np.bincount(team, mask[b], minlength=2 * len(d))[team]

    def kit(row, slots):
        hp = h[r, -1, slots, 5]
        return np.c_[
            hp / 100,
            h[r, -1, slots, 6] / 100,
            h[r, -1, slots, 7] / 5000,
            z["armed"][row],
            hp < h[r, -2, slots, 5],
            hp < h[r, -3, slots, 5],
            h[r, -1, slots, 11],
            z["turn"][row] / 90,
            norm(speed(slots, -1)) / 125,
            norm(speed(slots, -2)) / 125,
            z["brake"][row],
        ]

    def cue(row, prior=False):
        step = past[row] if prior else z["step"][row]
        loud = z["earlier" if prior else "loud"][row]
        shot = z["older" if prior else "shot"][row]
        return np.c_[step, loud, shot, step & loud, step & shot, step & z["quiet"][row]]

    def shift(slot):
        s = speed(slot, -1)
        p = speed(slot, -2)
        theta = np.deg2rad(h[r, -1, slot, 3])
        forward = s[:, 0] * np.cos(theta) + s[:, 1] * np.sin(theta)
        side = abs(s[:, 1] * np.cos(theta) - s[:, 0] * np.sin(theta))
        return np.c_[forward / 125, side / 125, norm(s - p) / 125, forward > 50, side > 50]

    base = np.c_[
        np.ones(n),
        i < 5,
        sec / 100,
        (sec / 100) ** 2,
        count,
        opp,
        opp == 1,
        count == 2,
        np.exp(-gap / 500),
        gap < 300,
        gap > 600,
        gap.clip(max=2000) / 1500,
        angle / 180,
        aim / 180,
        orientation / 180,
        abs(delta[:, 2]) / 250,
        kit(a, i),
        kit(b, j),
    ]
    teamcue = np.column_stack(
        [totals(f) for f in [z["step"], z["loud"], z["shot"], z["older"], past, z["earlier"], ~z["quiet"]]]
    )
    context = np.c_[teamcue, z["quiet"][a], z["quiet"][b], abs(pos[:, 4]) / 45]
    flow = np.c_[
        shift(j),
        shift(i),
        closing / 125,
        lateral / 125,
        change / 125,
        (v * w).sum(1) / 15625,
        (closing > 55) & (angle < 60),
        change > 65,
        change < -65,
    ]

    def mapstatic(grid):
        return np.c_[grid[:, 0] / 20, grid[:, 1] / 8, grid[:, 0] > 0, grid[:, 1] > 0, grid[:, 0] > 12, grid[:, 1] > 4]

    def dual(grid, back=False):
        have = grid[:, 2]
        sight = grid[:, 5 if back else 4]
        return np.c_[
            have / 10,
            have > 0,
            grid[:, 3] > 0,
            sight > 0,
            sight / 5,
            (grid[:, 0] > 0) & (have == 0),
            have / np.maximum(grid[:, 0], 1),
        ]

    blocks = dict(
        base=base,
        flow=flow,
        team=context,
        jcue=cue(b),
        icue=cue(a),
        wrong=cue(c),
        lag=cue(a, True),
        jlag=cue(b, True),
        static=np.c_[mapstatic(now), mapstatic(opened)],
        next=mapstatic(projected),
        back=mapstatic(reverse),
        cover=np.c_[dual(now), dual(opened), dual(projected)],
        mirror=np.c_[dual(now, True), dual(opened, True), dual(projected, True)],
    )
    heads = ["base", "flow", "team"]
    full = heads + ["jcue", "icue"]
    fixed = full + ["static"]
    ahead = fixed + ["next"]
    plan = dict(
        state=["base"],
        motion=heads[:2],
        total=heads,
        observer=heads + ["icue"],
        ally=heads + ["jcue"],
        shared=full,
        wrong=heads + ["jcue", "wrong"],
        lag=heads + ["jcue", "lag"],
        old=heads + ["icue", "jlag"],
        static=fixed,
        project=ahead,
        back=fixed + ["back"],
        cover=ahead + ["cover"],
        mirror=ahead + ["mirror"],
    )
    cols = {}
    m = 0
    for name, block in blocks.items():
        cols[name] = np.arange(m, m + block.shape[1])
        m += block.shape[1]
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    forms = {name: np.concatenate([cols[u] for u in group]) for name, group in plan.items()}
    return t, x, forms


def refine(d, h, t, x, forms, y, p, rows):
    # Explicit sampled presence rather than a single past quiet indicator.
    r, i, j = t["r"], t["i"], t["j"]
    with np.load(OUT / "pastview-local.npz") as f:
        sides = np.arange(10) // 5
        sight = (f["possible"][:, -3:] & (sides[:, None] != sides)).any(-1)
        flash = f["flash"]
    seconds = d.seconds.to_numpy()[r]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]

    def observed(q):
        shots = fire[r, -3:, q]
        seen = sight[r, :, q]
        return np.c_[seen, seen.any(1), seen[:, 2] & ~seen[:, 1], shots.clip(max=5) / 5, shots > 0, flash[r, -1, q] > 0]

    t["seen"] = sight[r, -1, i]
    t["jseen"] = sight[r, -1, j]
    progress = t["advance"]
    cross = t["cross"]
    moving = t["travel"] >= 50
    phase = np.c_[seconds < 20, seconds < 40, seconds >= 80]
    mixed = np.c_[
        phase,
        t["jstep"],
        t["jloud"],
        t["step"],
        t["loud"],
        t["jshot"],
        t["jseen"],
        t["jquiet"],
        moving,
        progress,
        cross,
        t["near"],
        t["far"],
        t["jarmed"],
    ]
    col, row = np.triu_indices(mixed.shape[1], 1)
    product = mixed[:, col] & mixed[:, row]
    x1 = np.c_[x[:, forms["shared"]], observed(i), observed(j), phase]
    split = x1.shape[1]
    a = np.c_[x1, product]
    pred = fit(
        d,
        r,
        a / 2,
        np.column_stack([y["none"], y["late"], y["early"], y["anytime"]]),
        dict(screen=np.arange(split), mix=np.arange(a.shape[1])),
    )
    p["screen"] = pred["screen"][:, 0]
    p["mix"] = pred["mix"][:, 0]
    p["window"] = pred["mix"][:, 1]
    p["soon"] = pred["mix"][:, 2]
    p["now"] = pred["mix"][:, 3]
    p["blend"] = p["window"] * (1 - p["reply"])
    for scope, ix in dict(
        all=r >= 0,
        quiet=t["jquiet"],
        passive=t["jquiet"] & t["quiet"],
        both=t["step"] & t["jstep"],
        me=t["step"] & ~t["jstep"],
        ally=~t["step"] & t["jstep"],
        seen=t["jseen"],
        hidden=~t["jseen"],
        far=t["far"],
    ).items():
        ci = bootstrap(d, r[ix])
        for key, ref in [
            ("screen", "sharedrisk"),
            ("mix", "screen"),
            ("mix", "sharedrisk"),
            ("blend", "mix"),
            ("mix", "risk"),
        ]:
            ac = (p[key][ix] - y["none"][ix]) ** 2
            other = (p[ref][ix] - y["none"][ix]) ** 2
            rows.append(
                dict(
                    score="refine",
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=ix.sum(),
                    rate=y["none"][ix].mean(),
                    estimate=p[key][ix].mean(),
                    loss=ac.mean(),
                    baseline=other.mean(),
                    **ci(other - ac),
                )
            )


def first(t, seq, p, eligible):
    k = np.flatnonzero(eligible)
    k = k[np.lexsort((-p[k], t["r"][k]))]
    return k[np.unique(seq[k], return_index=True)[1]]


def evaluate(d, t, p, y, u, rows):
    r, i, j = t["r"], t["i"], t["j"]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    seq = group * 10 + i

    # For declarations of a single specific ally, count first call per
    # observer-round, even if another teammate passes the threshold later.
    def describe(k, prob, goal="none"):
        valid = y["late"][k]
        ok = y[goal][k]
        lag = u["lag"][k[ok]]
        return dict(
            n=len(k),
            rate=ok.mean(),
            estimate=prob[k].mean(),
            correct=ok.sum(),
            false=(~ok).sum(),
            early=y["early"][k].sum(),
            struck=valid.sum(),
            help=y["help"][k].sum(),
            me=y["me"][k].sum(),
            lead=np.median(lag) / 64 if len(lag) else np.nan,
            full=(u["full"][k] & ok).sum(),
            lead2=(lag >= 128).sum(),
        )

    allrows = r >= 0
    own = t["step"] | t["loud"] | t["shot"]
    their = t["jstep"] | t["jloud"] | t["jshot"]
    both = t["jquiet"] & t["quiet"]
    for scope, mask in dict(
        all=allrows,
        observer=own,
        target=their,
        any_cue=own | their,
        quiet=both,
        lead=t["ahead"],
        observer_step=t["step"],
        target_step=t["jstep"],
        lost=t["advance"] & t["ahead"],
        far=t["far"],
    ).items():
        opportunity = np.unique(seq[mask]).size
        exposed = np.unique(seq[mask & y["none"]]).size
        for key in ["risk", "mix", "chance"]:
            for cutoff in [0.01, 0.02] if key == "chance" else [0.05, 0.1, 0.15]:
                k = first(t, seq, p[key], mask & (p[key] >= cutoff))
                if len(k) < 30:
                    continue
                goal = "me" if key == "chance" else "none"
                rows.append(
                    dict(
                        score="call",
                        task=goal,
                        scope=scope,
                        model=key,
                        threshold=cutoff,
                        opportunity=opportunity,
                        exposed=exposed if goal == "none" else np.unique(seq[mask & y[goal]]).size,
                        **describe(k, p[key], goal),
                        **bootstrap(d, r[k])(y[goal][k].astype(float)),
                    )
                )
    for label, identity in dict(observer=i, target=j).items():
        stamp = group * 10 + identity
        for key in ["risk", "mix", "now", "chance"]:
            for n in [250, 1000, 4000]:
                a = np.argsort(-p[key], kind="stable")
                peaks = a[np.unique(stamp[a], return_index=True)[1]]
                cut = np.sort(p[key][peaks])[-n]
                k = first(t, stamp, p[key], p[key] >= cut)
                rows.append(
                    dict(
                        score="budget",
                        scope=label,
                        model=key,
                        threshold=cut,
                        opportunity=len(peaks),
                        **describe(k, p[key]),
                        **bootstrap(d, r[k])(y["none"][k].astype(float)),
                    )
                )
    for name in ["risk", "mix", "blend"]:
        for low, high in zip([0, 0.02, 0.05, 0.1, 0.15, 0.2], [0.02, 0.05, 0.1, 0.15, 0.2, 2], strict=True):
            k = np.flatnonzero((p[name] >= low) & (p[name] < high))
            if len(k) < 20:
                continue
            rows.append(
                dict(
                    score="cal",
                    scope="all",
                    model=name,
                    threshold=low,
                    **describe(k, p[name]),
                    **bootstrap(d, r[k])(y["none"][k] - p[name][k]),
                )
            )
    for label, select in dict(
        all=allrows, far=t["far"], near=t["near"], middle=~(t["far"] | t["near"]), quiet=both
    ).items():
        for name, mask in dict(
            all=allrows,
            shared=t["step"] & t["jstep"],
            unshared=~t["step"] & t["jstep"],
            only_me=t["step"] & ~t["jstep"],
            neither=~t["step"] & ~t["jstep"],
            ahead=t["ahead"],
            advancing=t["advance"] & t["ahead"],
            separating=t["change"] > 65,
            closing=t["change"] < -65,
            covered=t["covered"],
            uncovered=~t["covered"],
            angle=t["cross"],
            gained=t["jopen"],
            projected=t["projected"],
            own_loud=t["loud"],
            target_loud=t["jloud"],
            own_shot=t["shot"],
            target_shot=t["jshot"],
        ).items():
            k = np.flatnonzero(select & mask)
            if len(k) < 100:
                continue
            rows.append(
                dict(
                    score="behavior",
                    scope=label,
                    model=name,
                    **describe(k, p["mix"]),
                    **bootstrap(d, r[k])(y["none"][k].astype(float)),
                )
            )
            a = k[y["late"][k]]
            if len(a) > 30:
                rows.append(
                    dict(
                        score="support",
                        scope=label,
                        model=name,
                        n=len(a),
                        rate=y["help"][a].mean(),
                        estimate=p["reply"][a].mean(),
                        me=y["me"][a].sum(),
                        help=y["help"][a].sum(),
                        **bootstrap(d, r[a])(y["help"][a].astype(float)),
                    )
                )


def protected(d, t, y, u, p, rows):
    r, i, j = t["r"], t["i"], t["j"]
    z = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    shot = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    death = np.load(OUT / "outcomes-local.npz")["when"][r, i]
    lag = u["lag"]
    incoming = z[r, :, i, 0]
    struck = np.where((incoming > 0) & (incoming <= 192), incoming, 999).min(1)
    trigger = np.minimum(np.where(shot[r, i] > 0, shot[r, i], 999), np.where(shot[r, j] > 0, shot[r, j], 999))
    live = (death == 0) | (death > lag)
    clean = (struck >= 64) & (trigger >= 64) & live
    u.update(istruck=struck, ifall=death, trigger=trigger)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    opportunity = np.unique(seq).size
    ok = y["none"]
    yclean = clean & ok
    # Same decision features, new stricter outcome. A miss is any failure
    # including the observer lost before the teammate is hit.
    features = xclean(t, d)
    pred = fit(d, r, features, np.column_stack([yclean, ok]), {"clear": np.arange(features.shape[1])})["clear"]
    p["clear"] = pred[:, 0]
    p["compact"] = pred[:, 1]
    with np.load(OUT / "bayview-local.npz") as z:
        loc = np.full((len(d), 10), -1)
        loc[z["r"], z["i"]] = np.arange(len(z["r"]))
        past = z["past"]
        np.testing.assert_array_equal(z["now"][loc[r, j]], t["jstep"])
    alts = {}
    for name, substitution in dict(
        no_steps=dict(step=False, jstep=False),
        no_own=dict(step=False),
        no_target=dict(jstep=False),
        past=dict(jstep=past[loc[r, j]], step=past[loc[r, i]]),
        no_loud=dict(loud=False, jloud=False),
        no_fire=dict(shot=False, jshot=False),
        pool=dict(step=t["jstep"] | t["step"], jstep=t["jstep"] & t["step"]),
    ).items():
        repl = {key: np.broadcast_to(v, r.shape) for key, v in substitution.items()}
        xx = xclean({**t, **repl}, d)
        alts[name] = fit(d, r, xx, yclean[:, None], {"clear": np.arange(xx.shape[1])})["clear"][:, 0]
        del xx
    for scope, mask in dict(all=r >= 0, quiet=t["quiet"] & t["jquiet"], ahead=t["ahead"]).items():
        ci = bootstrap(d, r[mask])
        for ref, prob in alts.items():
            err = (p["clear"][mask] - yclean[mask]) ** 2
            baseline = (prob[mask] - yclean[mask]) ** 2
            rows.append(
                dict(
                    score="ablate",
                    model="clear",
                    task="clean",
                    scope=scope,
                    ref=ref,
                    n=mask.sum(),
                    rate=yclean[mask].mean(),
                    estimate=p["clear"][mask].mean(),
                    loss=err.mean(),
                    baseline=baseline.mean(),
                    **ci(baseline - err),
                )
            )
        for ref in ["compact", "mix"]:
            err = (p["clear"][mask] - yclean[mask]) ** 2
            baseline = (p[ref][mask] - yclean[mask]) ** 2
            rows.append(
                dict(
                    score="protected",
                    model="clear",
                    task="clean",
                    scope=scope,
                    ref=ref,
                    n=mask.sum(),
                    rate=yclean[mask].mean(),
                    estimate=p["clear"][mask].mean(),
                    loss=err.mean(),
                    baseline=baseline.mean(),
                    **ci(baseline - err),
                )
            )
        for key in ["clear", "mix"]:
            for cut in [0.025, 0.05, 0.075, 0.1, 0.15]:
                k = first(t, seq, p[key], (p[key] >= cut) & mask)
                if len(k) < 20:
                    continue
                hits = ok[k]
                clean_count = yclean[k].sum()
                leads = lag[k][yclean[k]]
                rows.append(
                    dict(
                        score="ready",
                        task="clean",
                        scope=scope,
                        model=key,
                        threshold=cut,
                        n=len(k),
                        opportunity=np.unique(seq[mask]).size,
                        correct=clean_count,
                        false=len(k) - clean_count,
                        rate=yclean[k].mean(),
                        estimate=p[key][k].mean(),
                        early=y["early"][k].sum(),
                        unanswered=hits.sum(),
                        observer_down=(hits & ~live[k]).sum(),
                        early_pair=(hits & (trigger[k] < 64)).sum(),
                        incoming=(hits & (struck[k] < 64)).sum(),
                        lead=np.median(leads) / 64 if len(leads) else np.nan,
                        **bootstrap(d, r[k])(yclean[k].astype(float)),
                    )
                )
    group = pd.factorize(d.series.iloc[r])[0]
    count = group.max() + 1
    boot = np.random.default_rng(101).multinomial(count, np.ones(count) / count, size=5000)
    for n in [250, 1000, 4000]:
        selected = {}
        for key in ["mix", "clear", "now", "compact", "basic"]:
            a = np.argsort(-p[key], kind="stable")
            peaks = a[np.unique(seq[a], return_index=True)[1]]
            cut = np.sort(p[key][peaks])[-n]
            k = first(t, seq, p[key], p[key] >= cut)
            selected[key] = k
            rows.append(
                dict(
                    score="budget_ready",
                    task="clean",
                    scope="observer",
                    model=key,
                    threshold=cut,
                    n=len(k),
                    opportunity=opportunity,
                    rate=yclean[k].mean(),
                    correct=yclean[k].sum(),
                    estimate=p[key][k].mean(),
                    unanswered=ok[k].sum(),
                    early=y["early"][k].sum(),
                    lead=np.median(lag[k][yclean[k]]) / 64 if yclean[k].any() else np.nan,
                    **bootstrap(d, r[k])(yclean[k].astype(float)),
                )
            )
        for key, ref in [("mix", "now"), ("mix", "basic"), ("clear", "compact"), ("clear", "mix"), ("clear", "now")]:
            for task, target in dict(none=ok, clean=yclean, early=y["early"]).items():
                rates = []
                for a in (selected[key], selected[ref]):
                    mass = boot @ np.bincount(group[a], minlength=count)
                    score = boot @ np.bincount(group[a], target[a], minlength=count)
                    rates.append(score / mass)
                lo, hi = np.quantile(rates[0] - rates[1], [0.025, 0.975])
                first_rate = target[selected[key]].mean()
                second_rate = target[selected[ref]].mean()
                rows.append(
                    dict(
                        score="budget_delta",
                        task=task,
                        model=key,
                        ref=ref,
                        n=n,
                        rate=first_rate,
                        baseline=second_rate,
                        gain=first_rate - second_rate,
                        low=lo,
                        high=hi,
                    )
                )


def xclean(t, d):
    r = t["r"]
    sec = d.seconds.to_numpy()[r]
    clock = np.c_[sec / 100, (sec / 100) ** 2, sec < 20, sec < 40, sec >= 80]

    def sides(prefix):
        return np.column_stack([t[prefix + k] for k in ["step", "loud", "shot", "seen", "armed", "quiet"]])

    both = np.c_[
        sides(""), sides("j"), t["far"], t["near"], t["advance"], t["cross"], t["travel"] > 50, sec < 20, sec >= 80
    ]
    a, b = np.triu_indices(both.shape[1], 1)
    return (
        np.c_[
            np.ones(len(r)),
            t["i"] < 5,
            t["count"],
            clock,
            t["turn"] / 90,
            t["jturn"] / 90,
            t["angle"] / 90,
            t["aim"] / 90,
            t["jangle"] / 90,
            t["change"] / 125,
            t["travel"] / 125,
            np.exp(-t["gap"] / 500),
            t["covered"],
            t["shared"],
            t["jopen"],
            t["projected"],
            both,
            both[:, a] & both[:, b],
        ]
        / 2
    )


def predict(d, t, x, forms, y, rows):
    r = t["r"]
    direct = fit(d, r, x / 2, np.column_stack(list(y.values())), forms)
    a = t["angle"]
    gap = t["gap"]
    m = y["late"]
    strength = np.c_[np.ones(len(r)) * 5, t["count"], t["armed"], t["jarmed"], ~t["jquiet"]]
    distance = np.c_[np.exp(-gap / 500), t["near"], t["far"], gap.clip(max=1500) / 1500]
    posture = np.c_[
        a / 90, t["aim"] / 90, t["jangle"] / 90, t["change"] / 125, t["travel"] / 125, t["advance"], t["cross"]
    ]
    alerts = np.c_[t["step"], t["loud"], t["shot"], t["jstep"], t["jloud"], t["jshot"]]
    cover = np.c_[t["shared"], t["covered"], t["jopen"], t["projected"], t["uncovered"]]
    small = np.c_[strength, distance, posture, alerts, cover]
    groups = dict(
        state=np.arange(5), distance=np.arange(9), pose=np.arange(16), cues=np.arange(22), cover=np.arange(27)
    )
    replies = []
    for label in ["help", "me"]:
        p = identities(d, r, small, groups, y[label].astype(float), m)
        replies.append({k: v.clip(0, 1) for k, v in p.items()})
    reply, own = replies
    own = {k: np.minimum(val, reply[k]) for k, val in own.items()}
    late = direct["cover"][:, 0]
    risks = {k: late * (1 - v) for k, v in reply.items()}
    risks.update(direct=direct["cover"][:, 1], shared=direct["shared"][:, 1])
    comparisons = [
        ("motion", "state"),
        ("total", "motion"),
        ("shared", "total"),
        ("shared", "observer"),
        ("shared", "ally"),
        ("shared", "wrong"),
        ("shared", "lag"),
        ("shared", "old"),
        ("static", "shared"),
        ("project", "static"),
        ("project", "back"),
        ("cover", "project"),
        ("cover", "mirror"),
        ("cover", "shared"),
    ]
    subsets = dict(
        all=r >= 0,
        quiet=t["quiet"] & t["jquiet"],
        multi=t["count"] >= 3,
        near=t["near"],
        far=t["far"],
        front=t["angle"] <= 60,
        step=t["step"] | t["jstep"],
        observer=t["step"] | t["loud"] | t["shot"],
    )
    for scope, ix in subsets.items():
        ci = bootstrap(d, r[ix])

        def assess(score, label, mask, comp, probs, truth, summary, scope=scope):
            err = {key: (a[mask] - truth[mask]) ** 2 for key, a in probs.items()}
            for key, ref in comp:
                rows.append(
                    dict(
                        score=score,
                        task=label,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=mask.sum(),
                        rate=truth[mask].mean(),
                        estimate=probs[key][mask].mean(),
                        loss=err[key].mean(),
                        baseline=err[ref].mean(),
                        **summary(err[ref] - err[key]),
                    )
                )

        for col, key in enumerate(y):
            if key in {"late", "none", "me"} or scope == "all":
                assess("direct", key, ix, comparisons, {k: v[:, col] for k, v in direct.items()}, y[key], ci)
        contrast = [
            ("distance", "state"),
            ("pose", "distance"),
            ("cues", "pose"),
            ("cover", "cues"),
            ("cover", "distance"),
        ]
        assess("factor", "none", ix, contrast + [("cover", "direct"), ("cover", "shared")], risks, y["none"], ci)
        struck = ix & m
        cond = bootstrap(d, r[struck])
        for key, est in [("help", reply), ("me", own)]:
            assess("conditional", key, struck, contrast, est, y[key], cond)
    return dict(
        risk=risks["cover"],
        direct=risks["direct"],
        late=late,
        reply=reply["cover"],
        own=own["cover"],
        urgent=direct["cover"][:, 5],
        early=direct["cover"][:, 4],
        basic=direct["total"][:, 1],
        sharedrisk=risks["shared"],
        chance=late * own["cover"],
        cued=direct["observer"][:, 1],
    )


def main():
    d, h = development()[:2]
    t, x, forms = design(d, h)
    y, u = outcomes(d, t["r"], t["i"], t["j"])
    rows = []
    p = predict(d, t, x, forms, y, rows)
    refine(d, h, t, x, forms, y, p, rows)
    protected(d, t, y, u, p, rows)
    np.savez_compressed(OUT / "jettyview-local.npz", **t, **u, **p)
    evaluate(d, t, p, y, u, rows)
    pd.DataFrame(rows).to_csv(OUT / "jettyview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
