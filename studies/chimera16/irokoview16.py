"""Anticipating contact after teammate step reports at regular development pauses.

Primary fixed before scoring: project versus static Brier on harm. Preplant
5v5, own 100 HP and no gun discharge since freeze, quiet in Northview:
no estimated sight at the three half-second samples ending now, stable HP
and no discharge in the last second. Assume friends can communicate motion,
state and anonymous sounds. Opponent locations and identities unavailable.
The same person needn't be the emitter and the eventual target. Anonymous
steps inferred in listener radius are binned at 125 ms, discarding bins
with friendly pulse. See Tideview and Marshview. Missing streams yield
zero. No claim about perception, intent or benefits from changing play.

Harm requires opposing firearm HP in either direction in ticks 64..320
without a gun discharge, opposing HP either way, own kill or death during
ticks 1..63. Earlier contact, silence and early round ends without a hit
remain negatives. Risk adds timely own shots as successes. Lost and frag
count a death or first kill before death (any weapon), after the same
lead. Won uses eventual side victory with no lead condition. No outcomes
used in selecting alerts. Side estimates repeat the same label per player.

Static includes North actual plus map probe, friendly spacing and movement,
and static teammate step reports. Project extrapolates own latest 0.5s
movement another 0.5s toward each teammate's position at cue end, with
exponential distance weighting. Cues age 32..63 ticks, before motion.
Stale uses reports 1s older, wrong cycles reports across the four allies,
pre uses observer movement from 1.5 to 1s before now. All share current
geometry. Fresh uses step reports during the movement and is descriptive.
Base has friendly activity and spacing, personal state, gear and clock.
Team adds wide-radius anonymous nonstep signals and team step totals.
Actual adds the two half-second personal counts and flags. Geometry
appends own map exposure from Mapopen and friendly formation. For the
alternative roster start at base plus geometry and team gear, health and
speed. Shared adds the two team step totals, older_team uses 1s earlier.
Personal adds the player's own bins to shared. Peer substitutes the next
teammate cyclically, prior shifts personal cues back a second. Act adds
personal cue interactions with own speed, turn, exposure, armed status,
side and time. Before substitutes older motion and turn, other substitutes
a teammate's cues in interactions. All assume friendly status sharing
including whether teammates may see a rival. No evidence communication
occurred. Scores refit within each scope. Messages excludes two demos
without step messages. Teammate_only requires a teammate report and no
personal report at 32..63 ticks. Five_quiet requires all five teammates
including the player to meet the entry criteria. Other diagnostics use
fixed held forecasts from all eligible pauses.

Score and team report reference Brier minus named model Brier. Team
averages eligible player forecasts per side-pause. First is earliest
qualifying side-pause per round. First_step additionally requires a
step in last second. Start_step requires no steps in previous second.
Calls triggers once per round at earliest qualifying clock across teams
then highest score then lowest slot. Toward or away requires projected
distance change over 50 units to any ally initially within 800 units
reporting steps in an unshared bin. Lead and first are median seconds to
target and first activity on hits. Seconds2 counts hits >=2s. Miss is no
personal gun activity, too_soon can overlap it. False is all failures.
Rounds and available count all eligible rounds and those with a positive
target for any player at any pause before subgrouping. Gain in calls
and postcue is observed minus predicted.

Pick ranks the player at each clock within teams with multiple eligible
players, or within mixed teams with some but not all potential listeners
in the last second. First_mixed takes the earliest such pause per side
and round. Gain compares capture vs shared. Paired contrasts exposed and
unexposed players within mixed teams with equal weight per side-pause.
Estimate is the forecast gap, gain the observed minus forecast gap.

Reaction compares players with steps 32..63 ticks ago to teammates
without, both groups silent at ages 64..127. Before and after intervals
are 96..64 and 32..0 ticks ago. Change is after minus before. Pretrend
uses before minus 128..96. Speed is XY displacement per half second,
fast exceeds 70 units, swivel requires 20 degrees yaw change. Adjusted
subtracts shared forecasts. Postcue compares fast to slow transitions.
Onset aligns the first 125ms cue bin. Match one pair per side-pause by
closest mean XY displacement per 125ms in the preceding 250ms. All
requires within 3 units, running adds average above 17.5. Prior spans
the 500ms before this reference period. Immediate and later span 0..250
and 250..500ms after bin end. Shift subtracts reference from later. Gain
in reaction and onset is listener minus control. These motion audits are
retrospective on players quiet through the pause. Positions and censoring
can explain observed associations.

Ridge refits exclude both teams, event and map. Series intervals conditional
on fixed forecasts and pointwise. Only primary predefined.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from northview16 import first_call, norm, setup, targets
from rotateroute16 import bootstrap


def stronger(h, t, b, a, area, x, forms):
    # Separate identity and time of sound conditional on team and motion.
    r, j = t["r"], t["j"]
    mates = j[:, None] // 5 * 5 + np.arange(5)
    hp = h[r[:, None], -1, mates, 5].astype(float)
    armor = h[r[:, None], -1, mates, 6]
    eq = h[r[:, None], -1, mates, 7]
    start = h[r[:, None], -3, mates, 5]
    move = norm(h[r[:, None], -1, mates, :2] - h[r[:, None], -2, mates, :2])
    hpbar = hp.sum(1) / 500
    cash = eq.sum(1) / 25000
    squad = np.c_[
        cash,
        cash**2,
        eq.min(1) / 5000,
        (eq < 2000).sum(1),
        hpbar,
        hp.min(1) / 100,
        (hp == 100).sum(1),
        (hp < start).sum(1),
        armor.mean(1) / 100,
        move.mean(1) / 125,
        (move > 70).sum(1),
        cash * (j < 5),
        hpbar * (j < 5),
    ]

    def local(c):
        recent, earlier = c.sum(-1)[:, :2].T
        return np.c_[
            recent,
            earlier,
            recent > 0,
            earlier > 0,
            recent > 1,
            earlier > 1,
            recent * earlier / 4,
            t["loud"] * (recent > 0),
        ]

    def action(c, start):
        v = h[r, start, j, :2] - h[r, start - 1, j, :2]
        speed = norm(v)
        yaw = np.deg2rad(h[r, start, j, 3])
        turn = np.deg2rad(h[r, start, j, 3] - h[r, start - 1, j, 3])
        along = v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)
        pace = np.c_[
            speed / 100,
            speed < 10,
            speed > 70,
            along / 100,
            1 - np.cos(turn),
            t["armed"],
            t["seconds"] > 35,
            j < 5,
            area[:, 1] / 10,
            area[:, 5] / 10,
            area[:, 5] > 0,
        ]
        return np.c_[pace * (c[:, 1].any(1))[:, None], pace * (c[:, 0].any(1))[:, None]]

    shifted = a[:, 0]
    oldcounts = b[:, 2:].sum(2) + a[:, :, 2:].sum((1, 3))
    z = dict(
        earlier=oldcounts,
        team=squad,
        current=local(b),
        peer=local(shifted),
        old=local(b[:, 2:]),
        act=action(b, -1),
        early=action(b, -3),
        other=action(shifted, -1),
    )
    base = np.r_[forms["base"], np.setdiff1d(forms["geometry"], forms["actual"])]
    counts = np.setdiff1d(forms["team"], forms["base"])
    cols = {}
    at = x.shape[1]
    for name, v in z.items():
        cols[name] = np.arange(at, at + v.shape[1])
        at += v.shape[1]
    roster = np.r_[base, cols["team"]]
    team = np.r_[roster, counts]
    current = np.r_[team, cols["current"]]
    spec = dict(
        roster=roster,
        shared=team,
        older_team=np.r_[roster, cols["earlier"]],
        personal=current,
        peer=np.r_[team, cols["peer"]],
        prior=np.r_[team, cols["old"]],
        act=np.r_[current, cols["act"]],
        before=np.r_[current, cols["early"]],
        other=np.r_[current, cols["other"]],
    )
    return np.c_[x, np.column_stack(list(z.values())) / 2], spec


def paircheck(d, t, u, labels, p, rows):
    # Compare all candidate scores at the same pause. No future filter.
    r, j = t["r"], t["j"]
    side = r * 2 + j // 5
    m = np.bincount(side)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 2 + j // 5
    any_step = t["bins"] + t["old_bins"] > 0
    hear = np.bincount(side, any_step)
    mixed = (hear[side] > 0) & (hear[side] < m[side])
    for scope, g, ok in (("multi", side, m[side] >= 2), ("mixed", side, mixed), ("first_mixed", seq, mixed)):
        for name in ["shared", "personal", "peer", "prior", "act", "before", "other"]:
            prob = p[name][:, 0]
            ix = first_call(t, g, ok, prob)
            ref = first_call(t, g, ok, p["shared"][:, 0])
            np.testing.assert_array_equal(r[ix], r[ref])
            y = labels["harm"]
            success = ix[y[ix]]
            lead = np.minimum(u["lag"], u["outgoing"])[success]
            rows.append(
                dict(
                    test="pick",
                    scope=scope,
                    task="harm",
                    model=name,
                    ref="shared",
                    n=len(ix),
                    events=len(success),
                    rate=y[ix].mean(),
                    estimate=prob[ix].mean(),
                    other=y[ref].mean(),
                    differ=(ix != ref).sum(),
                    lead=np.median(lead) / 64 if len(lead) else np.nan,
                    seconds2=(lead >= 128).sum(),
                    **bootstrap(d, r[ix])(y[ix].astype(float) - y[ref]),
                )
            )
    # Within mixed clocks, equally weighted paired risks for reporter and silent peer.
    ix = np.flatnonzero(mixed)
    _, first, g = np.unique(side[ix], return_index=True, return_inverse=True)
    z = any_step[ix]

    def paired(a):
        return np.bincount(g, a[ix] * z) / np.bincount(g, z), np.bincount(g, a[ix] * ~z) / np.bincount(g, ~z)

    ci = bootstrap(d, r[ix[first]])
    for col, (key, y) in enumerate(labels.items()):
        if key == "won":
            continue
        lead, base = paired(y)
        for name in ["shared", "personal", "act"]:
            left, right = paired(p[name][:, col])
            rows.append(
                dict(
                    test="paired",
                    scope="mixed",
                    task=key,
                    model=name,
                    n=len(first),
                    rate=lead.mean(),
                    other=base.mean(),
                    estimate=(left - right).mean(),
                    **ci(lead - base - left + right),
                )
            )


def reactions(d, h, t, labels, p, rows):
    r, j = t["r"], t["j"]
    side = r * 2 + j // 5
    seen = t["old_bins"] > 0
    # Newly active after 1s without estimated steps. Compare within the
    # same team and pause. Inspect earlier trends alongside later motion.
    use = t["silent"]
    hi = np.bincount(side, seen & use)
    lo = np.bincount(side, ~seen & use)
    ix = np.flatnonzero(use & (hi[side] > 0) & (lo[side] > 0))
    _, first, g = np.unique(side[ix], return_index=True, return_inverse=True)
    ci = bootstrap(d, r[ix[first]])

    def contrast(a, b):
        l = np.bincount(g, a[ix] * seen[ix]) / np.bincount(g, seen[ix])
        z = np.bincount(g, b[ix] * ~seen[ix]) / np.bincount(g, ~seen[ix])
        return l, z

    def row(label, a, b, scope):
        left, right = contrast(a, b)
        rows.append(
            dict(
                test="reaction",
                scope=scope,
                task=label,
                n=len(first),
                rate=left.mean(),
                other=right.mean(),
                **ci(left - right),
            )
        )

    def moves(ix):
        a = h[r, ix, j, :2] - h[r, ix - 1, j, :2]
        v = norm(a)
        turn = np.abs((h[r, ix, j, 3] - h[r, ix - 1, j, 3] + 180) % 360 - 180)
        return dict(speed=v, fast=v > 70, turn=turn, swivel=turn >= 20)

    now = moves(-1)
    old = moves(-3)
    early = moves(-4)
    for key in now:
        for scope, arr in [
            ("before", old[key]),
            ("after", now[key]),
            ("change", now[key] * 1.0 - old[key]),
            ("pretrend", old[key] * 1.0 - early[key]),
        ]:
            row(key, arr, arr, scope)
    for col, (key, y) in enumerate(labels.items()):
        if key == "won":
            continue
        row(key, y, y, "raw")
        a = y - p["shared"][:, col]
        row(key, a, a, "adjusted")
    # Purely descriptive, retain all observed positive and negative cases.
    active = use & seen
    flag = old["fast"]
    groups = {
        "brake": flag & ~now["fast"],
        "continue": flag & now["fast"],
        "start": ~flag & now["fast"],
        "slow": ~flag & ~now["fast"],
    }
    for grp, m in groups.items():
        sl = m & active
        ci = bootstrap(d, r[sl])
        for col, key in enumerate(labels):
            out = labels[key][sl]
            q = p["personal"][sl, col]
            rows.append(
                dict(
                    test="postcue",
                    scope=grp,
                    task=key,
                    n=sl.sum(),
                    events=out.sum(),
                    rate=out.mean(),
                    estimate=q.mean(),
                    **ci(out - q),
                )
            )
    # Team wins averaged over eligible players per pause. One side can be
    # present without the other. Retain both if eligible.
    _, ind, g = np.unique(side, return_index=True, return_inverse=True)
    teamround = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r[ind]] * 2 + j[ind] // 5
    n = np.bincount(g)
    a = {k: np.bincount(g, v[:, -1]) / n for k, v in p.items()}
    now = labels["won"][ind]
    step = t["team_step"][ind]
    old = t["old_team_step"][ind]
    for scope, sl in {
        "each": np.arange(len(ind)),
        "first": np.unique(teamround, return_index=True)[1],
        "first_step": np.flatnonzero(step)[np.unique(teamround[step], return_index=True)[1]],
        "start_step": np.flatnonzero(step & ~old),
        "healthy": np.flatnonzero(t["unhurt"][ind]),
        "T": np.flatnonzero(j[ind] < 5),
        "CT": np.flatnonzero(j[ind] >= 5),
    }.items():
        ci = bootstrap(d, r[ind][sl])
        for name, ref in (("shared", "roster"), ("shared", "older_team"), ("personal", "shared")):
            y = now[sl]
            err = (y - a[name][sl]) ** 2
            base = (y - a[ref][sl]) ** 2
            rows.append(
                dict(
                    test="team",
                    scope=scope,
                    task="won",
                    model=name,
                    ref=ref,
                    n=len(sl),
                    events=y.sum(),
                    rate=y.mean(),
                    estimate=a[name][sl].mean(),
                    brier=err.mean(),
                    other=base.mean(),
                    **ci(base - err),
                )
            )


def align(d, t, label, rows):
    # Retrospective only. Pick one pair per team-clock by minimum mean
    # speed discrepancy over 250ms before the earliest unmatched bin.
    r, j = t["r"], t["j"]
    code = 2 * r + j // 5
    groups, rev = np.unique(code, return_inverse=True)
    table = np.full((len(groups), 5), -1)
    table[rev, j % 5] = np.arange(len(r))
    hot = np.flatnonzero(t["silent"] & (t["old_bins"] > 0))
    peers = table[rev[hot]]
    a, b = np.where((peers >= 0) & t["silent"][peers] & (t["old_bins"][peers] == 0))
    v = peers[a, b]
    k = hot[a]
    # Pose bins increase forward. Cue bin 0 spans ages 32..39,
    # starts immediately after pose 11 and ends at pose 12.
    end = 12 - t["onset"][k]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")

    def features(z):
        ix = end[:, None] + np.arange(-9, 5)
        q = pose[r[z, None], ix, j[z, None]]
        assert np.all(q[:, :, 5] > 0)
        steps = norm(np.diff(q[:, :, :2], axis=1))
        turns = np.abs((np.diff(q[:, :, 3], axis=1) + 180) % 360 - 180)
        return steps, turns

    a, ta = features(k)
    b, tb = features(v)
    diff = np.abs(a[:, 6:8].mean(1) - b[:, 6:8].mean(1))
    order = np.lexsort((j[v], j[k], diff, code[k]))
    best = order[np.unique(code[k][order], return_index=True)[1]]
    speed = (a[:, 6:8] + b[:, 6:8]).mean(1) / 2
    for scope, ok in dict(all=diff <= 3, running=(diff <= 3) & (speed > 17.5), all_speeds=diff >= 0).items():
        ix = best[ok[best]]
        ci = bootstrap(d, r[k[ix]])

        def output(tag, l, z, scope=scope, ix=ix, ci=ci):
            rows.append(
                dict(
                    test="onset",
                    scope=scope,
                    task=tag,
                    n=len(ix),
                    rate=l[ix].mean(),
                    other=z[ix].mean(),
                    **ci(l[ix] - z[ix]),
                )
            )

        for name, m, n in [("move", a, b), ("yaw", ta, tb)]:
            for phase, sl in [
                ("prior", slice(2, 6)),
                ("ref", slice(6, 8)),
                ("bin", slice(8, 9)),
                ("immediate", slice(9, 11)),
                ("later", slice(11, 13)),
            ]:
                output(name + "_" + phase, m[:, sl].mean(1), n[:, sl].mean(1))
            output(name + "_shift", m[:, 11:13].mean(1) - m[:, 6:8].mean(1), n[:, 11:13].mean(1) - n[:, 6:8].mean(1))
        for key in ["harm", "lost", "frag"]:
            y = label[key].astype(float)
            output(key, y[k], y[v])


def build(d, h):
    t, u, x, f = setup(d, h)
    use = (t["hp"] == 100) & t["no_discharge"] & (t["team"] == 5) & (t["opp"] == 5)
    ids = np.flatnonzero(use)
    t = {k: v[use] for k, v in t.items()}
    u = {k: v[use] for k, v in u.items()}
    r, j = t["r"], t["j"]
    assert not h[r, -1, :, 13].any() and np.all(t["quiet"])
    others = (j[:, None] // 5) * 5 + (j[:, None] + np.arange(1, 5)) % 5
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        assert np.all(lookup[r[:, None], others] >= 0)
        a = z["bits"][lookup[r[:, None], others]]
        b = z["bits"][lookup[r, j]]
    np.testing.assert_array_equal(b[:, 1].sum(1), t["old_bins"])
    with np.load(OUT / "mapopen-local.npz") as z:
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        assert np.all(lookup[r, j] >= 0)
        area = z["x"][lookup[r, j]].astype(float)
    one = h[r, -2, j, :3]
    pos = h[r, -1, j, :3]
    peer = h[r[:, None], -2, others, :3]
    gap = norm(peer - one[:, None])
    speed = (pos - one).copy()
    old = h[r, -3, j, :3] - h[r, -4, j, :3]
    ally = h[r[:, None], -1, others, :3] - peer
    now = norm(peer - pos[:, None])
    weight = np.exp(-gap / 600)
    approach = (gap - now) / 125
    yaw = np.deg2rad(h[r, -1, j, 3])
    bearing = np.arctan2((peer - pos[:, None])[:, :, 1], (peer - pos[:, None])[:, :, 0])
    facing = np.cos(bearing - yaw[:, None])
    distance = norm(peer + ally - pos[:, None])
    spacing = np.c_[
        weight.sum(1),
        weight.max(1),
        (weight * approach).sum(1),
        (weight * facing).sum(1),
        approach.max(1),
        approach.min(1),
        (distance < 400).sum(1),
        ((gap - distance) * weight).sum(1) / 125,
        (norm(ally) * weight).sum(1) / 125,
    ]

    def cue(k):
        return a[:, :, k].sum(-1), (a[:, :, k] & ~b[:, None, k]).sum(-1)

    def static(k):
        c, extra = cue(k)
        return np.c_[
            c.sum(1),
            c.max(1),
            extra.sum(1),
            (extra > 0).sum(1),
            (weight * c).sum(1),
            (weight * c).max(1),
            (weight * extra).sum(1),
            (weight * extra).max(1),
            (facing * weight * c).sum(1),
            (weight * c * norm(ally)).sum(1) / 125,
        ]

    def trajectory(k, v, shift=False):
        projected = norm(peer - (pos + v)[:, None])
        change = (now - projected) / 125
        z = []
        for cnt in cue(k):
            if shift:
                cnt = np.roll(cnt, 1, axis=1)
            value = weight * cnt * change
            z.extend(
                [
                    value.sum(1),
                    value.min(1),
                    value.max(1),
                    ((change > 0.4) & (gap < 800) & (cnt > 0)).any(1),
                    ((change < -0.4) & (gap < 800) & (cnt > 0)).any(1),
                ]
            )
        return np.column_stack(z)

    geo = np.c_[area[:, 1:11] / 10, area[:, 1] == 0, area[:, 5] > 0, spacing]
    block = dict(
        base=x[use][:, f["state"]],
        team=x[use][:, np.setdiff1d(f["total"], f["state"])],
        own=x[use][:, np.setdiff1d(f["actual"], f["total"])],
        geo=geo,
        near=static(1),
        project=trajectory(1, speed),
        wrong=trajectory(1, speed, True),
        pre=trajectory(1, old),
        fresh=trajectory(0, speed),
        stale=trajectory(3, speed),
    )
    cols = {}
    start = 0
    for name, v in block.items():
        cols[name] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    forms = dict(base=["base"], team=["base", "team"], actual=["base", "team", "own"])
    forms["geometry"] = forms["actual"] + ["geo"]
    forms["static"] = forms["geometry"] + ["near"]
    for name in ["project", "wrong", "pre", "fresh", "stale"]:
        forms[name] = forms["static"] + [name]
    forms = {k: np.concatenate([cols[c] for c in v]) for k, v in forms.items()}
    matrix = np.column_stack(list(block.values())).astype(float) / 2
    assert np.isfinite(matrix).all()
    y = targets(u)
    clear = u["allfirst"] >= 64
    label = dict(
        harm=y["harm"],
        risk=y["risk"],
        incoming=y["incoming"],
        outgoing=y["outgoing_first"],
        lost=clear & (u["death"] <= 320),
        frag=clear & (u["kill_lag"] < u["death"]),
        won=d.win.to_numpy(int)[r] == (j < 5),
    )
    t.update(
        onset=(b[:, 1] * np.arange(4)).max(1),
        silent=~b[:, 2:].any((1, 2)),
        team_step=b[:, :2].any((1, 2)) | a[:, :, :2].any((1, 2, 3)),
        old_team_step=b[:, 2:].any((1, 2)) | a[:, :, 2:].any((1, 2, 3)),
        idx=ids,
        unique=cue(1)[1].sum(1) > 0,
        toward=block["project"][:, 8] > 0,
        away=block["project"][:, 9] > 0,
    )
    matrix, spec = stronger(h, t, b, a, area, matrix, forms)
    forms.update(spec)
    return t, u, matrix, forms, label


def assess(d, h, t, u, x, f, label):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    task = np.column_stack(list(label.values()))
    p = fit(d, r, x, task, f)
    rows = []

    def scores(tag, idx, pred):
        ci = bootstrap(d, r[idx])
        for k, (taskname, y) in enumerate(label.items()):
            if tag != "all" and taskname not in ("harm", "won"):
                continue
            err = {name: (z[:, k] - y[idx]) ** 2 for name, z in pred.items()}
            for name, ref in [
                ("team", "base"),
                ("actual", "team"),
                ("geometry", "actual"),
                ("static", "geometry"),
                ("project", "static"),
                ("project", "wrong"),
                ("project", "pre"),
                ("project", "stale"),
                ("fresh", "project"),
                ("shared", "roster"),
                ("personal", "shared"),
                ("personal", "peer"),
                ("personal", "prior"),
                ("act", "personal"),
                ("act", "before"),
                ("act", "other"),
            ]:
                if tag != "all" and name not in {"project", "personal", "shared"}:
                    continue
                rows.append(
                    dict(
                        test="score",
                        scope=tag,
                        task=taskname,
                        model=name,
                        ref=ref,
                        n=idx.sum(),
                        events=y[idx].sum(),
                        rate=y[idx].mean(),
                        estimate=pred[name][:, k].mean(),
                        brier=err[name].mean(),
                        other=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )

    scores("all", r >= 0, p)
    side = r * 2 + t["j"] // 5
    allfive = np.bincount(side)[side] == 5
    assert d.groupby(["series", "demo", "round"]).seconds.apply(lambda x: x.is_monotonic_increasing).all()
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    log = np.load(OUT / "popfire-local.npz")["events"]
    has = np.isin(demo[r], demo[log[log[:, 5] == 3, 0]])
    for scope, idx in {
        "messages": has,
        "teammate_only": t["unique"] & (t["old_bins"] == 0),
        "no_ally_hurt": t["unhurt"],
        "five_quiet": allfive,
    }.items():
        scores(scope, idx, fit(d, r[idx], x[idx], task[idx], f))

    def calls(group, k, name, ix, cut):
        y = task[ix, k]
        hits = ix[y]
        if len(ix) < 15:
            return
        forecast = p[name][ix, k]
        lead = (np.minimum(u["lag"], u["outgoing"]) if k == 0 else u["first"])[hits]
        rows.append(
            dict(
                test="calls",
                scope=group,
                task=list(label)[k],
                model=name,
                n=len(ix),
                events=y.sum(),
                false=(~y).sum(),
                rate=y.mean(),
                estimate=forecast.mean(),
                cut=cut,
                miss=(u["first"][ix] > 320).sum(),
                too_soon=(u["allfirst"][ix] < 64).sum(),
                lead=np.median(lead) / 64 if len(lead) else np.nan,
                first=np.median(u["allfirst"][hits]) / 64 if len(hits) else np.nan,
                rounds=len(np.unique(seq)),
                available=len(np.unique(seq[task[:, k]])),
                seconds2=(lead >= 128).sum(),
                wins=label["won"][ix].mean(),
                **bootstrap(d, r[ix])(y - forecast),
            )
        )

    for k, levels in enumerate([[0.1, 0.15, 0.2, 0.25], [0.2, 0.3, 0.4]]):
        for name in ["base", "actual", "static", "project", "shared", "personal", "act"]:
            prob = p[name][:, k]
            for cut in levels:
                calls("round", k, name, first_call(t, seq, prob >= cut, prob), cut)
    for scope, idx in dict(first=r >= 0, toward=t["toward"], away=t["away"], reported=t["unique"]).items():
        ix = first_call(t, seq, idx, p["project"][:, 0])
        calls(scope, 0, "project", ix, 0)
    for name, cut, mask in [("project", 0.15, t["toward"]), ("personal", 0.25, r >= 0)]:
        prob = p[name][:, 0]
        ix = first_call(t, seq, prob >= cut, prob)
        for good in [True, False]:
            sub = ix[(task[ix, 0] == good) & mask[ix]]
            for z in sub[np.argsort(-prob[sub])[:2]]:
                print(
                    "case",
                    name,
                    t["idx"][z],
                    round(prob[z], 4),
                    {a: q[z].item() for a, q in t.items() if a in ("j", "r", "bins", "old_bins", "loud", "near_shot")},
                    {
                        a: q[z].item()
                        for a, q in u.items()
                        if a in ("fire", "allfirst", "lag", "outgoing", "death", "kill_lag")
                    },
                    label["won"][z],
                )
    for scope, ok in dict(five_quiet=allfive, no_ally_hurt=t["unhurt"]).items():
        for name in ["personal", "shared"]:
            prob = p[name][:, 0]
            for cut in [0.15, 0.25]:
                calls(scope, 0, name, first_call(t, seq, ok & (prob >= cut), prob), cut)
    paircheck(d, t, u, label, p, rows)
    reactions(d, h, t, label, p, rows)
    align(d, t, label, rows)
    return pd.DataFrame(rows)


def run():
    d, h = development()[:2]
    t, u, x, f, label = build(d, h)
    mates = t["j"][:, None] // 5 * 5 + np.arange(5)
    t["unhurt"] = (h[t["r"][:, None], -1, mates, 5] == 100).all(1)
    df = assess(d, h, t, u, x, f, label)
    df.to_csv(OUT / "irokoview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
