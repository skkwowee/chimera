"""Preselect two opponents before an aim switch. Development only.

Sample four half-second intervals ending at or before each regular
pause. A is the best horizontally aligned live enemy within 1600 units
and 20 degrees at the start. B is the closest other live enemy within
1600, off-axis by at least 25 degrees and separated from A by 30 or
more. B is outside the receiver's potential sight at that instant.
Candidates depend only on the start. Static bearing switch means the
receiver's heading ends closer to B than A, and within 20 degrees of
B's original direction. A dead receiver has no switch.

All timeline inputs use the end of the specified tick. Latest steps
in a 32-tick bin are tested against the reported radius using a linear
listener position interpolated to the message. Weapon fire is a proxy
without a radius. Neither establishes human perception. The starting
cue bin ends at the start. The lag control uses the preceding bin.
Wrong substitutes another living enemy, preferring someone other than
A. Actual and rotated cues retain the same geometry of A and B.

At the end of the interval, among surviving triads, predict whether the
receiver's first opposing firearm damage exchange over the next 128
ticks involves B. Competing contacts, ambiguous same-tick ownership,
round termination, and silence all count as failures. Only the pair
diagnostic conditions on a unique exchange with A or B. Earlier frames
within the pause history are selected by reaching a regular pause.
The final-frame sensitivity forecasts damage from the pause itself.
The historical switch test remains retrospective even in that subset.
Use clipped ridge probabilities holding out both teams, map and event.
Positive gain means lower Brier, except paired_* rows which report
mean signed differences between source and alternative. Series
intervals condition on held forecasts and are pointwise across many
exploratory comparisons. Raw rates are per observation and can repeat
in a round. First in the paired test uses the earliest eligible clock
per round, with ties by receiver slot.
"""

import numpy as np
import pandas as pd
from crestclock16 import step_bin
from exactbridge16 import partners
from focalcue16 import events
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None].clip(min=1)


def face(x):
    phi = np.deg2rad(x[..., 3])
    return np.stack([np.cos(phi), np.sin(phi)], -1)


def dot(a, b):
    return (a * b).sum(-1)


def lock(v):
    return np.exp(20 * (v.clip(-1, 1) - 1))


def candidates(h, seen):
    frames = []
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    for k in range(4, 8):
        x = h[:, k]
        live = x[:, :, 5] > 0
        rel = x[:, None, :, :3] - x[:, :, None, :3]
        dist = norm(rel)
        bearing = unit(rel[..., :2])
        cosine = dot(face(x)[:, :, None], bearing)
        eligible = live[:, :, None] & live[:, None] & enemy
        focus = eligible & (dist <= 1600) & (cosine >= np.cos(np.deg2rad(20)))
        r, i = np.where(focus.any(-1))
        a = np.where(focus, cosine, -10).argmax(-1)[r, i]
        sep = dot(bearing[r, i], bearing[r, i, a][:, None])
        second = (
            eligible[r, i]
            & (dist[r, i] <= 1600)
            & ~seen[r, k, i]
            & (sep <= np.cos(np.deg2rad(30)))
            & (cosine[r, i] <= np.cos(np.deg2rad(25)))
        )
        b = np.where(second, dist[r, i], np.inf).argmin(-1)
        v = second.any(1)
        extra = eligible[r, i] & (np.arange(10) != b[:, None]) & (np.arange(10) != a[:, None])
        c = np.where(extra.any(1), np.where(extra, dist[r, i], np.inf).argmin(-1), a)
        frames.append(np.c_[r[v], np.full(v.sum(), k), i[v], a[v], b[v], c[v]])
    return np.concatenate(frames).T


def labels(d, r, k, i, a, b):
    # Include all five opponents as competing exchanges.
    side = 5 * (1 - i // 5)
    other = side[:, None] + np.arange(5)
    expanded = events(d, np.repeat(r, 5), np.repeat(k + 1, 5), np.repeat(i, 5), other.ravel())
    delay = expanded["lag"].reshape(-1, 5)
    first = delay.min(1)
    unique = ((first[:, None] == delay).sum(1) == 1) & (first <= 128)
    who = delay.argmin(1) + side
    source = unique & (who == b)
    original = unique & (who == a)
    dealt = expanded["side"].reshape(-1, 5)[np.arange(len(r)), b - side]
    prior = expanded["prior"].reshape(-1, 5)
    return dict(
        first=first,
        who=np.where(unique, who, -1),
        source=source,
        original=original,
        dealt=dealt,
        prior_matrix=prior,
        prior_b=prior[np.arange(len(r)), b - side],
        prior_a=prior[np.arange(len(r)), a - side],
    )


def design(d, h):
    h = h[:, -9:]
    past = dict(np.load(OUT / "pastview-local.npz"))
    seen = past["possible"]
    wall = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    state = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    sound = np.load(OUT / "demosound-local.npz")
    step = sound["events"][:, :, :, 1]
    r, k, i, a, b, c = candidates(h, seen)
    t = events(d, r, k, i, b)
    # Keep switches before any intervening damage in the denominator.
    prior = t["prior"]
    x = h[r, k, i]
    u = h[r, k + 1, i]
    live = (u[:, 5] > 0) & (h[r, k + 1, a, 5] > 0) & (h[r, k + 1, b, 5] > 0)

    def axis(j):
        return unit(h[r, k, j, :2] - x[:, :2])

    first, second = axis(a), axis(b)
    forward = face(x)
    end = face(u)
    later_a = dot(end, first)
    later_b = dot(end, second)
    switch = (later_b > later_a) & (later_b >= np.cos(np.deg2rad(20))) & (u[:, 5] > 0)

    def gear(g, j):
        typ, ammo, loading = state[r, g - 4, j].T
        return np.c_[
            (typ >= 4) & (ammo > 0) & (loading == 0),
            typ == 4,
            loading > 0,
            past["flash"][r, g, j] > 0,
            h[r, g, j, 5] / 100,
            h[r, g, j, 7] / 4500,
        ]

    def geometry(g, j):
        me = h[r, g, i]
        enemy = h[r, g, j]
        delta = enemy[:, :3] - me[:, :3]
        v = unit(delta[:, :2])
        near = np.exp(-norm(delta) / 700)
        mine = dot(face(me), v)
        theirs = dot(face(enemy), -v)
        hard = wall[r, g, i, j].any(1)
        can = seen[r, g, i, j]
        other = seen[r, g, j, i]
        return np.c_[
            mine,
            theirs,
            lock(mine),
            lock(theirs),
            near,
            near**2,
            hard,
            can,
            other,
            can * lock(mine),
            other * lock(theirs),
            hard * near,
            near * lock(theirs),
            past["smoke"][r, g, i, j],
            gear(g, j),
        ]

    def moving(g, j):
        v = (h[r, g, j, :2] - h[r, g - 1, j, :2]) / 125
        return np.c_[norm(v), dot(v, first), dot(v, second), norm(v) < 0.10]

    def cues(j, age):
        msg = step[r, step_bin(k - age), j]
        fraction = msg[:, 1, None] / 32
        pos = (1 - fraction) * h[r, k - age, i, :3] + fraction * h[r, k - age - 1, i, :3]
        hear = (msg[:, 0] > 0) & (norm(pos - msg[:, 3:6]) <= msg[:, 2])
        shot = t["guns"](j, 32 * age) > 0
        return np.c_[hear, shot]

    previous = face(h[r, k - 1, i])
    firing = t["guns"](i, 0) > 0
    other = cues(a, 0)
    direct = cues(b, 0)
    lag = cues(b, 1)
    false = cues(c, 0)
    toward = dot(forward - previous, second)
    common = np.c_[
        np.ones(len(r)),
        i >= 5,
        gear(k, i),
        geometry(k, a),
        geometry(k, b),
        moving(k, i),
        moving(k, a),
        moving(k, b),
        dot(first, second),
        dot(previous, first),
        dot(previous, second),
        toward,
        abs(toward),
        seen[r, k - 1, i, b],
        seen[r, k - 1, b, i],
        firing,
        other,
        prior <= 32,
    ]

    def expand(cue):
        return np.c_[cue, cue * dot(forward, second)[:, None], cue * seen[r, k, b, i, None], cue * toward[:, None]]

    actual = expand(direct)
    # Model choice never changes who qualifies at the start.
    before = dict(
        geometry=common,
        step=expand(direct[:, 0:1]),
        gun=expand(direct[:, 1:2]),
        actual=actual,
        lag=expand(lag),
        wrong=expand(false),
    )
    future = labels(d, r, k, i, a, b)
    recent = np.load(OUT / "fireclock-local.npz")["counts"]
    visible = np.c_[
        gear(k + 1, i),
        geometry(k + 1, a),
        geometry(k + 1, b),
        moving(k + 1, i),
        moving(k + 1, a),
        moving(k + 1, b),
        recent[r, k - 4, i] > 0,
        recent[r, k - 4, a] > 0,
        recent[r, k - 4, b] > 0,
        future["prior_b"] < 32,
        future["prior_a"] < 32,
    ]

    def signature(start, end):
        toward_b = dot(end, second)
        toward_a = dot(end, first)
        flipped = (toward_b > toward_a) & (toward_b >= np.cos(np.deg2rad(20)))
        return np.c_[
            flipped,
            toward_b - toward_a,
            toward_b - dot(start, second),
            toward_a - dot(start, first),
            lock(toward_b),
            lock(toward_a),
            flipped[:, None] * direct,
        ]

    from gapfresh16 import rotate

    friend = rotate(h[r, k + 1, :, 5] > 0)[np.arange(len(r)), i]

    def follower(j):
        pre = face(h[r, k, j])
        post = face(h[r, k + 1, j])
        cosine = dot(pre, post)
        sine = pre[:, 0] * post[:, 1] - pre[:, 1] * post[:, 0]
        other = forward * cosine[:, None] + np.c_[-forward[:, 1], forward[:, 0]] * sine[:, None]
        return signature(forward, other)

    transition = dict(change=signature(forward, end), earlier=signature(previous, forward), peer=follower(friend))
    assert (transition["change"][live, 0] == switch[live]).all()
    flags = dict(
        r=r,
        k=k,
        i=i,
        a=a,
        b=b,
        c=c,
        live=live,
        switch=switch,
        step=direct[:, 0],
        gun=direct[:, 1],
        previous=lag,
        distinct=(friend != i) & (c != a),
        prior=prior,
        untouched=(future["prior_b"] >= 32) & (future["prior_a"] >= 32),
        available=sound["available"][r],
        unobserved=~seen[r, k + 1, i, b] & ~seen[r, k + 1, b, i],
        observed=seen[r, k + 1, i, b],
        **future,
    )
    return flags, before, visible, transition


def audit(t):
    # Independent positive-HP parser at the regular anchors.
    use = t["live"] & (t["k"] == 7)
    r, i = [t[key][use] for key in ("r", "i")]
    enemies = 5 * (1 - i[:, None] // 5) + np.arange(5)
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    x = gun[r[:, None], i[:, None], enemies]
    y = gun[r[:, None], enemies, i[:, None]]
    lag = np.minimum(np.where(x > 0, x, 999), np.where(y > 0, y, 999))
    first = lag.min(1)
    np.testing.assert_array_equal(first.clip(max=129), t["first"][use].clip(max=129))
    unique = ((lag == first[:, None]).sum(1) == 1) & (first <= 128)
    slot = lag.argmin(1) + enemies[:, 0]
    for field, name in [("source", "b"), ("original", "a")]:
        np.testing.assert_array_equal(t[field][use], unique & (slot == t[name][use]))


def designs(before, visible, transition):
    xs = []
    cols = {}
    count = 0
    for key, x in {**before, "current": visible, **transition}.items():
        cols[key] = np.arange(x.shape[1]) + count
        count += x.shape[1]
        xs.append(x)
    base = cols["geometry"]
    pre = {k: np.r_[base, cols[k]] for k in ("actual", "wrong", "lag", "step", "gun")}
    pre["geometry"] = base
    current = np.r_[base, cols["current"]]
    common = np.r_[current, cols["actual"]]
    post = dict(
        current=current,
        context=common,
        no_prior=np.r_[0, cols["current"]],
        prior=pre["actual"],
        raw=np.r_[common, cols["change"][:6]],
        **{k: np.r_[common, cols[k]] for k in ("change", "earlier", "peer")},
    )
    return np.column_stack(xs), pre, post


def ridge(d, r, x, y, forms):
    # Ridge linear probability models. Reuse per-demo sufficient statistics
    # only within each training fold. Scores clip to the unit interval.
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_inverse=True, return_index=True)
    blocks = [np.flatnonzero(g == j) for j in range(len(ix))]
    folds = list(partners(d, r[ix], 0, "both", True))
    np.testing.assert_array_equal(sum(test.astype(int) for _, test in folds), np.ones(len(ix)))
    gram = np.stack([x[q].T @ x[q] for q in blocks])
    goal = np.stack([x[q].T @ y[q].astype(float) for q in blocks])
    pred = {k: np.zeros(len(r)) for k in forms}
    for train, test in folds:
        select = np.concatenate([blocks[j] for j in np.flatnonzero(test)])
        stat = gram[train].sum(0)
        cov = goal[train].sum(0)
        for name, cols in forms.items():
            reg = np.eye(len(cols)) * 20
            reg[0, 0] = 0
            coef = np.linalg.solve(stat[np.ix_(cols, cols)] + reg, cov[cols])
            pred[name][select] = (x[np.ix_(select, cols)] @ coef).clip(0, 1)
    return pred


def score(d, t, task, use, pred, y):
    rows = []
    is_turn = task == "switch"
    scopes = dict(
        all_rows=use,
        anchor=use & (t["k"] == 7),
        step=use & t["step"] & t["available"],
        fire=use & t["gun"],
        distinct=use & t["distinct"],
        fresh_step=use & t["step"] & ~t["previous"][:, 0] & ~t["gun"] & t["available"],
        fresh_fire=use & t["gun"] & ~t["previous"][:, 1],
    )
    tests = [("actual", m) for m in ("geometry", "wrong", "lag", "step", "gun")]
    if not is_turn:
        scopes.update(
            hidden=use & t["unobserved"] & t["untouched"],
            changed=use & t["switch"],
            hidden_change=use & t["switch"] & t["unobserved"] & t["untouched"],
            held_hidden=use & ~t["switch"] & t["unobserved"] & t["untouched"],
        )
        tests = [
            ("context", "prior"),
            ("context", "current"),
            ("current", "no_prior"),
            ("change", "context"),
            ("change", "raw"),
            ("change", "earlier"),
            ("change", "peer"),
        ]
    for label, sel in scopes.items():
        if sel.sum() < 50:
            continue
        f = sel[use]
        r = t["r"][sel]
        truth = y[sel]
        compare = bootstrap(d, r)
        for name, ref in tests:
            p, q = pred[name][f], pred[ref][f]
            old, loss = (q - truth) ** 2, (p - truth) ** 2
            rows.append(
                dict(
                    task=task,
                    scope=label,
                    model=name,
                    ref=ref,
                    n=len(r),
                    windows=len(np.unique(r)),
                    events=truth.sum(),
                    rate=truth.mean(),
                    estimate=p.mean(),
                    baseline=q.mean(),
                    brier=loss.mean(),
                    base=old.mean(),
                    **compare(old - loss),
                )
            )
    return rows


def paired(d, h, t):
    """Same actor and time, B vs an equally eligible angular alternative C.

    Keep B as selected and add the closest other qualifying opponent
    at least 40 degrees from B. The 20-degree switch cones cannot overlap.
    Exactly one of B and C supplied the cue. Difference in switch rates
    or in subsequent first-contact rates is signed toward that source.
    In clean both are unseen at the prior sample as well, neither sees
    the receiver at start, the receiver has not fired or lost health
    since the previous sample, and both opponents had silent prior
    bins for the respective cue type. Quiet_end is a retrospective
    check on no mutual potential sight through the end. All denominators
    retain neither turns and other contacts. An identical event may be
    observed from several actors, or from overlapping windows.
    Team_clear adds no teammate sight of B or C in the two samples.
    Strict_end also excludes observer gunfire, health loss and team
    sight of B or C by the next sample and requires all four alive.
    These checks cannot exclude visibility between samples. Turned,
    opposite and neither contact rows require all four live at the
    contact forecast. Their hidden subsets additionally require no
    end mutual sight with B or C and no receiver HP loss. Prior,
    early and later measure signed cosine improvements over intervals
    before the cue bin, during it and after it. Paired step comparisons
    exclude a discharge by either B or C in the cue bin. Preset picks
    roles before the firing interval after a silent bin. Preset_strict
    requires all four alive through the later sample, no team sight at
    four sample instants and no receiver shots or health loss in either
    the firing interval or the following half second.
    """
    h = h[:, -9:]
    r, k, i, a, b = [t[name] for name in ("r", "k", "i", "a", "b")]
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    pre = h[r, k, i]
    q = np.arange(len(i))
    to = unit(h[r, k, :, :2] - pre[:, None, :2])
    dist = norm(h[r, k, :, :3] - pre[:, None, :3])
    angle = np.rad2deg(np.arccos(dot(face(pre)[:, None], to).clip(-1, 1)))
    ok = (np.arange(10)[None, :] // 5 != i[:, None] // 5) & (h[r, k, :, 5] > 0) & ~seen[r, k, i]
    ok &= (
        (dist <= 1600)
        & (angle >= 25)
        & (dot(to, to[q, a][:, None]) <= np.cos(np.deg2rad(30)))
        & (dot(to, to[q, b][:, None]) < np.cos(np.deg2rad(40)))
    )
    c = np.where(ok, dist, 1e7).argmin(1)
    valid = ok.any(1)
    assert (dist[q, b][valid] <= dist[q, c][valid] + 0.01).all()
    timing = events(d, r, k, i, b)
    actor_quiet = (timing["guns"](i, 0) == 0) & (h[r, k - 1, i, 5] == pre[:, 5])
    prev = h[r, k - 1, i]
    older = h[r, k - 2, i]
    late = h[r, k + 1, i]
    msg = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]

    def opponent(j):
        u = to[q, j]
        change = (
            (dot(face(late), u) >= np.cos(np.deg2rad(20)))
            & (late[:, 5] > 0)
            & (dot(face(late), u) > dot(face(late), to[q, a]))
        )
        # Pretrend ends before the cue bin, measured with the same
        # frozen bearings used for the future turn.
        prior = dot(face(prev) - face(older), u)
        early = dot(face(pre) - face(prev), u)
        later = dot(face(late) - face(pre), u) * (late[:, 5] > 0)
        hidden = ~seen[r, k - 1, i, j] & ~seen[r, k, j, i]
        still = ~seen[r, k + 1, i, j] & ~seen[r, k + 1, j, i]

        def heard(age):
            m = msg[r, step_bin(k - age), j]
            f = m[:, 1, None] / 32
            pos = h[r, k - age, i, :3] * (1 - f) + h[r, k - age - 1, i, :3] * f
            return (m[:, 0] > 0) & (norm(pos - m[:, 3:6]) <= m[:, 2])

        return dict(
            change=change,
            prior=prior,
            early=early,
            later=later,
            hidden=hidden,
            still=still,
            step=heard(0),
            old_step=heard(1),
            fire=timing["guns"](j, 0) > 0,
            old_fire=timing["guns"](j, 32) > 0,
            contact=t["who"] == j,
        )

    alive = t["live"] & (h[r, k + 1, c, 5] > 0)
    team = np.arange(10) // 5 == i[:, None] // 5

    def team_view(j, g):
        return (seen[r, g, :, j] & team).any(1)

    clear_start = ~(team_view(b, k) | team_view(c, k) | team_view(b, k - 1) | team_view(c, k - 1))
    remained = ~(team_view(b, k + 1) | team_view(c, k + 1)) & (late[:, 5] == pre[:, 5]) & (timing["guns"](i, -32) == 0)
    round_id = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    when = timing["time"]

    left = opponent(b)
    right = opponent(c)
    np.testing.assert_array_equal(left["change"][valid], t["switch"][valid])
    assert not (valid & left["change"] & right["change"]).any()
    rows = []
    # Re-select roles BEFORE either candidate shoots. This retrospective
    # timing test conditions on a cue in the *next* bin. It is never
    # included as a predictor. Compare turn rates at the end of that
    # bin and a half-second later, retaining the identical candidates.
    lead_b = timing["guns"](b, -32) > 0
    lead_c = timing["guns"](c, -32) > 0
    preset = valid & (k <= 6) & ~left["fire"] & ~right["fire"] & (lead_b != lead_c)
    later_frame = np.minimum(k + 2, 8)
    last = h[r, later_frame, i]
    all_live = (
        (last[:, 5] > 0) & (h[r, later_frame, a, 5] > 0) & (h[r, later_frame, b, 5] > 0) & (h[r, later_frame, c, 5] > 0)
    )
    no_sight = clear_start & remained & ~team_view(b, later_frame) & ~team_view(c, later_frame)
    strict = preset & no_sight & all_live & (last[:, 5] == pre[:, 5]) & (timing["guns"](i, -64) == 0)

    def turned(j, frame):
        toward = dot(face(frame), to[q, j])
        return ((toward >= np.cos(np.deg2rad(20))) & (toward > dot(face(frame), to[q, a])) & (frame[:, 5] > 0)).astype(
            float
        )

    for scope, mask in dict(preset=preset, preset_strict=strict).items():
        for stage, frame in [("during", late), ("after", last)]:
            g = turned(b, frame)
            v = turned(c, frame)
            p = np.where(lead_b, g, v)[mask]
            w = np.where(lead_b, v, g)[mask]
            rows.append(
                dict(
                    task="paired_" + stage,
                    scope=scope,
                    model="fire",
                    ref="other",
                    n=len(p),
                    windows=len(np.unique(r[mask])),
                    events=p.sum(),
                    rate=p.mean(),
                    other=w.mean(),
                    other_events=w.sum(),
                    **bootstrap(d, r[mask])(p - w),
                )
            )
    for cue in ("fire", "step"):
        source = left[cue]
        one = valid & (source != right[cue])
        if cue == "step":
            one &= t["available"] & ~left["fire"] & ~right["fire"]
        onset = one & ~left["old_" + cue] & ~right["old_" + cue]
        clean = onset & actor_quiet & left["hidden"] & right["hidden"]
        later = clean & left["still"] & right["still"] & alive
        matched = (abs(angle[q, b] - angle[q, c]) < 30) & (dist[q, c] - dist[q, b] < 500)
        chronological = np.flatnonzero(one)
        chronological = chronological[np.argsort(when[chronological], kind="stable")]
        chosen = chronological[np.unique(round_id[chronological], return_index=True)[1]]
        controls = dict(
            paired=one,
            first=np.isin(q, chosen),
            team_clear=clean & clear_start,
            strict_end=later & clear_start & remained,
            nearer=one & source,
            farther=one & ~source,
            similar=one & matched,
            anchor=one & (k == 7),
            onset=onset,
            clean=clean,
            quiet_end=later,
        )
        if cue == "step":
            controls["inside"] = one & (dist[q, c] <= 1100)

        def values(name, left=left, right=right, source=source):
            return np.where(source, left[name], right[name]), np.where(source, right[name], left[name])

        moved, other = values("change")
        controls["turned"] = one & moved & alive
        controls["opposite"] = one & other & alive
        controls["neither"] = one & ~moved & ~other & alive
        controls["hidden_turned"] = one & moved & alive & left["still"] & right["still"] & (late[:, 5] == pre[:, 5])
        controls["hidden_neither"] = (
            one & ~moved & ~other & alive & left["still"] & right["still"] & (late[:, 5] == pre[:, 5])
        )
        for scope, mask in controls.items():
            if mask.sum() < 40:
                continue
            compare = bootstrap(d, r[mask])
            for target in ("change", "prior", "early", "later", "contact"):
                if (
                    scope in ("turned", "opposite", "neither", "hidden_turned", "hidden_neither")
                    and target != "contact"
                ):
                    continue
                p, w = values(target)
                # Contact labels start at the end of the response interval.
                p = p[mask].astype(float)
                w = w[mask].astype(float)
                rows.append(
                    dict(
                        task="paired_" + target,
                        scope=scope,
                        model=cue,
                        ref="other",
                        n=len(p),
                        windows=len(np.unique(r[mask])),
                        events=p.sum() if target in ("change", "contact") else np.nan,
                        rate=p.mean(),
                        other=w.mean(),
                        other_events=w.sum() if target in ("change", "contact") else np.nan,
                        **compare(p - w),
                    )
                )
    return rows


def main():
    d, h = development()[:2]
    t, b, v, e = design(d, h)
    audit(t)
    x, pre, post = designs(b, v, e)
    del b, v, e
    rows = []
    for task, use, forms, y in [
        ("switch", t["r"] >= 0, pre, t["switch"]),
        ("first_b", t["live"], post, t["source"]),
        ("b_vs_a", t["live"] & (t["source"] | t["original"]), post, t["source"]),
    ]:
        bank = ridge(d, t["r"][use], x[use], y[use], forms)
        rows.extend(score(d, t, task, use, bank, y))
        print(task, use.sum(), flush=True)
    rows.extend(paired(d, h, t))
    pd.DataFrame(rows).to_csv(OUT / "prismcue.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
