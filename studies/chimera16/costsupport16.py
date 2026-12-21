"""Can a particular living ally cover the victim of the next firearm hit?

Development preplant anchors. Conditional study: the future first shooter
and victim define the question, except in the prospective calls audit. Predict with frozen
history and geometry only. No training or evaluation on later holdouts.
Sampled sight, discharge and step-radius events do not establish receipt
by a player. Neither conditional coverage nor observed replies identify
causal effects of a proposed tactic.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from defuseaudit16 import round_limits
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from startcover16 import bootstrap


def cohort(h):
    with np.load(OUT / "edgeboard-labels-local.npz") as z:
        anchors, top, time = z["r"], z["top"], z["time"]
    np.testing.assert_array_equal(anchors, np.flatnonzero(~h[:, -1, :, 13].any(1)))
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    direct = gun[anchors][:, I, J]
    np.testing.assert_array_equal(np.where((direct > 0) & (direct <= 192), direct, 193), time)
    unique = top.sum(1) == 1
    a, k = np.where(top & unique[:, None])
    r = anchors[a]
    i, j = I[k], J[k]
    ally = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    live = h[r, -1, :, 5] > 0
    ix = np.arange(len(r))[:, None]
    keep = live[ix, ally]
    assert live[np.arange(len(r)), i].all() and live[np.arange(len(r)), j].all()
    return dict(a=a, k=k, r=r, i=i, j=j, ally=ally, keep=keep, anchors=anchors, unique=unique)


def outcomes(d, h, m):
    """Labels only. Focal t 1..192; all return times relative to t.

    First directed hits suffice because the focal edge uniquely precedes
    every possible firearm reply. Death-to-trade time is restricted to the
    measured t + 128 horizon. No follow-up past round end. Count short and
    early-decided rounds as observed, never require a future survivor.
    """
    r, i, j, ally, keep = [m[key] for key in ("r", "i", "j", "ally", "keep")]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]

    def timing(v):
        return np.where(v > 0, v, 999).astype(int)

    z = r[:, None]
    t = gun[r, i, j].astype(int)
    assert ((t > 0) & (t <= 192)).all()
    delay = timing(gun[z, ally, i[:, None]]) - t[:, None]
    taken = timing(gun[z, i[:, None], ally]) - t[:, None]
    assert (delay > 0).all() and (taken > 0).all()
    response = delay <= 128
    assert not (response & ~keep).any()
    with np.load(OUT / "outcomes-local.npz") as g:
        when = timing(g["when"])
        who = g["who"]
    stop = round_limits(d)[r]
    assert (t <= stop).all()
    victim = when[r, j] - t
    shooter = when[r, i] - t
    died = (victim >= 0) & (victim <= 64) & (who[r, j] == i) & (shooter > victim)
    # A trade ends with an opposing live teammate killing the attacker,
    # strictly after that attacker's kill, within 2s of the first injury.
    helper = who[r, i]
    trade = died & (shooter <= 128) & (helper >= 0) & (helper // 5 == j // 5) & (helper != j)
    trade &= when[r, helper.clip(min=0)] > when[r, i]
    traded = (ally == helper[:, None]) & trade[:, None]
    assert not (traded & ~keep).any()
    current = timing(gun[r, j, i]) - t
    assert (current > 0).all()
    first = delay.min(1)
    fast = first <= 32
    clean = response & (delay < taken) & (delay < current[:, None])
    tags = dict(response=response, clean=clean, trade=traded, taken=taken <= 128, delayed=response & (delay >= 32))
    return dict(
        t=t,
        delay=delay,
        fast=fast,
        first=first,
        short=stop - t < 128,
        died=died,
        lethal=died & (victim == 0),
        counter=current <= 128,
        shooter=shooter,
        **tags,
    )


def scene(h):
    """Shared geometry for conditional fits and selection denominators."""
    with np.load(OUT / "pastview-local.npz") as z:
        view = z["possible"]
        flash = z["flash"][:, -1]
        smoke = z["smoke"][:, -1]
    with np.load(OUT / "startcover-local.npz") as z:
        left = z["lines"][..., :4]
        shifts = z["shifts"]
    with np.load(OUT / "edgecross-local.npz") as z:
        back = z["lines"]
        np.testing.assert_array_equal(z["shifts"], shifts)
    kit = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (kit[..., 0] >= 4) & (kit[..., 1] > 0) & (kit[..., 2] == 0) & (flash <= 0)
    x = h[:, -1]
    live = x[..., 5] > 0
    aim = np.exp(-degrees(x) / 20)
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1)
    return dict(
        x=x,
        ready=ready,
        live=live,
        aim=aim,
        near=np.exp(-gap / 900),
        gap=gap,
        view=view,
        smoke=smoke,
        left=left,
        back=back,
        shifts=shifts,
        wall=np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3),
        shoot=np.load(OUT / "fireclock-local.npz")["counts"].any(1),
        projected=np.load(OUT / "projectray-local.npy", mmap_mode="r")[:, :, :, 0, 1],
    )


def positions(z, r, i, j, k):
    """A victim j can be shot from i's shifted eye while helper k has
    a line to the same shifted i. A mirrored endpoint tests alignment
    holding each side's marginal set of opportunities unchanged.
    """
    out = z["left"][r, i, j]
    toward = z["back"][r, i, k]
    common = out & toward
    mirror = out & toward[:, ::-1]
    return out.any(1), toward.any(1), common.any(1), mirror.any(1)


def design(d, h, m, z):
    from gapfresh16 import rotate

    b, c = np.where(m["keep"])
    r, i, j = [m[name][b] for name in ("r", "i", "j")]
    k = m["ally"][b, c]
    x = z["x"]
    count = z["live"].reshape(len(h), 2, 5).sum(2)
    side = j // 5
    gap = z["gap"]
    near = z["near"]
    seen = z["view"][:, -1]
    aim = z["aim"]
    wall = z["wall"]
    current = z["ready"][r, k]
    gun = z["shoot"][r, k]
    activity = z["shoot"][r, i] | z["shoot"][r, j]
    available = seen[r, k, i] & current
    sight = seen[r, k, i]
    previous = z["view"][r, -5:-1, k, i].any(1)
    time = d.seconds.to_numpy()[r] / 115
    exposure = seen[r, i, j]
    direct = near[r, i, j]
    lead = aim[r, k, i]
    reverse = aim[r, i, k]
    past = h[:, -1].copy()
    past[..., 3:5] = h[:, -3, :, 3:5]
    lag = np.exp(-degrees(past) / 20)
    prev = lag[r, k, i]
    distance = near[r, k, i]
    proximity = near[r, k, j]
    speed = np.linalg.norm(x[..., :3] - h[:, -2, :, :3], axis=2).clip(max=125) / 125
    d1 = x[r, k, :2] - x[r, i, :2]
    d2 = x[r, j, :2] - x[r, i, :2]
    arc = np.abs((np.arctan2(d1[:, 1], d1[:, 0]) - np.arctan2(d2[:, 1], d2[:, 0]) + np.pi) % (2 * np.pi) - np.pi)
    # Existing fight controls use only history through the forecast.
    setup = np.c_[
        time,
        side,
        count[r, side] / 5,
        count[r, 1 - side] / 5,
        x[r, j, 5] / 100,
        x[r, i, 5] / 100,
        direct,
        aim[r, i, j],
        aim[r, j, i],
        activity,
        exposure,
        z["projected"][r, i, j],
        wall[r, i, j],
    ]
    base = np.c_[setup, proximity, proximity**2, x[r, k, 5] / 100, x[r, k, 7] / 5000, speed[r, k], gun, current]
    range_model = np.c_[base, distance, distance**2, distance * proximity, arc / np.pi, arc < 0.25]
    physical = np.c_[range_model, wall[r, k, i], z["smoke"][r, k, i], sight, available, previous, seen[r, i, k]]
    orient = np.c_[lead, reverse, lead * distance, lead * available]
    look = np.c_[physical, orient]
    vel = z["projected"][r, k, i]
    tilt = z["left"][r, k, i].any(1)
    free, incoming, shared, mirror = positions(z, r, i, j, k)
    paths = np.c_[
        look, vel, vel * lead, tilt, tilt * lead, free, incoming, incoming * lead, incoming & free, free & tilt
    ]

    def coupled(marker):
        return np.c_[marker, marker * lead, marker * distance * current]

    forms = dict(
        near=base,
        range=range_model,
        physical=physical,
        look=look,
        lag=np.c_[physical, prev, lag[r, i, k], prev * distance, prev * available],
        independent=paths,
        common=np.c_[paths, coupled(shared)],
        mirror=np.c_[paths, coupled(mirror)],
    )
    rival = rotate(z["live"])[r, i]
    # Reassign just the shooter identity in the candidate lines. Preserve
    # original victim, helper state, original edge and all range controls.
    fake = z["aim"][r, k, rival]
    forms["wrong"] = np.c_[
        range_model,
        wall[r, k, rival],
        z["smoke"][r, k, rival],
        seen[r, k, rival],
        seen[r, k, rival] & current,
        z["view"][r, -5:-1, k, rival].any(1),
        seen[r, rival, k],
        fake,
        aim[r, rival, k],
        fake * distance,
        fake * seen[r, k, rival] * current,
    ]
    assert forms["wrong"].shape == look.shape
    # Preserve candidate identity, current sight, range and shooter.
    # Substitute a different living helper's angles at k's position.
    alternatives = m["ally"][b]
    alt = m["keep"][b] & (alternatives != k[:, None])
    cost = abs(speed[r[:, None], alternatives] - speed[r, k, None])
    pick = np.where(alt, cost, 999).argmin(1)
    actor = np.where(alt.any(1), alternatives[np.arange(len(r)), pick], k)
    mix = x[r, actor]
    source = x[r, k, :3].copy()
    source[:, 2] += 64 - 18 * x[r, k, 11]
    target = x[r, i, :3].copy()
    target[:, 2] += 45 - 14 * x[r, i, 11]
    yaw, pitch = np.deg2rad(mix[:, 3:5]).T
    direction = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    cosine = ((target - source) * direction).sum(1) / np.linalg.norm(target - source, axis=1).clip(min=1)
    other = np.exp(-np.rad2deg(np.arccos(cosine.clip(-1, 1))) / 20)
    assert ((actor == k) == ~alt.any(1)).all()
    forms.update(
        shooter=np.c_[physical, reverse],
        helper=np.c_[physical, lead, lead * distance, lead * available],
        donor=np.c_[physical, other, reverse, other * distance, other * available],
        prior_aim=np.c_[physical, prev, reverse, prev * distance, prev * available],
    )
    # Reachable helper response at a common shifted shooter location
    # can be correlated with a developing duel. Check pre-contact steps
    # and gunfire directed at the area before using shared endpoints.
    from gapvoice16 import steps

    sound = np.load(OUT / "demosound-local.npz")["events"]
    reach = steps(h, m["r"], sound[m["r"], -4:, :, 1])
    primed = (reach[b, :, i, k] > 0).any(1)
    revstep = (reach[b, :, k, i] > 0).any(1)
    own = z["shoot"][r, i]
    forms["cues"] = np.c_[
        look, primed, revstep, own, lead * primed, lead * own, primed * (lead - prev), own * (lead - prev)
    ]
    known = previous | gun | sight
    return forms, dict(
        enemy_range=gap[r, k, i],
        primed=primed,
        source_shot=own,
        b=b,
        c=c,
        r=r,
        k=k,
        proximity=proximity,
        distance=distance,
        lead=lead,
        arc=arc,
        gun=gun,
        sight=sight,
        current=current,
        available=available,
        previous=previous,
        known=known,
        support=sight & current,
        face=lead * distance,
        near=proximity,
        shared=shared,
        mirror=mirror,
        independent=free & incoming,
        vel=vel,
        swapped=i != rival,
        gap=gap[r, k, j],
        clear=wall[r, k, i] & ~z["smoke"][r, k, i],
    )


def scores(d, q, y, forms):
    """One response probability per helper, conditional on the initial edge.

    Exclude both teams, event and map for each held prediction. Hold
    regularization fixed across controls. Earliest pressure information
    never includes the actual contact time.
    """
    from sklearn.linear_model import LogisticRegression

    x, back = np.unique(q["r"], return_inverse=True)
    n = len(load_forecasts()[0])
    out = {k: np.full(len(back), np.nan) for k in forms}
    for a, b in partners(d, x, n, "both", True):
        tr = a[back]
        te = b[back]
        for key, v in forms.items():
            clf = LogisticRegression(C=0.5, solver="newton-cholesky", tol=1.0e-6, max_iter=50)
            clf.fit(v[tr], y[tr])
            assert clf.n_iter_.max() < 50 and np.isnan(out[key][te]).all()
            out[key][te] = clf.predict_proba(v[te])[:, 1]
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def evaluate(d, m, t, q, bank, label):
    b, c = q["b"], q["c"]
    n = len(load_forecasts()[0])
    y = t[label][b, c]
    refs = dict(
        near="near",
        range="near",
        physical="range",
        look="physical",
        lag="physical",
        independent="look",
        common="independent",
        mirror="independent",
        wrong="range",
        helper="physical",
        shooter="physical",
        donor="physical",
        prior_aim="physical",
        cues="look",
    )
    scopes = dict(
        all=b >= 0,
        core=q["r"] < n,
        extra=q["r"] >= n,
        early=t["t"][b] <= 32,
        late=t["t"][b] >= 64,
        quiet=~q["known"],
        hidden=~q["sight"],
        overlap=q["independent"],
        four_plus=m["keep"].sum(1)[b] >= 3,
        full_time=~t["short"][b],
        swappable=q["swapped"],
        multiple=m["keep"].sum(1)[b] > 1,
        step=q["primed"],
        fired=q["source_shot"],
    )
    for scope, z in scopes.items():
        compare = bootstrap(d.series.to_numpy()[q["r"][z]])
        loss = {k: (v[z] - y[z]) ** 2 for k, v in bank.items()}
        for model, v in loss.items():
            if scope != "all" and (
                label != "response" or model not in ("physical", "look", "helper", "shooter", "donor", "cues")
            ):
                continue
            ref = refs[model]
            actual = compare(v - loss["look"])
            shared = compare(v - loss["common"])
            yield dict(
                task=label,
                scope=scope,
                model=model,
                ref=ref,
                n=z.sum(),
                events=len(np.unique(b[z])),
                hits=y[z].sum(),
                rate=y[z].mean(),
                mean=bank[model][z].mean(),
                brier=v.mean(),
                **compare(loss[ref] - v),
                look_gain=actual["gain"],
                look_low=actual["low"],
                look_high=actual["high"],
                common_gain=shared["gain"],
                common_low=shared["low"],
                common_high=shared["high"],
            )


def ranking(d, m, t, q, bank):
    """Top candidate comparisons. Never filter on a successful reply."""
    b, c = q["b"], q["c"]
    full = m["keep"]

    def pick(value):
        space = np.full(full.shape, -np.inf)
        space[b, c] = value
        return space.argmax(1)

    candidates = {key: pick(p) for key, p in bank.items()}
    candidates.update(nearest=pick(q["near"]), angle=pick(q["face"]), gun_ready=pick(q["support"] + q["face"]))
    prior = np.zeros_like(full)
    prior[b, c] = q["known"]
    joint = np.zeros_like(full)
    joint[b, c] = q["shared"]
    masks = dict(
        all=full.any(1),
        choice=full.sum(1) > 1,
        blind=(full.sum(1) > 1) & ~prior.any(1),
        early=(full.sum(1) > 1) & (t["t"] <= 32),
        late=(full.sum(1) > 1) & (t["t"] >= 64),
        overlap=(full.sum(1) > 1) & joint.any(1),
    )
    for scope, mask in masks.items():
        rows = np.flatnonzero(mask)
        compare = bootstrap(d.series.to_numpy()[m["r"][rows]])
        baseline = candidates["nearest"][rows]
        base = t["response"][rows, baseline]
        for name, chosen in candidates.items():
            k = chosen[rows]
            assert full[rows, k].all()
            response = t["response"][rows, k]
            urgency = t["delay"][rows, k]
            yield dict(
                task="pick",
                scope=scope,
                model=name,
                ref="nearest",
                n=len(rows),
                hits=response.sum(),
                rate=response.mean(),
                returns=t["response"][rows].any(1).sum(),
                correct_fast=(urgency <= 32).sum(),
                correct_slow=((urgency > 32) & response).sum(),
                first=(response & (urgency == t["first"][rows])).sum(),
                clean=t["clean"][rows, k].sum(),
                traded=t["trade"][rows, k].sum(),
                different=(baseline != k).sum(),
                **compare(response.astype(int) - base),
            )


def diagnostics(d, m, t, q):
    b, c = q["b"], q["c"]
    for scope, use in dict(
        all=b >= 0,
        core=q["r"] < len(load_forecasts()[0]),
        late=t["t"][b] >= 64,
        quiet=~q["known"],
        lethal=t["lethal"][b],
        fulltime=~t["short"][b],
    ).items():
        for group, mask in dict(
            all=b >= 0,
            ready=q["current"],
            clear=q["clear"],
            visible=q["sight"],
            covered=q["available"],
            other=~q["available"],
            common=q["shared"],
            alternative=q["independent"] & ~q["shared"],
            projected=q["vel"],
            shared_only=q["shared"] & ~q["vel"] & ~q["clear"],
            near=q["gap"] < 250,
            near_covered=(q["gap"] < 250) & q["available"],
            near_other=(q["gap"] < 250) & ~q["available"],
        ).items():
            z = use & mask
            if not z.any():
                continue
            a, k = b[z], c[z]
            answer = t["response"][a, k]
            yield dict(
                task="audit",
                scope=scope,
                model=group,
                n=len(a),
                events=len(np.unique(a)),
                hits=answer.sum(),
                rate=answer.mean(),
                clean=t["clean"][a, k].sum(),
                returned_late=t["delayed"][a, k].sum(),
                traded=t["trade"][a, k].sum(),
                short=t["short"][a].sum(),
                injured=t["taken"][a, k].sum(),
                age=t["t"][a].mean(),
                lethal=t["lethal"][a].sum(),
                gap=q["gap"][z].mean(),
            )


def selection(h, m, t, q, z):
    """Compare pre-selection opportunities to conditional return rates.

    Population is (window, i shooter, j victim, k other teammate) before
    any outcome is known. Count each triple once, including games with no
    gun hit. The selected set is only the unique first edge. Joint masses
    here measure base rates, never an out-of-fold live forecasting metric.
    """
    anchored = m["anchors"]
    first = np.full((len(h),), -1)
    first[m["r"]] = np.arange(len(m["r"]))
    tallies = {}
    for anchor in np.array_split(anchored, 20):
        a, pair = np.where(z["live"][anchor][:, I] & z["live"][anchor][:, J])
        v = J[pair]
        r = anchor[a]
        ally = v[:, None] // 5 * 5 + (v[:, None] + np.arange(1, 5)) % 5
        s, c = np.where(z["live"][r[:, None], ally])
        k = ally[s, c]
        i, j, r = I[pair[s]], v[s], r[s]
        seen = z["view"][r, -1, k, i]
        covered = seen & z["ready"][r, k]
        ready = z["ready"][r, k]
        angle = z["aim"][r, k, i] > np.exp(-0.75)
        hidden = ~seen & ready
        nearby = z["gap"][r, k, j] < 250
        free, incoming, same, mirror = positions(z, r, i, j, k)
        b = first[r]
        initial = (b >= 0) & (m["i"][b] == i) & (m["j"][b] == j)
        reply = initial & t["response"][b, c]
        trade = initial & t["trade"][b, c]
        for key, v in dict(
            all=r >= 0,
            covered=covered,
            no_cover=~covered,
            front=covered & angle,
            nearby=nearby,
            covered_near=covered & nearby,
            common=same,
            mirror=mirror,
            independent=free & incoming,
            disjoint=free & incoming & ~same,
            hidden=hidden,
            hidden_aim=hidden & angle,
            hidden_off=hidden & ~angle,
        ).items():
            tally = tallies.setdefault(key, np.zeros(4, int))
            tally += np.array([v.sum(), (initial & v).sum(), (reply & v).sum(), (trade & v).sum()])
    assert tallies["all"][1] == len(q["b"]) and tallies["all"][2] == t["response"].sum()
    assert tallies["covered"][1] == q["available"].sum() and tallies["common"][1] == q["shared"].sum()
    for key, (n, chosen, reply, trade) in tallies.items():
        yield dict(
            task="selection",
            scope="all",
            model=key,
            n=n,
            events=chosen,
            hits=reply,
            traded=trade,
            rate=chosen / n,
            joint=reply / n,
            conditional=reply / chosen if chosen else np.nan,
        )


def within(d, m, t, q):
    """Paired comparisons within the same prospective fight.

    Choose the best aligned candidate and the nearest other ally with
    equal readiness and similar distances to victim and shooter. Test
    candidates without recent sight or own fire in a
    separate sensitivity. No observed return determines eligibility.
    """
    b, c = q["b"], q["c"]

    def panel(value):
        out = np.zeros(m["keep"].shape, dtype=value.dtype)
        out[b, c] = value
        return out

    gap = panel(q["gap"])
    angle = panel(q["lead"])
    enemy_range = panel(q["enemy_range"])
    mask = m["keep"]
    ready = panel(q["current"])
    for scope, z in dict(
        all=mask,
        quiet=mask & ~panel(q["known"]),
        early=mask & (t["t"][:, None] <= 32),
        late=mask & (t["t"][:, None] >= 64),
    ).items():
        rows = np.arange(len(z))
        best = np.where(z, angle, -1).argmax(1)
        dv = abs(gap - gap[rows, best, None])
        di = abs(enemy_range - enemy_range[rows, best, None])
        usable = z & (ready == ready[rows, best, None]) & (dv <= 200) & (di <= 200)
        usable &= angle[rows, best, None] - angle >= 0.2
        other = np.where(usable, dv + di, np.inf).argmin(1)
        a = np.flatnonzero(usable.any(1))
        if not len(a):
            continue
        compare = bootstrap(d.series.to_numpy()[m["r"][a]])
        for name, target in dict(
            response=t["response"], trade=t["trade"], clean=t["clean"], proximity=gap, range=enemy_range, aim=angle
        ).items():
            left = target[a, best[a]]
            right = target[a, other[a]]
            yield dict(
                task="within",
                scope=scope,
                model=name,
                n=len(a),
                rate=left.mean(),
                alternative=right.mean(),
                **compare(left.astype(float) - right),
            )


def calls(d, m, t, z):
    """First qualifying geometry per round. At that instant, nominate
    shooter and victim by aim and distance among eligible covered pairs.
    Name the most aligned potential covering helper, or the nearest ally
    to that same victim as a control. Keep incorrect first edges as misses.
    """
    groups = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    labels = np.full(len(d), -1)
    labels[m["r"]] = np.arange(len(m["r"]))
    rows = m["anchors"]
    slot, edge = np.where(z["live"][rows][:, I] & z["live"][rows][:, J])
    r = rows[slot]
    i, j = I[edge], J[edge]
    sight = z["view"][:, -1]
    lateral = z["left"][r, i, j].any(1)
    visible = sight[r, i, j]
    trained = z["ready"][r, i] & (lateral | visible)
    r, i, j, lateral, visible = [v[trained] for v in (r, i, j, lateral, visible)]
    ally = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    a = r[:, None]
    valid = z["live"][a, ally]
    shooter = i[:, None]
    current = sight[a, ally, shooter]
    common = (z["left"][r, i, j][:, None, :] & z["back"][a, shooter, ally]).any(2)
    mask = z["ready"][a, ally] & valid
    gap = z["gap"][a, ally, j[:, None]]
    near = z["near"][a, ally, shooter]
    helper_aim = z["aim"][a, ally, shooter]
    score = z["aim"][r, i, j] * z["near"][r, i, j]
    choice = np.where(valid, gap, np.inf).argmin(1)
    for scope, has in dict(
        current=visible[:, None] & current,
        shared=common,
        hidden=common & ~visible[:, None] & ~current,
        any_line=common | (visible[:, None] & current),
    ).items():
        eligible = mask & has
        ix = np.flatnonzero(eligible.any(1))
        rd = groups[r]
        order = ix[np.lexsort((-score[ix], d.seconds.to_numpy()[r[ix]], rd[ix]))]
        idx = order[np.unique(rd[order], return_index=True)[1]]
        best = np.where(eligible, near * helper_aim, -1).argmax(1)
        b = labels[r[idx]]
        good = (b >= 0) & (m["i"][b] == i[idx]) & (m["j"][b] == j[idx])
        compare = bootstrap(d.series.to_numpy()[r[idx]])
        reference = good & t["response"][b, choice[idx]]
        for name, helper in dict(cover=best, closest=choice).items():
            k = helper[idx]
            resp = good & t["response"][b, k]
            kill = good & t["trade"][b, k]
            yield dict(
                task="call",
                scope=scope,
                model=name,
                ref="closest",
                n=len(idx),
                opportunities=np.unique(groups[rows]).size,
                events=good.sum(),
                hits=resp.sum(),
                rate=resp.mean(),
                conditional=resp.sum() / good.sum() if good.any() else np.nan,
                late=(good & (t["t"][b] >= 64)).sum(),
                late_hit=(resp & (t["t"][b] >= 64)).sum(),
                first=(resp & (t["delay"][b, k] == t["first"][b])).sum(),
                traded=kill.sum(),
                different=(k != choice[idx]).sum(),
                **compare(resp.astype(int) - reference),
            )


def main():
    d, h, _, _ = development()
    m = cohort(h)
    t = outcomes(d, h, m)
    z = scene(h)
    forms, q = design(d, h, m, z)
    rows = [*diagnostics(d, m, t, q), *within(d, m, t, q), *selection(h, m, t, q, z), *calls(d, m, t, z)]
    for label in ("response", "trade"):
        use = (
            forms
            if label == "response"
            else {
                k: v
                for k, v in forms.items()
                if k
                in ("near", "range", "physical", "look", "independent", "common", "wrong", "helper", "shooter", "donor")
            }
        )
        bank = scores(d, q, t[label][q["b"], q["c"]], use)
        rows.extend(evaluate(d, m, t, q, bank, label))
        if label == "response":
            rows.extend(ranking(d, m, t, q, bank))
        print(label, flush=True)
    table = pd.DataFrame(rows)
    table.round(9).to_csv(OUT / "costsupport.csv", index=False)
    print(
        table.query("scope=='all' and task in ['trade','response']")[
            ["task", "model", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
