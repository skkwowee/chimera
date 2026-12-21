"""Development-only C4 carrier forecasts at routine preplant clocks.

All living holders including solo Ts. Use current and historical friendly
telemetry, public counts and personal cue estimates. No unseen opponent
positions or identities enter player predictors. Use radargrid16 routes
to the carrier's nearer site. Outside excludes current plant zone. Route
also requires <=1400 units by this proxy. Advance adds >100 units of
route progress in the last second. Quiet means no firearm discharge,
damage or sampled own potential enemy sight in the last second. A step
is anonymous in-range activity in the last half-second unaccounted for
by a friendly message in that 125ms bin per bayview16. This does not
establish audibility or response. Armed uses loaded, no reload and max
available primary/deployment wait <=1 tick, per fordview16. It can
include Zeus. Screen means another T >150 route units ahead.

Struck requires a unique source for the first opposing firearm hit on
the current holder within 192 ticks, even if the bomb changes hands.
Two simultaneous-source cases count as negatives. Help requires a
different teammate damaging that attacker by firearm 1..64 ticks after
the hit. None means struck without help. A zero doesn't imply inaction,
because responses can miss or arrive before the hit. Prior tests for
a hit on the attacker within the preceding 64 ticks strictly after
forecast. Clean also excludes prior and same-tick hits. Slower allows
128 ticks for a response. First requires incoming before outgoing.
Early endings without the event are retained. Full labels need room for
a second after the hit. Death uses any weapon within 192 ticks. Plant
is within 15 seconds. Win is eventual T victory.

Static probes extrapolate carrier movement 375ms from last 125ms speed
capped at 88 units. Reject blocked center segments. Probe 27 horizontal
points at depths 300, 700 and 1200 around current gaze. Gain requires
a point newly clear from the projected pose. Aligned means a ready ally
within 1650 of a projected visible front point, with clear ray and yaw
within 25 degrees. Front covers +/-5 degrees. No smoke, pitch, player
collisions or reachable-surface constraint. Actual uses this orientation,
old uses stale yaw, wrong takes next living escort yaw, rear reverses
yaw and unarmed ignores readiness. A passing probe cannot establish cover.

Refits exclude held teams, event and map. Ridge (brier) adds probes,
activity and steps to current movement, gear, roster and friendly spacing.
Logistic uses fixed C=.1. Direct step predicts None, equal adds matched
ally geometry, cross also interacts geometry with activity, cue, movement
and site proximity. Factor (risk_near) multiplies strike probability
by one minus conditional reply probability. Reply is fit on training
strikes with a living ally, scored on every clock and set to zero when
alone. It uses roster, readiness, carrier movement, activity, zone and
distance, escort range and readiness. Signal adds cues, aim adds sightline
proxies, constant uses training response frequency. Lean removes step
features from strike prediction. Conditional reply rows score only actual
strikes with allies, time also requires a full second remaining.
Brier gains are paired loss reductions. Local viewer NPZ contains only
cutoff features and held forecasts. Its hit is strike probability.

Rate uses eligible snapshots. Call and warn take first qualifying per
round independently per rule. Rate and call use ridge step, warn uses
the specified logistic variant. Hits on alerts are None outcomes, early
<=32 ticks, delayed >=64. Lead is median seconds to first hit on those
successes. Distance and contrast omit solo unless specified. Near and
far compare <=300 vs >600 in XYZ units. Reply is conditional on injury.
Fair/opportunity requires time, a surviving shooter and teammate at
injury and no prior/same-tick hit. Strata compare response rates on
shared strata weighted by n_near*n_far/(n_near+n_far). Count fixes
living T count. Progress adds route band, movement, quiet and CT count
above two. Time also splits on lead above 64 ticks, map fixes T count,
map and route band. Full in strata uses the fair subset only.

Separation contrasts >100 increase vs >100 decrease in distance to the
nearest currently live ally over the last second, previous uses the
second before it. Matched uses greedy nearest unused pairs across rounds
of the same demo and site, same quiet flag and similar movement, clock,
roster, cues, route and ally gap. Residual means outcome minus factor.
Intervals are pointwise series bootstraps with fixed models and weights.
Multiple exploratory comparisons, no causal or independent confirmation.
Printed examples are selected held cases. No retrospective filters in
predictors, including the opportunity check.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from defuseaudit16 import round_limits
from forkangle16 import Angles
from groveview16 import clock
from history16 import OUT, development
from rotateroute16 import bootstrap
from sight16 import clear


def source(d, h):
    inventory = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    c4 = inventory[:, -1, :5, 0] > 0
    r = np.flatnonzero(c4.any(1) & ~h[:, -1, :, 13].any(1))
    c = c4[r].argmax(1)
    assert (c4[r].sum(1) == 1).all()
    live = h[r, -1, :5, 5] > 0
    assert live[np.arange(len(r)), c].all()
    return r, c, live


def probe(d, h, r, c, live):
    cache = OUT / "havenview-rays-local.npz"
    if cache.exists():
        with np.load(cache) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["c"], c)
            return f["reach"], f["front"], f["gain"], f["angle"], f["earlier"]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -2, c]
    now = h[r, -1, :5]
    offsets = np.repeat([-90, -45, -15, -5, 0, 5, 15, 45, 90], 3)
    depth = np.tile([300, 700, 1200], 9)

    def eye(u):
        a = u[..., :3].copy()
        a[..., 2] += 64 - 18 * u[..., 11]
        return a

    dest = now[np.arange(len(r)), c]
    start = eye(dest)
    delta = dest[:, :3] - pose[:, :3]
    delta[:, 2] = 0
    length = np.linalg.norm(delta, axis=1)
    projection = delta * np.minimum(3, 88 / length.clip(min=0.1))[:, None]
    origin = eye(now)
    yaw = np.deg2rad(dest[:, 3, None] + offsets)
    rays = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=2) * depth[None, :, None]
    reach = np.zeros((len(r), 5, len(depth)), bool)
    front = np.zeros((len(r), len(depth)), bool)
    gain = np.zeros_like(front)
    angle = np.zeros_like(reach, dtype=np.float32)
    earlier = np.zeros_like(angle)
    for name, idx in d.groupby("map").indices.items():
        ids = np.flatnonzero(np.isin(r, idx))
        if not len(ids):
            continue
        scene = Angles(name, None)
        for g in np.array_split(ids, max(1, len(ids) // 2000)):
            new = start[g] + projection[g]
            valid = clear(scene.scene, start[g], new) & (length[g] > 0.5)
            new[~valid] = start[g[~valid]]
            points = new[:, None] + rays[g]

            def visible(a, z=points, scene=scene):
                return clear(
                    scene.scene, np.broadcast_to(a[:, None], z.shape).reshape(-1, 3), z.reshape(-1, 3)
                ).reshape(z.shape[:-1])

            front[g] = visible(new)
            gain[g] = front[g] & ~visible(start[g])
            for j in range(5):
                rel = points - origin[g, j, None]
                dist = np.linalg.norm(rel, axis=2)
                bearing = np.rad2deg(np.arctan2(rel[:, :, 1], rel[:, :, 0]))
                reach[g, j] = visible(origin[g, j]) & (dist < 1650) & (dist > 60) & live[g, j, None] & (c[g, None] != j)
                angle[g, j] = abs(wrap(bearing - now[g, j, 3, None]))
                earlier[g, j] = abs(wrap(bearing - h[r[g], -2, j, 3, None]))
        del scene
    np.savez_compressed(cache, r=r, c=c, reach=reach, front=front, gain=gain, angle=angle, earlier=earlier)
    return reach, front, gain, angle, earlier


def targets(d, t):
    r = t["r"]
    c = t["c"]
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    g = np.where(g == 0, 999, g)
    incoming = g[np.arange(len(r)), :, c]
    out = g[np.arange(len(r)), c].min(1)
    lag = incoming.min(1)
    source = incoming.argmin(1)
    tie = (incoming == lag[:, None]).sum(1) > 1
    struck = (lag <= 192) & ~tie
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 5] == 0) & (log[:, 6] > 0) & (log[:, 4] == 1) & (log[:, 2] >= 0) & (log[:, 3] >= 0)]
    first = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    base = np.full(first.max() + 1, len(d))
    np.minimum.at(base, first, np.arange(len(d)))
    start = clock(d)[r]
    reply = np.full((len(r), 5), 999, int)
    prior = np.zeros((len(r), 5), bool)
    death = np.load(OUT / "outcomes-local.npz")["when"][r, c]
    same = np.zeros(len(r), bool)
    for k in np.flatnonzero(struck):
        key = base[first[r[k]]]
        a, b = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, i, j = log[a:b, :4].T
        delta = tick - start[k] - lag[k]
        assert ((delta == 0) & (i == source[k]) & (j == c[k])).any()
        helper = (j == source[k]) & (i < 5) & (i != c[k])
        same[k] = (helper & (delta == 0)).any()
        earlier = helper & (delta < 0) & (delta >= -64) & (tick > start[k])
        prior[k, i[earlier]] = True
        future = helper & (delta > 0) & (delta <= 128)
        np.minimum.at(reply[k], i[future], delta[future])
    assert not ((reply <= 128) & ~t["ally"]).any()
    stop = round_limits(d)[r]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    lost = (death > 0) & (death <= 192)
    help64 = reply.min(1) <= 64
    none = struck & ~help64
    full = stop >= lag + 64
    y = dict(
        struck=struck,
        none=none,
        help=help64,
        prior=prior.any(1),
        clean=none & ~prior.any(1) & ~same,
        full=none & full,
        slower=struck & (reply.min(1) > 128),
        died=lost,
        first=struck & (lag < out),
        plant=delay <= 15,
        win=d.win.to_numpy(bool)[r],
    )
    return y, dict(lag=lag, tie=tie, death=death, reply=reply, full=full, same=same, delay=delay, stop=stop, src=source)


def design(d, h):
    r, c, live = source(d, h)
    n = len(r)
    row = np.arange(n)
    t = dict(r=r, c=c, live=live)
    ally = live & (c[:, None] != np.arange(5))
    now = h[r, -1, :5]
    carrier = now[row, c]
    count = live.sum(1)
    opp = (h[r, -1, 5:, 5] > 0).sum(1)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, c].astype(bool)
    with np.load(OUT / "radargrid-local.npz") as f:
        m = f["dist"][r, :, :, :5, 0]
    site = m[row, :, -1, c].argmin(1)
    route = m[row, site]
    alt = m[row, 1 - site, -1, c]
    gap = route[:, -1] - route[row, -1, c, None]
    advance = (route[:, -3] - route[:, -1]).clip(-250, 250) * live
    dist = route[row, -1, c]
    progress = advance[row, c]
    access = np.exp(-route[:, -1] / 700) * ally
    near = np.linalg.norm(now[:, :, :3] - carrier[:, None, :3], axis=2)
    prox = np.exp(-near / 600) * ally
    head = gap < -150
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, :5]
    loaded = (ready[:, :, 0] >= 4) & (ready[:, :, 1] > 0) & (ready[:, :, 2] == 0) & live
    with np.load(OUT / "reticleraw-local.npz") as f:
        loc = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][loc])
        u = f["x"][loc, -1, :5]
    wait = np.fmax(u[:, :, 3] / 2 - u[:, :, 0] * 64, (u[:, :, 4] - u[:, :, 0]) * 64)
    hot = loaded & (wait <= 1)
    armed = hot & ally
    z = np.load(OUT / "bayview-local.npz")
    lookup = np.full((len(d), 10), -1)
    lookup[z["r"], z["i"]] = np.arange(len(z["r"]))
    loc = lookup[r, :5]
    np.testing.assert_array_equal(loc >= 0, live)
    step = z["now"][loc] & live
    past = z["past"][loc] & live
    quiet = z["quiet"][loc] & live
    contact = ~quiet & live
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, :, :5]
    shot = fire[:, -2:].sum(1) > 0
    injury = h[r, -3, :5, 5] > now[:, :, 5]
    pace = np.linalg.norm(now[:, :, :2] - h[r, -2, :5, :2], axis=2).clip(0, 150)
    time = d.seconds.to_numpy()[r] / 100
    reach, front, gain, angle, earlier = probe(d, h, r, c, live)
    assert not (reach & ~ally[:, :, None]).any()
    center = np.repeat(np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], bool), 3)
    lead = front & center
    active = gain & center
    recent = step[row, c]
    moving = progress > 100

    def pools(val):
        return np.c_[val.sum(1), val.max(1)]

    base = np.c_[
        np.ones(n),
        time,
        time**2,
        time > 0.9,
        count,
        opp,
        count == 1,
        opp == 1,
        carrier[:, 5] / 100,
        carrier[:, 6] / 100,
        carrier[:, 7] / 5000,
        now[:, :, 5].sum(1) / 500,
        now[:, :, 7].sum(1) / 20000,
        zone,
        dist / 1500,
        alt / 1500,
        np.exp(-dist / 700),
        dist < 500,
        dist < 1400,
        pools(access),
        ((route[:, -1] <= 600) & ally).sum(1),
        pools(prox),
        (head & ally).sum(1),
        advance.sum(1) / 250,
        progress / 250,
        moving,
        pace[row, c] / 125,
        loaded[row, c],
        hot[row, c],
        armed.sum(1),
        pools(prox * armed),
        abs(carrier[:, 4]) / 45,
        np.nan_to_num(u[row, c, 9]).clip(0, 3),
    ]
    view = np.c_[
        front.mean(1),
        lead.any(1),
        lead.mean(1),
        active.any(1),
        gain.mean(1),
        active.mean(1),
        gain.any(1) * moving,
        (reach & front[:, None]).any(2).sum(1),
        (reach & front[:, None]).any(1).mean(1),
    ]
    action = np.c_[
        shot[row, c],
        injury[row, c],
        contact[row, c],
        (shot & ally).sum(1),
        (injury & ally).sum(1),
        (contact & ally).sum(1),
    ]
    cue = np.c_[
        step.sum(1),
        past.sum(1),
        recent,
        past[row, c],
        recent & quiet[row, c],
        recent & moving,
        (step & ally).any(1) & recent,
    ]

    def cover(theta, equip):
        clear = reach & (theta <= 25) & equip[:, :, None]
        safe = clear.any(1)
        seen = clear & front[:, None]
        assigned = (seen & center).any(2)
        return np.c_[
            assigned.any(1),
            assigned.sum(1),
            (safe & lead).sum(1) / lead.sum(1).clip(min=1),
            (front & ~safe).mean(1),
            (gain & ~safe).mean(1),
            (active & ~safe).any(1),
            (assigned & step).any(1),
            (assigned & contact).any(1),
            recent & assigned.any(1),
            moving & assigned.any(1),
        ]

    # Next living noncarrier, self fallback only for a sole escort.
    order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
    rotate = order[np.arange(5), ally[:, order].argmax(2)]
    wrong = angle[row[:, None], rotate]
    blocks = dict(
        base=base,
        view=view,
        action=action,
        cue=cue,
        actual=cover(angle, armed),
        old=cover(earlier, armed),
        wrong=cover(wrong, armed),
        rear=cover(180 - angle, armed),
        unarmed=cover(angle, ally),
    )
    variants = dict(
        base=["base"],
        view=["base", "view"],
        activity=["base", "view", "action"],
        step=["base", "view", "action", "cue"],
    )
    for name in ("actual", "old", "wrong", "rear", "unarmed"):
        variants[name] = variants["step"] + [name]
    pos = {}
    ncol = 0
    for name, a in blocks.items():
        pos[name] = np.arange(ncol, ncol + a.shape[1])
        ncol += a.shape[1]
    forms = {name: np.concatenate([pos[j] for j in keys]) for name, keys in variants.items()}
    t.update(
        aid_old=(reach & (earlier <= 25) & armed[:, :, None] & lead[:, None]).any(2),
        aid_wrong=(reach & (wrong <= 25) & armed[:, :, None] & lead[:, None]).any(2),
        ally=ally,
        zone=zone,
        dist=dist,
        progress=progress,
        step=recent,
        quiet=quiet[row, c],
        count=count,
        opp=opp,
        armed=hot[row, c],
        escort=armed,
        near=near,
        advance=advance,
        peer_step=step,
        peer_contact=contact,
        peer_shot=shot,
        aid=(reach & (angle <= 25) & armed[:, :, None] & lead[:, None]).any(2),
        screen=(head & ally).any(1),
        moving=moving,
        front=lead.any(1),
        opening=active.any(1),
        far=dist > 1400,
        site=site,
        aligned=blocks["actual"][:, 0].astype(bool),
        old=blocks["old"][:, 0].astype(bool),
        wrong=blocks["wrong"][:, 0].astype(bool),
    )
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    return t, x, forms


def scores(d, t, x, forms, y, rows):
    r = t["r"]
    out = ~t["zone"]
    targets = np.column_stack(list(y.values()))
    p = fit(d, r, x, targets, forms)
    attack = t["moving"] & out & (t["dist"] <= 1400)
    route = out & (t["dist"] <= 1400)
    for scope, mask in dict(
        all=r >= 0,
        outside=out,
        route=route,
        advance=attack,
        step=out & t["step"],
        quiet=out & t["quiet"],
        support=route & (t["count"] >= 3) & t["front"],
    ).items():
        ci = bootstrap(d, r[mask])
        for j, (name, answer) in enumerate(y.items()):
            err = {k: (v[mask, j] - answer[mask]) ** 2 for k, v in p.items()}
            for a, b in [
                ("view", "base"),
                ("activity", "view"),
                ("step", "activity"),
                ("actual", "step"),
                ("actual", "old"),
                ("actual", "rear"),
                ("actual", "wrong"),
                ("actual", "unarmed"),
            ]:
                if name not in ("struck", "none", "help", "died", "win", "plant") and scope not in ("all", "outside"):
                    continue
                rows.append(
                    dict(
                        score="brier",
                        scope=scope,
                        task=name,
                        model=a,
                        ref=b,
                        n=mask.sum(),
                        loss=err[a].mean(),
                        baseline=err[b].mean(),
                        rate=answer[mask].mean(),
                        estimate=p[a][mask, j].mean(),
                        **ci(err[b] - err[a]),
                    )
                )
    return p


def report(d, t, y, q, p, rows):
    r = t["r"]
    cover = t["aligned"]
    cue = t["step"]
    active = ~t["quiet"]
    helped = y["help"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    outer = ~t["zone"]
    route = outer & ~t["far"]
    risk = p["step"][:, list(y).index("none")]
    for scope, mask in dict(
        all=r >= 0,
        outside=outer,
        route=route,
        advance=route & t["moving"],
        contest=route & t["front"] & (t["count"] >= 2),
        cue=outer & cue,
    ).items():
        for label, rule in dict(
            any=r >= 0,
            cue=cue,
            silent=~cue,
            covered=cover,
            open=~cover,
            exposed=~cover & t["opening"],
            shield=cover & t["opening"],
            quiet=~active,
            active=active,
            both=cue & active,
            step_solo=cue & ~t["screen"],
            step_lead=cue & t["screen"],
            both_open=cue & active & ~cover,
            both_covered=cue & active & cover,
            step_quiet=cue & ~active,
            step_unarmed=cue & ~t["armed"],
            step_armed=cue & t["armed"],
            step_alone=cue & ~(t["peer_step"] & t["ally"]).any(1),
            shared=cue & (t["peer_step"] & t["ally"]).any(1),
            screen=t["screen"],
            leading=~t["screen"],
            go=t["moving"],
            away=t["progress"] < -100,
            no_ally=t["count"] == 1,
            alert15=risk >= 0.15,
            alert25=risk >= 0.25,
        ).items():
            eligible = np.flatnonzero(mask & rule)
            if len(eligible) < 10:
                continue
            first = eligible[np.unique(seq[eligible], return_index=True)[1]]
            for key, ii in dict(rate=eligible, call=first).items():
                n = len(ii)
                target = ii[y["none"][ii]]
                injured = ii[y["struck"][ii]]
                rows.append(
                    dict(
                        score=key,
                        scope=scope,
                        model=label,
                        n=n,
                        struck=len(injured),
                        help=helped[ii].sum(),
                        rate=y["none"][ii].mean(),
                        estimate=risk[ii].mean(),
                        miss=n - len(target),
                        hit=len(target),
                        full=y["full"][ii].sum(),
                        early=(q["lag"][target] <= 32).sum(),
                        delayed=(q["lag"][target] >= 64).sum(),
                        lead=np.median(q["lag"][target]) / 64 if len(target) else np.nan,
                        death=y["died"][ii].sum(),
                        plant=y["plant"][ii].mean(),
                        win=y["win"][ii].mean(),
                        **bootstrap(d, r[ii])(y["none"][ii].astype(float)),
                    )
                )
    return risk


def response(d, t, x, forms, y, q, rows):
    from commitjoint16 import fitlog
    from exactbridge16 import partners

    r = t["r"]
    helper = t["ally"]
    n = len(r)
    closest = np.where(helper, t["near"], 9000).min(1)
    good = t["escort"]
    near = np.exp(-t["near"] / 500) * helper
    ready = near * good
    step = t["peer_step"] & helper
    engaged = t["peer_contact"] & helper
    close = closest < 600
    state = np.c_[t["count"], t["opp"], t["zone"], t["dist"] / 1500, t["moving"], t["armed"], ~t["quiet"]]
    geometry = np.c_[close, near.max(1), near.sum(1), ready.max(1), ready.sum(1), t["screen"]]
    cues = np.c_[t["step"], step.sum(1), engaged.sum(1), (step * near).max(1), (engaged * near).max(1)]
    baseline = np.c_[state, geometry, cues]

    def watch(a):
        return np.c_[a.any(1), a.sum(1), (a * near).max(1), (a & step).any(1), (a & engaged).any(1)]

    arm = t["count"] >= 2
    condi = dict(
        state=state,
        near=np.c_[state, geometry],
        signal=baseline,
        aim=np.c_[baseline, watch(t["aid"])],
        old=np.c_[baseline, watch(t["aid_old"])],
        wrong=np.c_[baseline, watch(t["aid_wrong"])],
    )
    # One carrier model per outcome with strict holdouts. Zero ally response when alone.
    direct = dict(
        bare=x[:, forms["base"]], action=x[:, forms["activity"]], step=x[:, forms["step"]], aim=x[:, forms["actual"]]
    )
    # Match all conditional geometry in a direct fit and add interaction controls.
    direct["equal"] = np.c_[direct["step"], geometry]
    direct["cross"] = np.c_[
        direct["equal"],
        geometry * (~t["quiet"])[:, None],
        geometry * t["step"][:, None],
        geometry * t["moving"][:, None],
        geometry * (~t["far"])[:, None],
    ]
    resp = {name: np.zeros(n) for name in condi}
    p = {name: np.zeros(n) for name in direct}
    action_hit = np.zeros(n)
    constant = np.zeros(n)
    danger = np.zeros(n)
    cover = np.zeros(n)
    seen = np.zeros(n, int)
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demos, return_index=True, return_inverse=True)
    for a, b in partners(d, r[ix], 0, "both", True):
        tr = np.flatnonzero(a[g])
        te = np.flatnonzero(b[g])
        seen[te] += 1
        tr2 = tr[y["struck"][tr] & arm[tr]]
        for name, v in direct.items():
            p[name][te] = fitlog(v[tr], y["none"][tr], c=0.1).predict_proba(v[te])[:, 1]
        constant[te] = y["help"][tr2].mean() * arm[te]
        v = direct["action"]
        action_hit[te] = fitlog(v[tr], y["struck"][tr], c=0.1).predict_proba(v[te])[:, 1]
        v = direct["step"]
        danger[te] = fitlog(v[tr], y["struck"][tr], c=0.1).predict_proba(v[te])[:, 1]
        cover[te] = fitlog(v[tr], y["help"][tr], c=0.1).predict_proba(v[te])[:, 1]
        for name, v in condi.items():
            resp[name][te] = fitlog(v[tr2], y["help"][tr2], c=0.1).predict_proba(v[te])[:, 1] * arm[te]
    assert (seen == 1).all()
    outer = ~t["zone"]
    route = outer & ~t["far"]
    splits = dict(
        all=r >= 0,
        outer=outer,
        route=route,
        advance=route & t["moving"],
        allies=outer & arm,
        solo=outer & ~arm,
        two=route & (t["count"] >= 3),
        cue=outer & t["step"],
        quiet=outer & t["quiet"],
        early=outer & ~t["quiet"],
    )
    for key, mask in splits.items():
        outcomes = {}
        d0 = {**p, **{"risk_" + name: danger * (1 - v) for name, v in resp.items()}}
        d0.update(lean=action_hit * (1 - resp["near"]), constant=danger * (1 - constant))
        pairs = [
            ("risk_near", "equal"),
            ("risk_near", "cross"),
            ("risk_near", "action"),
            ("risk_near", "constant"),
            ("risk_near", "risk_state"),
            ("risk_near", "lean"),
            ("lean", "action"),
            ("action", "bare"),
            ("step", "action"),
            ("aim", "step"),
            ("risk_near", "step"),
            ("risk_signal", "step"),
            ("risk_aim", "step"),
            ("risk_aim", "risk_signal"),
        ]
        outcomes["none"] = mask, y["none"], d0, pairs
        h0 = {"direct": cover, **{name: danger * v for name, v in resp.items()}}
        outcomes["help"] = (
            mask,
            y["help"],
            h0,
            [("near", "direct"), ("signal", "direct"), ("aim", "signal"), ("aim", "direct")],
        )
        for name, have in [("reply", r >= 0), ("time", q["full"])]:
            outcomes[name] = (
                mask & arm & y["struck"] & have,
                y["help"],
                resp,
                [("near", "state"), ("signal", "near"), ("aim", "signal"), ("aim", "old"), ("aim", "wrong")],
            )
        for target, (k, label, models, comps) in outcomes.items():
            if k.sum() < 40:
                continue
            ci = bootstrap(d, r[k])
            err = {a: (b[k] - label[k]) ** 2 for a, b in models.items()}
            for a, b in comps:
                rows.append(
                    dict(
                        score="logistic",
                        scope=key,
                        task=target,
                        model=a,
                        ref=b,
                        n=k.sum(),
                        rate=label[k].mean(),
                        estimate=models[a][k].mean(),
                        loss=err[a].mean(),
                        baseline=err[b].mean(),
                        **ci(err[b] - err[a]),
                    )
                )
    return dict(
        direct=p["step"],
        lean=action_hit * (1 - resp["near"]),
        cross=p["cross"],
        plain=p["action"],
        hit=danger,
        reply=resp["near"],
        factor=danger * (1 - resp["near"]),
        closest=closest,
    )


def review(d, h, t, y, q, v, rows):
    r = t["r"]
    c = t["c"]
    pos = h[r, -3, :5, :3]
    old = np.linalg.norm(pos - pos[np.arange(len(r)), c, None], axis=2)
    prior = np.where(t["ally"], old, 9000).min(1)
    near = v["closest"]
    arm = np.where(t["escort"], t["near"], 9000).min(1)
    outer = ~t["zone"]
    ally = t["count"] >= 2
    area = outer & ~t["far"]
    push = area & t["moving"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    gap = near - prior
    close = near <= 300
    far = near > 600
    # Diagnostics for a full one-second opportunity to reply, labels only.
    dead = np.load(OUT / "outcomes-local.npz")["when"][r]
    dead = np.where(dead == 0, 9999, dead)
    remaining = (dead[:, :5] > q["lag"][:, None]) & t["ally"]
    shooter = dead[np.arange(len(r)), q["src"]]
    fair = q["full"] & remaining.any(1) & (shooter > q["lag"]) & ~q["same"] & ~y["prior"]
    contrasts(d, h, t, v, y, fair, rows)
    strata(d, t, y, q, v, fair, rows)
    for key, base in dict(
        outside=outer, route=area, advance=push, cue=outer & t["step"], active=outer & ~t["quiet"]
    ).items():
        for name, m in dict(
            all=ally,
            closest=close,
            distant=far,
            medium=~close & ~far,
            alone=~ally,
            ready=arm <= 300,
            no_ready=arm > 600,
            was_near=prior <= 300,
            was_far=prior > 600,
            leaving=gap > 100,
            together=gap < -100,
            covered=t["aligned"],
            uncovered=~t["aligned"],
            lead=~t["screen"],
            behind=t["screen"],
            shared=t["step"] & (t["peer_step"] & t["ally"]).any(1),
            solo_step=t["step"] & ~(t["peer_step"] & t["ally"]).any(1),
        ).items():
            use = base & m
            if name != "alone":
                use = use & ally
            if use.sum() < 30:
                continue
            injured = use & y["struck"]
            ok = injured & fair
            rows.append(
                dict(
                    score="distance",
                    scope=key,
                    model=name,
                    n=use.sum(),
                    struck=injured.sum(),
                    help=y["help"][injured].sum(),
                    rate=y["none"][use].mean(),
                    estimate=v["factor"][use].mean(),
                    reply=y["help"][injured].mean() if injured.any() else np.nan,
                    expected=v["reply"][injured].mean() if injured.any() else np.nan,
                    fair=ok.sum(),
                    answered=y["help"][ok].sum(),
                    win=y["win"][use].mean(),
                    plant=y["plant"][use].mean(),
                    **bootstrap(d, r[use])(y["none"][use].astype(float)),
                )
            )
        for model in ("direct", "factor", "lean", "cross", "plain"):
            for cutoff in (0.15, 0.25, 0.40):
                eligible = np.flatnonzero(base & (v[model] >= cutoff))
                a = eligible[np.unique(seq[eligible], return_index=True)[1]]
                if len(a) < 10:
                    continue
                ok = y["none"][a]
                delays = q["lag"][a[ok]]
                rows.append(
                    dict(
                        score="warn",
                        scope=key,
                        model=model,
                        cutoff=cutoff,
                        n=len(a),
                        rate=ok.mean(),
                        estimate=v[model][a].mean(),
                        miss=(~ok).sum(),
                        hit=ok.sum(),
                        struck=y["struck"][a].sum(),
                        help=y["help"][a].sum(),
                        death=y["died"][a].sum(),
                        win=y["win"][a].mean(),
                        plant=y["plant"][a].mean(),
                        full=y["full"][a].sum(),
                        lead=np.median(delays) / 64 if len(delays) else np.nan,
                        delayed=(delays >= 64).sum(),
                        early=(delays <= 32).sum(),
                        **bootstrap(d, r[a])(ok.astype(float)),
                    )
                )
    for key, base in dict(outer=outer, route=area, advance=push).items():
        eligible = np.flatnonzero(base & (v["factor"] >= 0.25))
        a = eligible[np.unique(seq[eligible], return_index=True)[1]]
        for name, m in dict(
            hit=y["none"] & fair & (q["lag"] >= 48), miss=~y["struck"] & ally, help=y["help"] & fair
        ).items():
            b = a[m[a]]
            if len(b):
                ix = b[v["factor"][b].argmax()]
                print(
                    "example",
                    key,
                    name,
                    r[ix],
                    c[ix],
                    d["map"].iloc[r[ix]],
                    d["round"].iloc[r[ix]],
                    d.seconds.iloc[r[ix]],
                    t["step"][ix],
                    t["quiet"][ix],
                    v["hit"][ix],
                    v["reply"][ix],
                    v["factor"][ix],
                    t["dist"][ix],
                    near[ix],
                    t["progress"][ix],
                    q["lag"][ix],
                    q["reply"][ix].min(),
                    q["death"][ix],
                    q["delay"][ix],
                    y["win"][ix],
                    flush=True,
                )


def contrasts(d, h, t, v, y, fair, rows):
    r = t["r"]
    c = t["c"]
    eligible = ~t["zone"] & (t["count"] >= 2)
    route = eligible & ~t["far"]
    gap = v["closest"]

    def old(j):
        a = h[r, j, :5, :3]
        return np.where(t["ally"], np.linalg.norm(a - a[np.arange(len(r)), c, None], axis=2), 9000).min(1)

    before = old(-3)
    earlier = old(-5)
    change = gap - before
    delta = before - earlier
    group = pd.factorize(d.series.to_numpy()[r])[0]
    m = group.max() + 1
    draw = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 5000)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]

    def detail(a, val):
        mass = draw @ np.bincount(group[a], minlength=m)
        scores = draw @ np.bincount(group[a], val[a], minlength=m)
        return val[a].mean(), scores / np.where(mass > 0, mass, np.nan)

    for scope, mask in dict(
        outer=eligible, route=route, advance=route & t["moving"], cue=route & t["step"], quiet=route & t["quiet"]
    ).items():
        for name, a, b in [
            ("distance", gap <= 300, gap > 600),
            ("separating", change > 100, change < -100),
            ("previous", delta > 100, delta < -100),
            (
                "intermediate",
                (change > 100) & (gap <= 600) & (gap >= 150),
                (change < -100) & (gap <= 600) & (gap >= 150),
            ),
        ]:
            for key, label, use in [
                ("none", y["none"], mask),
                ("hurt", y["struck"], mask),
                ("win", y["win"], mask),
                ("residual", y["none"] - v["factor"], mask),
                ("reply", y["help"], mask & y["struck"]),
                ("opportunity", y["help"], mask & y["struck"] & fair),
            ]:
                first = a & use
                second = b & use
                if min(first.sum(), second.sum()) < 15:
                    continue
                left, aa = detail(first, label.astype(float))
                right, bb = detail(second, label.astype(float))
                lo, hi = np.nanquantile(aa - bb, [0.025, 0.975])
                rows.append(
                    dict(
                        score="contrast",
                        scope=scope,
                        task=key,
                        model=name,
                        n=first.sum(),
                        n_other=second.sum(),
                        rate=left,
                        other=right,
                        gain=left - right,
                        low=lo,
                        high=hi,
                    )
                )
    for scope, mask in dict(outer=eligible, route=route, advance=route & t["moving"]).items():
        target = mask & (abs(change) > 100)
        # Match within demo and site, same activity, similar C4 position along route, clock and current teammate gap.
        groups = d.iloc[r].reset_index(drop=True).groupby(["series", "demo"]).indices
        pairs = []
        clock = d.seconds.to_numpy()[r]
        for ix in groups.values():
            left = ix[(target & (change > 0))[ix]]
            right = ix[(target & (change < 0))[ix]]
            a, b = left[:, None], right[None, :]
            ok = (seq[a] != seq[b]) & (t["site"][a] == t["site"][b]) & (t["quiet"][a] == t["quiet"][b])
            ok &= (
                (abs(gap[a] - gap[b]) <= 250)
                & (abs(t["dist"][a] - t["dist"][b]) <= 500)
                & (abs(clock[a] - clock[b]) <= 35)
            )
            ok &= (abs(t["count"][a] - t["count"][b]) <= 1) & (abs(t["opp"][a] - t["opp"][b]) <= 1)
            j, k = np.where(ok)
            u, w = left[j], right[k]
            cost = (
                abs(gap[u] - gap[w]) / 250
                + abs(clock[u] - clock[w]) / 35
                + abs(t["dist"][u] - t["dist"][w]) / 500
                + abs(t["progress"][u] - t["progress"][w]) / 200
                + (t["step"][u] != t["step"][w])
            )
            seen = set()
            for i in np.argsort(cost, kind="stable"):
                if u[i] in seen or w[i] in seen:
                    continue
                seen.update((u[i], w[i]))
                pairs.append((u[i], w[i]))
        if len(pairs) < 10:
            continue
        a, b = np.array(pairs).T
        ci = bootstrap(d, r[a])
        for key, label in dict(
            none=y["none"], hurt=y["struck"], win=y["win"], risk=v["factor"], residual=y["none"] - v["factor"]
        ).items():
            rows.append(
                dict(
                    score="matched",
                    scope=scope,
                    task=key,
                    model="separating",
                    n=len(a),
                    rate=label[a].mean(),
                    other=label[b].mean(),
                    **ci(label[a].astype(float) - label[b]),
                )
            )


def strata(d, t, y, q, v, fair, rows):
    # Descriptive comparisons on injuries, not prospective features.
    r = t["r"]
    near = v["closest"] <= 300
    far = v["closest"] > 600
    take = ~t["zone"] & (t["count"] >= 2) & y["struck"] & (near | far)
    group = pd.factorize(d.series.to_numpy()[r])[0]
    n = group.max() + 1
    draw = np.random.default_rng(16).multinomial(n, np.ones(n) / n, 5000)

    def category(vals):
        return np.unique(np.column_stack(vals), axis=0, return_inverse=True)[1]

    size = t["count"]
    site = ~t["far"]
    active = ~t["quiet"]
    cts = t["opp"] > 2
    for scope, subset in dict(outside=take, route=take & site, full=take & fair).items():
        for name, key in dict(
            count=size,
            progress=category([size, site, t["moving"], active, cts]),
            time=category([size, site, t["moving"], active, cts, q["lag"] > 64]),
            map=category([size, site, pd.factorize(d["map"].to_numpy()[r])[0]]),
        ).items():
            u = np.bincount(key[subset & near], minlength=key.max() + 1)
            w = np.bincount(key[subset & far], minlength=key.max() + 1)
            mass = u * w / (u + w).clip(min=1)
            ok = subset & (mass[key] > 0)
            a = ok & near
            b = ok & far

            def effect(k, count, key=key, mass=mass):
                weight = mass[key[k]] / count[key[k]]
                num = np.bincount(group[k], weight * y["help"][k], minlength=n)
                den = np.bincount(group[k], weight, minlength=n)
                return num.sum() / den.sum(), (draw @ num) / (draw @ den).clip(min=0.0001)

            left, ba = effect(a, u)
            right, bb = effect(b, w)
            lo, hi = np.quantile(ba - bb, [0.025, 0.975])
            rows.append(
                dict(
                    score="strata",
                    scope=scope,
                    task="reply",
                    model=name,
                    n=a.sum(),
                    n_other=b.sum(),
                    rate=left,
                    other=right,
                    gain=left - right,
                    low=lo,
                    high=hi,
                )
            )


def main():
    d, h = development()[:2]
    t, x, forms = design(d, h)
    y, q = targets(d, t)
    rows = []
    p = scores(d, t, x, forms, y, rows)
    report(d, t, y, q, p, rows)
    v = response(d, t, x, forms, y, q, rows)
    review(d, h, t, y, q, v, rows)
    fields = [
        "r",
        "c",
        "dist",
        "zone",
        "moving",
        "step",
        "quiet",
        "count",
        "armed",
        "aligned",
        "screen",
        "progress",
        "opp",
        "opening",
        "front",
    ]
    np.savez_compressed(OUT / "havenview-local.npz", **{key: t[key] for key in fields}, **v)
    pd.DataFrame(rows).to_csv(OUT / "havenview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
