"""Advance warning of personal firearm activity in preplant development replays.

All living slots j eligible at sampled preplant pauses if no sampled enemy
on screen at 0, .5 or 1s ago, no HP decline over the second and no personal
firearm discharge at ages 0..63 ticks. Public and friendly telemetry assumed.
Screen presence is a replay estimate using map rays, nominal view, scope,
smoke and flash proxies. No unseen enemy geometry or identity enters a
forecast. Outgoing damage history can be private. Keep those observations
in the primary study, appending the 611 otherwise eligible clocks to preserve
local example indices. Strict and fresh refits use no personal shot or prior
opposing damage either way since freeze as a diagnostic. Initial requires
100 HP and no personal firearm discharge since freeze. No future filter.

Personal activity means j firing a gun or exchanging positive opposing
firearm HP damage in either direction. Soon is any such event in ticks
1..320 from the pause, short is 1..63. Risk predicts clean activity at
ticks 64..320 with no earlier own firearm discharge, opposing damage either
way, opposing kill or death. Half substitutes a 32-tick lead. Harm requires
clean activity involving opposing firearm damage within five seconds.
The horizon never restarts. A shot need not involve an opponent. Other
players may already be fighting. Round ends without event are failures.
Earlier events include shots even if repeated later. All kill and death
counts in alert rows are among clean successes, using any weapon. Incoming
or outgoing requires the corresponding strictly first direction of opposing
firearm damage. Exact ties count as neither.

State adds friendly context and gun activity to personal motion, equipment,
HP, flash and public roster. Quiet adds anonymous wide-radius nonstep pulses
without a friendly match from Isleview. Total adds counts of occupied step
bins across living teammates including j. Actual adds j's unmatched step
counts in the most recent two half-seconds. Use Marshview's anonymous
125ms occupancy without friendly pulses in the same bin. Prior substitutes
earlier counts from one second before, peer uses nearest living teammate or
zeros if alone. Full includes sub-bin timing and mix adds pairwise flag
interactions. Missing messages count as absent. Sound proxies cannot establish
perception, hearing or intent. Geometry separately tests 8 Hz own movement
and static map exposure probes from Mapopen. Turn interacts earlier step
count with current movement and projected lines. Stale substitutes previous
movement and opposite projection. Refit sound excludes both demos lacking
step messages from train and test, never using availability as an input.

All refits exclude both test teams, map and event. Conditional models use
training cases only, applied prospectively. Given_timely estimates clean
given soon. Other conditional targets use clean opportunities except
given_direction, which estimates incoming first among strict directional
damage cases. Factor multiplies soon by given_timely. Factor_harm also
multiplies by given_harm. Separate clipped ridge scores need not add to one.
Brier gain positive favors named model. Series bootstrap intervals hold
scores and cutoffs fixed, with no multiplicity adjustment.

Calls take first qualifying clock per round or player-round with highest
triggering score then lowest slot on ties. Events, rate and estimate refer
to clean activity and predicted risk, selected to the triggering score.
Miss counts no activity, false includes any non-clean case. Lead is median
seconds on success. Budget sets cutoffs from held score distributions for
retrospective equal-volume comparisons. Capture compares event counts per
budget, resampling round-level score differences by series and scaling by
rounds per alert. Calibration gain is observed minus predicted.

Local deck r is absolute row, i nearest teammate or -1, gap 9000 if absent.
Outcome-only first, allfirst, lag, outgoing, fire, death, kill_lag are tick
delays with 999 missing. Clean and full are labels, the latter denoting
at least five seconds remain. No_history and clean_history are retrospective
history restrictions since freeze or over the last second respectively.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from coveview16 import identities
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from marshview16 import design as previous
from marshview16 import first as first_call
from marshview16 import norm
from rotateroute16 import bootstrap


def activity(d, t):
    r, j = t["r"], t["j"]
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(g.max() + 1, len(d))
    np.minimum.at(rep, g, np.arange(len(d)))
    tick = clock(d)[r]
    code = (rep[g[r]] * 10 + j) * 100000000
    query = code + tick
    log = np.load(OUT / "popfire-local.npz")["events"]
    row, when, a, b, gun, kind, value = log.T
    assert when.max() < 99999000
    foe = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    hurt = foe & (kind == 0) & (value > 0)
    fire = (gun == 1) & (kind == 2) & (a >= 0)

    def stamps(flag, slot):
        return (row[flag] * 10 + slot[flag]) * 100000000 + when[flag]

    def future(events):
        at = np.searchsorted(events, query, side="right")
        dt = np.r_[events, np.iinfo(np.int64).max][at] - query
        return np.where((dt > 0) & (dt <= 320), dt, 999)

    def next_time(flag, slot):
        return future(np.sort(stamps(flag, slot)))

    own = stamps(fire, a)
    personal = np.sort(np.concatenate([own, stamps(hurt, a), stamps(hurt, b)]))
    seen = np.searchsorted(personal, query, side="right")
    age = query - np.r_[-100000000, personal][seen]
    # A score never conditions on the observer knowing private damage
    # dealt. Prior opposing damage is an extra cohort restriction only.
    no_history = seen == np.searchsorted(personal, code)
    shot = future(np.sort(own))
    lag = next_time(hurt & (gun == 1), b)
    outgoing = next_time(hurt & (gun == 1), a)
    death = next_time(kind == 1, b)
    kill_lag = next_time((kind == 1) & foe, a)
    start = np.minimum.reduce([shot, lag, outgoing])
    allfirst = np.minimum.reduce([future(personal), death, kill_lag])
    clean = (start <= 320) & (allfirst >= 64)
    with np.load(OUT / "marshview-local.npz") as src:
        np.testing.assert_array_equal(np.where(shot <= 192, shot, 999), src["fire"])
        np.testing.assert_array_equal(death, src["death"])
        np.testing.assert_array_equal(np.where(lag <= 192, lag, 999), src["lag"])
        np.testing.assert_array_equal(np.where(outgoing <= 192, outgoing, 999), src["outgoing"])
    no_discharge = np.searchsorted(np.sort(own), query, side="right") == np.searchsorted(np.sort(own), code)
    t.update(no_discharge=no_discharge, clean_history=age >= 64)
    valid = t["quiet"]
    result = dict(
        first=start,
        allfirst=allfirst,
        lag=lag,
        outgoing=outgoing,
        fire=shot,
        death=death,
        kill_lag=kill_lag,
        clean=clean,
        full=round_limits(d)[r] >= 320,
    )
    return valid, no_history, result


def targets(u):
    clean = u["clean"]
    contact = u["first"] <= 320
    damage = np.minimum(u["lag"], u["outgoing"]) <= 320
    return dict(
        risk=clean,
        soon=contact,
        short=u["first"] < 64,
        harm=damage & (u["allfirst"] >= 64),
        incoming=clean & (u["lag"] < u["outgoing"]),
        outgoing_first=clean & (u["outgoing"] < u["lag"]),
        lethal=clean & (u["death"] <= 320),
        frag=clean & (u["kill_lag"] < u["death"]),
        near=clean & (u["first"] <= 192),
        half=contact & (u["allfirst"] >= 32),
        fired=clean & (u["fire"] <= 320),
    )


def setup(d, h):
    t, x, cols = previous(d, h)
    valid, no_history, u = activity(d, t)
    r, j, i = t["r"], t["j"], t["i"]
    z = np.load(OUT / "marshview-rhythm-local.npz")
    np.testing.assert_array_equal(z["r"], r)
    np.testing.assert_array_equal(z["j"], j)
    bits = z["bits"]
    counts = bits.sum(2)
    idx = np.full((len(d), 10), -1)
    idx[r, j] = np.arange(len(r))
    peer = idx[r, i]
    group = r * 2 + j // 5
    total = np.column_stack([np.bincount(group, c)[group] for c in counts[:, :2].T])
    teammate = np.where((i >= 0)[:, None], counts[peer, :2], 0)
    gap = t["gap"]
    own = counts[:, :2]
    t.update(bins=counts[:, 0], old_bins=counts[:, 1], ally_bins=teammate[:, 0], no_history=no_history)

    def dose(c):
        a, b = c.T
        return np.c_[c, c > 0, c > 1, a * b / 4, t["loud"] * (a > 0)]

    def rhythm(z):
        return np.c_[z[:, 0], z[:, 1], (z[:, :2, :-1] & z[:, :2, 1:]).any(2)]

    core = x[:, cols["base"]]
    sight = x[:, cols["state"]]
    context = sight[:, x[:, cols["sight"]].shape[1] :]
    motion = h[r, -1, j, :2] - h[r, -2, j, :2]
    v = h[r, -2, j, :2] - h[r, -3, j, :2]
    delta = h[r, -1, i, :2] - h[r, -1, j, :2]
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    face = abs(wrap(bearing - h[r, -1, j, 3]))
    align = abs(wrap(h[r, -1, i, 3] - h[r, -1, j, 3]))
    tactical = np.c_[
        gap > 600,
        (i >= 0) & (face <= 60),
        (i >= 0) & (align <= 30),
        t["change"] > 70,
        t["change"] < -70,
        norm(motion - v) / 125,
        norm(v) / 125,
        t["travel"] < 15,
        t["travel"] > 80,
        t["turn"] >= 25,
    ]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    phase = np.c_[np.eye(6)[gear[:, 0].astype(int)], t["seconds"] < 20, t["seconds"] < 40, t["seconds"] > 80]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r]
    mate = np.arange(10) // 5 == j[:, None] // 5
    teamfire = ((shots > 0) & mate[:, None, :]).sum(2)
    ally = np.c_[teamfire, (teamfire > 0), t["near_shot"], t["older"]]
    flags = np.c_[
        t["team"] < 5,
        t["opp"] < 5,
        t["seconds"] < 20,
        t["seconds"] < 40,
        t["seconds"] > 80,
        t["travel"] >= 80,
        t["travel"] < 15,
        t["turn"] >= 25,
        gap > 600,
        gap <= 300,
        t["armed"],
        t["near_shot"],
        t["step"],
        t["old_step"],
        t["bins"] >= 2,
        t["old_bins"] >= 2,
        t["loud"],
    ]
    a, b = np.triu_indices(flags.shape[1], 1)
    blocks = dict(
        core=core,
        context=context,
        tactics=tactical,
        phase=phase,
        ally=ally,
        loud=np.c_[t["loud"], t["earlier"]],
        total=total,
        steps=dose(own),
        prior=dose(counts[:, 2:]),
        peer=dose(teammate),
        timing=rhythm(bits),
        before=rhythm(bits[:, 2:]),
        mix=flags[:, a] & flags[:, b],
    )
    state = ["core", "phase", "tactics", "context", "ally"]
    quiet = state + ["loud"]
    common = quiet + ["total"]
    active = common + ["steps"]
    specs = dict(
        own=["core", "phase"],
        tactics=["core", "phase", "tactics"],
        state=state,
        quiet=quiet,
        total=common,
        actual=active,
        prior=common + ["prior"],
        peer=common + ["peer"],
        full=active + ["timing"],
        timing=active + ["before"],
        mix=active + ["mix"],
    )
    offset = 0
    loc = {}
    for key, block in blocks.items():
        loc[key] = np.arange(offset, offset + block.shape[1])
        offset += block.shape[1]
    forms = {name: np.concatenate([loc[c] for c in spec]) for name, spec in specs.items()}
    valid = np.r_[np.flatnonzero(valid & t["clean_history"]), np.flatnonzero(valid & ~t["clean_history"])]
    matrix = np.column_stack([v[valid] for v in blocks.values()])
    return {k: v[valid] for k, v in t.items()}, {k: v[valid] for k, v in u.items()}, matrix, forms


def composition(d, t, u, x, forms, p, rows):
    r = t["r"]
    mask = u["first"] <= 320
    y = targets(u)
    keys = ["state", "total", "actual", "prior", "peer", "mix"]
    specs = {key: forms[key] for key in keys}
    endpoint = dict(
        timely=u["clean"],
        harm=y["harm"],
        death=y["lethal"],
        incoming=y["incoming"],
        outgoing=y["outgoing_first"],
        kill=y["frag"],
        direction=y["incoming"],
    )
    for task, label in endpoint.items():
        support = mask if task == "timely" else u["clean"]
        if task == "direction":
            support = y["incoming"] | y["outgoing_first"]
        pred = identities(d, r, x / 2, specs, label.astype(float), support)
        pred = {key: a.clip(0, 1) for key, a in pred.items()}
        p["given_" + task] = pred["mix"]
        for scope, ix in dict(all=support, no_prior=support & t["no_history"], step=support & t["step"]).items():
            ci = bootstrap(d, r[ix])
            err = {key: (v[ix] - label[ix]) ** 2 for key, v in pred.items()}
            for key, ref in [
                ("total", "state"),
                ("actual", "total"),
                ("actual", "prior"),
                ("actual", "peer"),
                ("mix", "actual"),
            ]:
                rows.append(
                    dict(
                        score="conditional",
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=ix.sum(),
                        events=label[ix].sum(),
                        rate=label[ix].mean(),
                        estimate=pred[key][ix].mean(),
                        loss=err[key].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[key]),
                    )
                )
    p["factor"] = p["soon"] * p["given_timely"]
    p["factor_harm"] = p["factor"] * p["given_harm"]
    for scope, ix in dict(all=r >= 0, step=t["step"], strict=t["no_history"]).items():
        ci = bootstrap(d, r[ix])
        for key, ref in [("factor", "risk"), ("factor_harm", "harm")]:
            arr = y[ref][ix]
            err = (p[key][ix] - arr) ** 2
            other = (p[ref][ix] - arr) ** 2
            rows.append(
                dict(
                    score="factor",
                    scope=scope,
                    task=ref,
                    model=key,
                    ref=ref,
                    n=ix.sum(),
                    events=arr.sum(),
                    rate=arr.mean(),
                    estimate=p[key][ix].mean(),
                    loss=err.mean(),
                    baseline=other.mean(),
                    **ci(other - err),
                )
            )


def alarms(d, t, u, p, rows):
    r, j = t["r"], t["j"]
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    y = targets(u)
    stamps = dict(round=g, player=g * 10 + j)
    near = t["gap"] < 300

    def summary(ix):
        yes = u["clean"][ix]
        k = ix[yes]
        lead = u["first"][k]
        return dict(
            n=len(ix),
            events=yes.sum(),
            false=(~yes).sum(),
            rate=yes.mean(),
            estimate=p["risk"][ix].mean(),
            soon=y["soon"][ix].sum(),
            half=y["half"][ix].sum(),
            too_soon=y["short"][ix].sum(),
            miss=(~y["soon"][ix]).sum(),
            harm=y["harm"][ix].sum(),
            harm_est=p["harm"][ix].mean(),
            incoming=y["incoming"][ix].sum(),
            outgoing=y["outgoing_first"][ix].sum(),
            death=y["lethal"][ix].sum(),
            kills=y["frag"][ix].sum(),
            fire=y["fired"][ix].sum(),
            near=y["near"][ix].sum(),
            full=u["full"][ix].sum(),
            lead=np.median(lead) / 64 if len(k) else np.nan,
            lead2=(lead >= 128).sum(),
            **bootstrap(d, r[ix])(yes.astype(float)),
        )

    for tag, mask in dict(
        all=r >= 0,
        initial=t["no_discharge"] & (t["hp"] == 100),
        strict=t["no_history"],
        step=t["step"],
        near=near,
        far=t["gap"] > 600,
        fresh=t["step"] & ~t["old_step"],
        both=t["step"] & t["ally_step"],
    ).items():
        for unit, stamp in stamps.items():
            if unit == "player" and tag not in ["all", "initial"]:
                continue
            opp = np.unique(stamp[mask]).size
            for key, cuts in dict(
                risk=[0.25, 0.35, 0.4, 0.45, 0.5],
                soon=[0.45, 0.55, 0.65, 0.75],
                harm=[0.25, 0.35, 0.4, 0.45],
                factor_harm=[0.35, 0.4],
                factor=[0.4, 0.45],
            ).items():
                if tag not in ["all", "initial", "strict"] and key != "risk":
                    continue
                for cut in cuts:
                    ix = first_call(t, stamp, mask & (p[key] >= cut), p[key])
                    if len(ix) < 25:
                        continue
                    rows.append(
                        dict(
                            score="call",
                            scope=tag,
                            task=unit,
                            model=key,
                            threshold=cut,
                            opportunity=opp,
                            selected=p[key][ix].mean(),
                            **summary(ix),
                        )
                    )
    for key, target in dict(
        risk="risk", soon="soon", short="short", harm="harm", factor="risk", factor_harm="harm"
    ).items():
        for cutoff in np.arange(8) / 10:
            ix = (p[key] >= cutoff) & ((p[key] < cutoff + 0.1) | (cutoff >= 0.69))
            if ix.sum() < 25:
                continue
            rows.append(
                dict(
                    score="cal",
                    model=key,
                    threshold=cutoff,
                    n=ix.sum(),
                    events=y[target][ix].sum(),
                    rate=y[target][ix].mean(),
                    estimate=p[key][ix].mean(),
                    **bootstrap(d, r[ix])(y[target][ix] - p[key][ix]),
                )
            )
    for key, mask in dict(
        silent=t["bins"] == 0,
        one=t["bins"] == 1,
        two=t["bins"] == 2,
        three=t["bins"] >= 3,
        own=t["step"] & ~t["ally_step"],
        other=~t["step"] & t["ally_step"],
        paired=t["step"] & t["ally_step"],
        joining=t["change"] < -65,
        separating=t["change"] > 65,
        near=near,
        far=t["gap"] > 600,
        friend=t["near_shot"],
        loud=t["loud"],
        first=t["no_discharge"] & (t["hp"] == 100),
    ).items():
        rows.append(dict(score="rate", scope=key, **summary(np.flatnonzero(mask))))
    for count in [250, 500, 1000]:
        chosen = {}
        for key in [
            "risk",
            "soon",
            "harm",
            "factor_harm",
            "risk_state",
            "risk_total",
            "risk_actual",
            "risk_peer",
            "risk_prior",
        ]:
            sort = np.argsort(-p[key], kind="stable")
            high = sort[np.unique(g[sort], return_index=True)[1]]
            cut = np.sort(p[key][high])[-count]
            ix = first_call(t, g, p[key] >= cut, p[key])
            assert len(ix) == count
            chosen[key] = ix
            rows.append(dict(score="budget", model=key, threshold=cut, selected=p[key][ix].mean(), **summary(ix)))
        for ref in ["soon", "risk_state", "risk_total", "risk_actual", "risk_peer", "risk_prior", "factor_harm"]:
            for target in ["risk", "harm", "short"]:
                unique = np.unique(g)
                arrays = []
                for name in ["risk", ref]:
                    val = np.zeros(len(d))
                    k = chosen[name]
                    val[g[k]] = y[target][k]
                    arrays.append(val[unique])
                _, ix = np.unique(g, return_index=True)
                delta = (arrays[0] - arrays[1]) * len(unique) / count
                rows.append(
                    dict(
                        score="capture",
                        model="risk",
                        ref=ref,
                        task=target,
                        n=count,
                        events=arrays[0].sum(),
                        other=arrays[1].sum(),
                        **bootstrap(d, r[ix])(delta),
                    )
                )


def sensitivity(d, t, u, x, forms, rows):
    # Sensitivity to missing step streams. Never use availability in the model.
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    log = np.load(OUT / "popfire-local.npz")["events"]
    has = np.isin(demo, demo[log[log[:, 5] == 3, 0]])
    assert len(np.unique(demo[~has])) == 2
    use = {name: forms[name] for name in ["actual", "total", "prior", "peer", "state", "mix"]}
    y = targets(u)
    for label, k in dict(sound=has[r], fresh=t["no_history"], initial=t["no_discharge"] & (t["hp"] == 100)).items():
        labels = np.c_[y["risk"], y["harm"], y["soon"]][k]
        v = fit(d, r[k], x[k] / 2, labels, use)
        ci = bootstrap(d, r[k])
        for index, task in enumerate(["risk", "harm", "soon"]):
            truth = labels[:, index]
            err = {name: (prob[:, index] - truth) ** 2 for name, prob in v.items()}
            for model, ref in [("actual", "total"), ("actual", "peer"), ("actual", "prior"), ("mix", "state")]:
                rows.append(
                    dict(
                        score="refit",
                        scope=label,
                        task=task,
                        model=model,
                        ref=ref,
                        n=k.sum(),
                        rate=truth.mean(),
                        estimate=v[model][:, index].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )


def pathprobe(d, t, u, rows):
    r, j = t["r"], t["j"]
    with np.load(OUT / "mapopen-local.npz") as f:
        loc = np.full((len(d), 10), -1)
        loc[f["r"], f["j"]] = np.arange(len(f["r"]))
        assert (loc[r, j] >= 0).all()
        area = f["x"][loc[r, j]].astype(float)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -9:, j]
    assert (pose[:, :, 5] > 0).all()
    velocity = np.diff(pose[:, :, :2], axis=1)
    speed = norm(velocity)
    angle = abs(wrap(np.diff(pose[:, :, 3], axis=1)))
    phase = t["seconds"] / 100
    step = t["bins"]
    earlier = t["old_bins"]
    base = np.c_[
        np.ones(len(r)),
        t["hp"] / 100,
        t["team"],
        t["opp"],
        phase,
        phase**2,
        j < 5,
        t["armed"],
        t["step"],
        t["old_step"],
        step,
        earlier,
        t["loud"],
        t["near_shot"],
        t["travel"] / 100,
        t["turn"] / 90,
        t["brake"],
        t["change"] / 100,
        np.exp(-t["gap"] / 500),
        t["ally_step"],
        t["ally_bins"],
    ]
    static = np.c_[area[:, 1:4] / 10, area[:, 1] == 0, area[:, 3] >= 5]

    def moves(v, w):
        return np.c_[v[:, 0] / 30, v[:, -1] / 30, w.sum(1) / 90, w.max(1) / 60, v[:, -1] < 5, (v[:, 0] - v[:, -1]) / 30]

    def exposure(a):
        return np.c_[a[:, 0], a[:, 1:] / 10, a[:, 1] > 0, a[:, 4] > 0, (a[:, 1] - a[:, 2]) > 0]

    current = moves(speed[:, 4:], angle[:, 4:])
    previous = moves(speed[:, :4], angle[:, :4])
    forward = exposure(area[:, 4:11])
    back = exposure(area[:, 11:18])

    def interaction(a, v):
        return np.c_[a, v] * earlier[:, None]

    blocks = dict(
        base=base,
        static=static,
        now=current,
        old=previous,
        project=forward,
        back=back,
        turn=interaction(forward, current),
        stale=interaction(back, previous),
    )
    names = ["base", "static"]
    present = names + ["now"]
    plan = dict(
        base=["base"],
        static=names,
        current=present,
        old=names + ["old"],
        forward=present + ["project"],
        reverse=present + ["back"],
        turn=present + ["project", "turn"],
        stale=present + ["project", "stale"],
    )
    cols = {}
    start = 0
    for key, v in blocks.items():
        cols[key] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    forms = {key: np.concatenate([cols[k] for k in v]) for key, v in plan.items()}
    y = targets(u)
    tasks = ["risk", "soon", "short", "harm"]
    pred = fit(d, r, np.column_stack(list(blocks.values())) / 2, np.column_stack([y[k] for k in tasks]), forms)
    for scope, mask in dict(all=r >= 0, earlier=earlier > 0, opening=(area[:, 5] > 0) & (earlier > 0)).items():
        ci = bootstrap(d, r[mask])
        for col, key in enumerate(tasks):
            truth = y[key][mask]
            err = {k: (a[mask, col] - truth) ** 2 for k, a in pred.items()}
            for model, ref in [
                ("static", "base"),
                ("current", "static"),
                ("current", "old"),
                ("forward", "current"),
                ("forward", "reverse"),
                ("turn", "forward"),
                ("turn", "stale"),
            ]:
                rows.append(
                    dict(
                        score="geometry",
                        scope=scope,
                        task=key,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        rate=truth.mean(),
                        estimate=pred[model][mask, col].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )

    def cue(q):
        return np.c_[q, t["bins"] > 0, t["loud"], t["near_shot"], t["travel"] > 60, t["turn"] > 25]

    last = cue(earlier > 0)
    for name, mask in dict(
        all=last[:, 0],
        turned=last[:, 0] & last[:, 5],
        moving=last[:, 0] & last[:, 4],
        gone=last[:, 0] & ~last[:, 1],
        fresh=~last[:, 0] & last[:, 1],
        both=last[:, 0] & last[:, 1],
    ).items():
        for tag, idx in dict(advance=area[:, 5] > 0, hold=area[:, 5] == 0).items():
            b = mask & idx
            rows.append(
                dict(
                    score="action",
                    scope=name,
                    model=tag,
                    n=b.sum(),
                    rate=u["clean"][b].mean(),
                    soon=y["soon"][b].sum(),
                    harm=y["harm"][b].sum(),
                    **bootstrap(d, r[b])(u["clean"][b].astype(float)),
                )
            )


def model(d, t, u, x, forms, rows):
    y = targets(u)
    r = t["r"]
    direct = fit(d, r, x / 2, np.column_stack(list(y.values())), forms)
    keep = ["risk", "soon", "short", "harm", "incoming", "outgoing_first", "lethal", "frag", "near", "half"]
    p = {key: direct["mix"][:, list(y).index(key)] for key in keep}
    for name in ["state", "total", "actual", "prior", "peer", "full"]:
        p["risk_" + name] = direct[name][:, 0]
    for tag, mask in dict(
        all=r >= 0,
        fresh=t["no_history"],
        step=t["step"],
        ally=t["team"] > 1,
        healthy=t["hp"] == 100,
        far=t["gap"] > 600,
    ).items():
        summary = bootstrap(d, r[mask])
        for col, (label, target) in enumerate(y.items()):
            if tag != "all" and label not in ["risk", "harm", "soon", "near"]:
                continue
            err = {key: (a[mask, col] - target[mask]) ** 2 for key, a in direct.items()}
            for key, ref in [
                ("tactics", "own"),
                ("state", "tactics"),
                ("quiet", "state"),
                ("total", "quiet"),
                ("actual", "total"),
                ("actual", "prior"),
                ("actual", "peer"),
                ("full", "actual"),
                ("full", "timing"),
                ("mix", "actual"),
                ("mix", "state"),
            ]:
                rows.append(
                    dict(
                        score="brier",
                        scope=tag,
                        task=label,
                        model=key,
                        ref=ref,
                        n=mask.sum(),
                        events=target[mask].sum(),
                        rate=target[mask].mean(),
                        estimate=direct[key][mask, col].mean(),
                        loss=err[key].mean(),
                        baseline=err[ref].mean(),
                        **summary(err[ref] - err[key]),
                    )
                )
    return p


def run():
    d, h = development()[:2]
    t, u, x, forms = setup(d, h)
    rows = []
    p = model(d, t, u, x, forms, rows)
    composition(d, t, u, x, forms, p, rows)
    np.savez_compressed(OUT / "northview-local.npz", **t, **u, **p)
    alarms(d, t, u, p, rows)
    sensitivity(d, t, u, x, forms, rows)
    pathprobe(d, t, u, rows)
    pd.DataFrame(rows).to_csv(OUT / "northview.csv", float_format="%.9g", index=False)


if __name__ == "__main__":
    run()
