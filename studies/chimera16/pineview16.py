"""Prospective personal exposure from quiet preplant pauses in development.

Northview clocks, Mix controls and telemetry assumptions. Every eligible
player is scored. Quiet requires no personal gunfire, HP loss or sampled
enemy on screen over one second. Inputs use public state and assumed team
telemetry, including teammate sight flags and estimates of unmatched step
bins. No unseen opponent position or identity is used. Anonymous replay cues
cannot establish that a player heard anything. Live coaching availability
is not established.

Each target requires no own firearm shot, opposing damage either way,
opposing kill or death in ticks 1..63, then the target by tick 320. No
future eligibility condition. Early contact and eventless endings count as
failures. Hit is incoming opposing firearm HP and Down is any death.
Surprised means hit strictly before own gunfire (possibly none). Punished
means gunfire strictly before hit (ties neither). After is death strictly
after firing and need not be a gun death. Safe means firing without hit or
death by five seconds or round end, even if the shot achieved nothing. Active
is North clean activity, Event adds timely deaths, Fired requires timely
gunfire. These names denote order only, with no claim of causality or intent.

Role adds health, economy, allied positions relative to yaw, static exposure
and anonymous cue interactions. Project and Reverse use Mapopen counts from
64 static navigation probes under extrapolated or backward half-second
motion. Deploy adds active equipment, loaded proxy and switch interactions,
Old shifts these back a second. Cover adds live mates' readiness, alignment
and movement. Wrong rotates these among other live allies, preserving positions
and falling back with fewer than two allies. Motion, Yaw and Item rotate one
component only. Stale substitutes one-second-old states at current locations.
Static drops movement. Ready means gun proxy, clip and no reload, ignoring
deployment delays. Switch is a change in weapon category, not exact item.
Step assignment controls use North's state, team counts, individual recent
counts, one-second-prior counts, or nearest ally's counts.

All fits exclude both teams, event and map. Direct ridge probabilities are
clipped individually. Factor multiplies Event forecasts by training-only
conditional forecasts, Baseline substitutes training frequencies, Via_fire
and Via_hit instead use Fired and Hit. Scores are applied to all eligible
clocks. Event, fire and hit evaluation rows compare conditional fits against
training rates in retrospective subsets. Conditional rows directly refit
selected action cohorts. Fraction rows compare (target + .01)/(parent + .025)
clipped at one on those cohorts for sensitivity. Never use these future
subsets as prospective triggers. Gain is reference Brier minus named score.
Pointwise intervals resample series holding predictions fixed. Exploratory
with many comparisons, no correction or causal identification.

First uses the earliest Cover crossing per round and highest score then
lowest slot on ties. Hold calls fixed to compare scores. Lead is median
seconds to first gun activity or death, delay to target, on successes.
Too_early refers to the disqualifying event, None to no event of any tracked
kind through five seconds. First_hit slices use .25 Hit calls. Initial
retrospectively excludes prior own gunfire and opposing HP exchanges.
Alignment rows compare aligned vs other on first .25 Hit calls triggered by
the indicated model. Near restricts nearest ally to <600 units after selection.
Near_T and Near_CT further split by side. Dealt and Frag count target
successes with any outgoing gun HP or opposing kill, respectively.
Difference is rate minus other_rate. Adjusted subtracts Deploy forecasts before
taking the difference. These descriptive groups were examined after seeing
initial results, without independent confirmation.

Deck keys follow North player order. Behind and Ahead take the maximum
exp(-3D distance/500) of loaded teammates facing within arccos(.7) of the
player's yaw, within 350 horizontal lateral units, and >50 units behind or
ahead along that yaw. Zero means none. Alignment requires either value >.3.
This does not imply visibility or actual support. Opening and Closing count
Mapopen rays gained or lost. Lagged readiness refers to one second earlier.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from marshview16 import first
from northview16 import setup


def labels(u):
    valid = u["allfirst"] >= 64
    fired = u["fire"] <= 320
    incoming = u["lag"] <= 320
    death = u["death"] <= 320
    clean = u["clean"]
    y = dict(
        hit=valid & incoming,
        down=valid & death,
        surprised=valid & incoming & (u["lag"] < u["fire"]),
        punished=valid & incoming & (u["fire"] < u["lag"]),
        safe=valid & fired & ~(incoming | death),
        after=valid & death & (u["fire"] < u["death"]),
        active=clean,
        event=clean | (valid & death),
        fired=clean & fired,
    )
    assert not (y["punished"] & y["surprised"]).any()
    assert (y["hit"] <= clean).all()
    return y


def extras(h, t):
    r, j = t["r"], t["j"]
    s = (j // 5)[:, None] * 5 + np.arange(5)
    friends = (s != j[:, None]) & (h[r[:, None], -1, s, 5] > 0)
    assert np.all(friends.sum(1) + 1 == t["team"])
    # Keep live teammates and exclude the observer. Reassign their
    # readiness and motion cyclically without moving their locations.
    order = np.argsort(~friends, kind="stable")
    n = friends.sum(1).clip(min=1)
    pos = np.argsort(order)
    rearrange = order[np.arange(len(r))[:, None], (pos + 1) % n[:, None]]
    rr = r[:, None]
    swapped = s[np.arange(len(r))[:, None], rearrange]
    assert np.all((friends.sum(1) < 2)[:, None] | ~friends | (swapped != s))
    here = h[r, -1, j, :3]
    vec = h[rr, -1, s, :3] - here[:, None, :]
    dist = np.linalg.norm(vec, axis=-1)
    near = friends * np.exp(-dist / 500)
    vec = vec[..., :2]
    yaw = np.deg2rad(h[r, -1, j, 3])
    axis = np.c_[np.cos(yaw), np.sin(yaw)]
    along = (axis[:, None] * vec).sum(-1)
    lateral = np.abs(vec[:, :, 0] * axis[:, None, 1] - vec[:, :, 1] * axis[:, None, 0])
    behind = (along < -50) & (lateral < 350)
    ahead = (along > 50) & (lateral < 350)
    cue = (t["bins"] + t["old_bins"]) / 8
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")

    def loaded(a):
        return (a[..., 0] >= 4) & (a[..., 1] > 0) & (a[..., 2] == 0)

    def cover(slot, age, swap=None):
        moving = swapped if swap == "motion" else slot
        aiming = swapped if swap == "yaw" else slot
        carrying = swapped if swap == "item" else slot
        ready = loaded(gear[rr, age, carrying])
        motion = h[rr, age, moving, :2] - h[rr, age - 1, moving, :2]
        move = (axis[:, None] * motion).sum(-1) / 125
        view = np.cos(np.deg2rad(h[rr, age, aiming, 3]) - yaw[:, None])
        line = ready * (view > 0.7) * near
        back = (line * behind).max(1)
        front = (line * ahead).max(1)
        return np.c_[
            back,
            front,
            back * cue,
            front * cue,
            (near * ready).max(1),
            (near * move).sum(1),
            (line * move).sum(1),
            (line * behind * move).sum(1),
            (near * ready * (move > 0.5)).max(1),
            (near * view).sum(1),
        ]

    with np.load(OUT / "mapopen-local.npz") as z:
        ix = np.full(h.shape[:1] + (10,), -1)
        ix[z["r"], z["j"]] = np.arange(len(z["r"]))
        assert np.all(ix[r, j] >= 0)
        m = z["x"][ix[r, j]].astype(float)

    def paths(k):
        out = m[:, k : k + 7] / [1, 32, 32, 12, 32, 32, 12]
        return np.c_[out, out[:, 1] * cue, out[:, 4] * cue]

    g = gear[r, :, j]
    ready = loaded(g)
    main = g[:, :, 0]
    recent = main[:, -1] != main[:, -2]
    active = ready[:, -1]
    old = ready[:, -3]
    current = h[r, -1, j]
    hp = current[:, 5] / 100
    armor = current[:, 6] / 100
    value = current[:, 7] / 5000
    peer = h[rr, -1, s]
    teamhp = (peer[..., 5] * friends).sum(1) / 100
    teamgear = (peer[..., 7] * friends).sum(1) / 5000
    role = np.c_[
        teamhp,
        teamgear,
        teamgear * cue,
        teamhp * cue,
        (near * behind).max(1),
        (near * ahead).max(1),
        near.sum(1),
        hp * cue,
        armor * cue,
        value * cue,
        hp < 0.4,
        armor == 0,
        (hp < 0.4) * cue,
        (armor == 0) * cue,
        m[:, 1:4] / [32, 32, 12],
        m[:, 1] * cue / 32,
    ]

    def deploy(q, z):
        change = main[:, q] != main[:, z]
        unready = ~ready[:, q]
        return np.c_[
            change,
            ready[:, q] & change,
            change * cue,
            unready * cue,
            (main[:, q] == 2) * cue,
            (main[:, q] == 1) * cue,
            (main[:, q] == 4) * cue,
            ready[:, q] & ~ready[:, z],
            (main[:, z] == 2) & ready[:, q],
            (unready & change) * cue,
        ]

    helper = cover(s, -1)
    data = dict(
        role=role,
        project=paths(4),
        reverse=paths(11),
        gear=deploy(-1, -2),
        old=deploy(-3, -4),
        cover=helper,
        wrong=cover(swapped, -1),
        stale=cover(s, -3),
    )
    for k in ["motion", "yaw", "item"]:
        data[k] = cover(s, -1, k)
    data["static"] = helper[:, [0, 1, 2, 3, 4, 9]]
    page = dict(
        behind=helper[:, 0],
        ahead=helper[:, 1],
        ready=active,
        was_ready=old,
        switch=recent,
        item=main[:, -1],
        opening=m[:, 5],
        closing=m[:, 8],
        armor=current[:, 6],
    )
    return data, page


def build(d, h):
    t, u, x, forms = setup(d, h)
    blocks, page = extras(h, t)
    ix = {}
    offset = x.shape[1]
    for k, b in blocks.items():
        ix[k] = np.arange(offset, offset + b.shape[1])
        offset += b.shape[1]

    def extend(base, *keys):
        return np.concatenate([forms[base]] + [ix[key] for key in keys])

    plans = {k: forms[k] for k in ["state", "total", "prior", "peer", "actual", "mix"]}
    common = ["role", "project", "gear"]
    plans.update(
        role=extend("mix", "role"),
        project=extend("mix", "role", "project"),
        reverse=extend("mix", "role", "reverse"),
        deploy=extend("mix", *common),
        old=extend("mix", "role", "project", "old"),
    )
    for k in ["cover", "wrong", "stale", "motion", "yaw", "item", "static"]:
        plans[k] = extend("mix", *common, k)
    matrix = np.column_stack([x, *blocks.values()]) / 2
    assert np.isfinite(matrix).all()
    return t, u, matrix, plans, page


def support(d, t, x, plans, p, y, page, rows, u):
    from rotateroute16 import bootstrap

    r = t["r"]
    task = list(y).index
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    # Observational conditional tests. Future action never controls alerts.
    for key, terms in [("fired", ["punished", "safe", "after"]), ("hit", ["surprised", "punished"])]:
        mask = y[key]
        ci = bootstrap(d, r[mask])
        ys = np.column_stack([y[k][mask] for k in terms])
        names = ["deploy", "cover", "wrong", "motion", "item", "yaw", "stale"]
        pred = fit(d, r[mask], x[mask], ys, {k: plans[k] for k in names})
        for ref in names:
            if ref == "cover":
                continue
            for i, target in enumerate(terms):
                label = ys[:, i]
                a = pred["cover"][:, i]
                b = pred[ref][:, i]
                err = (a - label) ** 2
                before = (b - label) ** 2
                rows.append(
                    dict(
                        scope="conditional_" + key,
                        target=target,
                        model="cover",
                        ref=ref,
                        n=len(a),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=a.mean(),
                        brier=err.mean(),
                        baseline=before.mean(),
                        **ci(before - err),
                    )
                )
    series = pd.factorize(d.series.to_numpy()[r])[0]
    m = series.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=5000)

    def mean(idx, v):
        observed = np.bincount(series[idx], minlength=m)
        total = np.bincount(series[idx], weights=v[idx], minlength=m)
        return boot @ total / np.maximum(1, boot @ observed)

    # Compare on first alerts with and without cover model in selection.
    for origin in ["cover", "deploy", "mix"]:
        z = p[origin][:, task("hit")]
        a = first(t, seq, z >= 0.25, z)
        aligned = np.maximum(page["behind"], page["ahead"]) > 0.3
        for cohort, mask in [
            ("all", r >= 0),
            ("near", t["gap"] < 600),
            ("near_T", (t["gap"] < 600) & (t["j"] < 5)),
            ("near_CT", (t["gap"] < 600) & (t["j"] >= 5)),
        ]:
            yes = a[aligned[a] & mask[a]]
            no = a[~aligned[a] & mask[a]]
            for key in ["hit", "safe", "down", "punished"]:
                label = y[key]
                expected = p["deploy"][:, task(key)]
                gap = mean(yes, label) - mean(no, label)
                residual = label - expected
                adj = mean(yes, residual) - mean(no, residual)
                rows.append(
                    dict(
                        scope="alignment_" + cohort,
                        target=key,
                        model=origin,
                        ref="deploy",
                        n=len(yes),
                        observed=label[yes].sum(),
                        rate=label[yes].mean(),
                        estimate=expected[yes].mean(),
                        other=len(no),
                        other_obs=label[no].sum(),
                        dealt=(label[yes] & (u["outgoing"][yes] <= 320)).sum(),
                        other_dealt=(label[no] & (u["outgoing"][no] <= 320)).sum(),
                        frag=(label[yes] & (u["kill_lag"][yes] <= 320)).sum(),
                        other_frag=(label[no] & (u["kill_lag"][no] <= 320)).sum(),
                        other_rate=label[no].mean(),
                        difference=label[yes].mean() - label[no].mean(),
                        diff_lo=np.quantile(gap, 0.025),
                        diff_hi=np.quantile(gap, 0.975),
                        adjusted=residual[yes].mean() - residual[no].mean(),
                        adj_lo=np.quantile(adj, 0.025),
                        adj_hi=np.quantile(adj, 0.975),
                    )
                )


def paired(d, t, u, p, y, page, rows):
    from rotateroute16 import bootstrap

    r = t["r"]
    task = list(y).index
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    # Direction among cases with a shot or a hit, for diagnostics only.
    # All direct probabilities were scored without this conditioning.
    for key in ["hit", "down", "surprised", "punished", "safe", "after"]:
        ix = task(key)
        for scope, mask in dict(
            multiple=t["team"] >= 3, loud=t["bins"] + t["old_bins"] > 0, quiet=t["bins"] + t["old_bins"] == 0
        ).items():
            label = y[key][mask]
            ci = bootstrap(d, r[mask])
            for ref in ["deploy", "wrong", "motion", "yaw", "item"]:
                a = p["cover"][mask, ix]
                b = p[ref][mask, ix]
                err = (a - label) ** 2
                before = (b - label) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        target=key,
                        model="cover",
                        ref=ref,
                        n=len(a),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=a.mean(),
                        brier=err.mean(),
                        baseline=before.mean(),
                        **ci(before - err),
                    )
                )
    # Explicit test of fire-then-harm given own firing, preserving early
    # failures for the deployable fire-times-consequence score above.
    for name, mask, keys in [
        ("fire", y["fired"], ["punished", "after", "safe"]),
        ("hit", y["hit"], ["surprised", "punished"]),
    ]:
        ci = bootstrap(d, r[mask])
        for ref in ["deploy", "wrong", "motion", "yaw", "item", "stale"]:
            for key in keys:
                ix = task(key)
                label = y[key][mask]

                def fraction(model, mask=mask, name=name, ix=ix):
                    denom = p[model][mask, task("fired" if name == "fire" else "hit")]
                    return ((p[model][mask, ix] + 0.01) / (denom + 0.025)).clip(0, 1)

                a = fraction("cover")
                b = fraction(ref)
                err = (a - label) ** 2
                before = (b - label) ** 2
                rows.append(
                    dict(
                        scope="fraction_" + name,
                        target=key,
                        model="cover",
                        ref=ref,
                        n=len(a),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=a.mean(),
                        brier=err.mean(),
                        baseline=before.mean(),
                        **ci(before - err),
                    )
                )
    # First high-risk review bucket defined without any future events.
    a = first(t, seq, p["cover"][:, 0] >= 0.25, p["cover"][:, 0])
    back = page["behind"][a] > 0.3
    front = page["ahead"][a] > 0.3
    for name, flag in dict(
        behind=back,
        ahead=front,
        neither=~(back | front),
        fully_ready=page["ready"][a],
        other=~page["ready"][a],
        initial=t["no_history"][a],
    ).items():
        b = a[flag]
        if len(b) < 2:
            continue
        ci = bootstrap(d, r[b])
        for key in ["hit", "down", "punished", "safe"]:
            ix = task(key)
            label = y[key][b]
            prob = p["cover"][b, ix]
            ref = p["deploy"][b, ix]
            rows.append(
                dict(
                    scope="first_hit_" + name,
                    target=key,
                    model="cover",
                    ref="deploy",
                    n=len(b),
                    observed=label.sum(),
                    rate=label.mean(),
                    estimate=prob.mean(),
                    brier=np.mean((prob - label) ** 2),
                    baseline=np.mean((ref - label) ** 2),
                    **ci((ref - label) ** 2 - (prob - label) ** 2),
                )
            )


def second(d, t, u, x, plans, y, p):
    from exactbridge16 import partners

    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    chunks = [np.flatnonzero(g == k) for k in range(len(ix))]
    ys = np.column_stack(list(y.values()))
    # Action is either a timely gun event or death. Every outcome
    # is contained in this union (death can also be non-gun).
    active = y["active"] | y["down"]
    hit = y["hit"]
    fired = y["active"] & (u["fire"] <= 320)
    subsets = {"event": active, "hit": hit, "fire": fired}
    for tag, mask in subsets.items():
        blocks = [a[mask[a]] for a in chunks]
        cols = plans["cover"]
        full = x[:, cols]
        gram = np.stack([full[a].T @ full[a] for a in blocks])
        rhs = np.stack([full[a].T @ ys[a].astype(float) for a in blocks])
        totals = np.array([len(a) for a in blocks])
        forecasts = np.full(ys.shape, np.nan)
        prior = np.full(ys.shape, np.nan)
        for train, test in partners(d, r[ix], 0, "both", True):
            m = gram[train].sum(0)
            k = rhs[train].sum(0)
            reg = np.eye(len(cols)) * 20
            reg[0, 0] = 0
            b = np.linalg.solve(m + reg, k)
            a = np.concatenate([chunks[j] for j in np.flatnonzero(test)])
            forecasts[a] = (full[a] @ b).clip(0, 1)
            prior[a] = k[0] / (totals[train].sum() * full[0, 0])
        assert np.isfinite(forecasts).all() and np.isfinite(prior).all()
        p["given_" + tag] = forecasts
        p["rate_" + tag] = prior
    a = list(y).index
    p["factor"] = p["cover"][:, a("event"), None] * p["given_event"]
    p["baseline"] = p["cover"][:, a("event"), None] * p["rate_event"]
    p["via_fire"] = p["cover"][:, a("fired"), None] * p["given_fire"]
    p["via_hit"] = p["cover"][:, a("hit"), None] * p["given_hit"]

    return subsets


def evaluate(d, t, u, p, y, subsets, page, x, plans):
    from rotateroute16 import bootstrap

    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    task = list(y).index
    pairs = [
        ("actual", "state"),
        ("actual", "total"),
        ("actual", "prior"),
        ("actual", "peer"),
        ("mix", "actual"),
        ("role", "mix"),
        ("project", "role"),
        ("project", "reverse"),
        ("deploy", "project"),
        ("deploy", "old"),
        ("cover", "deploy"),
        ("cover", "wrong"),
        ("cover", "stale"),
        ("cover", "motion"),
        ("cover", "item"),
        ("cover", "yaw"),
        ("cover", "static"),
        ("cover", "mix"),
        ("cover", "baseline"),
        ("factor", "cover"),
    ]
    thresholds = {
        "hit": [0.2, 0.25, 0.3, 0.35],
        "down": [0.15, 0.2, 0.25],
        "punished": [0.1, 0.15, 0.2],
        "surprised": [0.1, 0.125, 0.15],
        "after": [0.1, 0.15, 0.2],
        "safe": [0.15, 0.2, 0.25],
    }
    for tag, mask in dict(all=r >= 0, **subsets).items():
        ci = bootstrap(d, r[mask])
        comparisons = pairs if tag == "all" else [("given_" + tag, "rate_" + tag)]
        for key in thresholds:
            if tag == "fire" and key not in ["after", "punished", "safe"]:
                continue
            if tag == "hit" and key not in ["punished", "surprised"]:
                continue
            label = y[key][mask]
            for name, ref in (
                comparisons
                + ([("via_fire", "cover")] if tag == "all" and key in ["punished", "safe", "after"] else [])
                + ([("via_hit", "cover")] if tag == "all" and key in ["punished", "surprised"] else [])
            ):
                a = p[name][mask, task(key)]
                b = p[ref][mask, task(key)]
                err = (a - label) ** 2
                before = (b - label) ** 2
                rows.append(
                    dict(
                        scope=tag,
                        target=key,
                        model=name,
                        ref=ref,
                        n=len(a),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=a.mean(),
                        brier=err.mean(),
                        baseline=before.mean(),
                        **ci(before - err),
                    )
                )
    for key, levels in thresholds.items():
        score = p["cover"][:, task(key)]
        for cut in levels:
            a = first(t, seq, score >= cut, score)
            if not len(a):
                continue
            label = y[key][a]
            correct = a[label]
            event = u["death"] if key in ["down", "after"] else (u["fire"] if key == "safe" else u["lag"])
            delay = np.minimum(u["first"], u["death"])
            ci = bootstrap(d, r[a])
            for mode in ["cover", "factor", "mix"]:
                prob = p[mode][a, task(key)]
                pred = p["mix"][a, task(key)]
                err = (prob - label) ** 2
                gap = ci(label - prob)
                rows.append(
                    dict(
                        scope="first",
                        target=key,
                        model=mode,
                        ref="mix",
                        threshold=cut,
                        n=len(a),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=prob.mean(),
                        brier=err.mean(),
                        baseline=np.mean((pred - label) ** 2),
                        false=(~label).sum(),
                        **ci((pred - label) ** 2 - err),
                        cal_low=gap["low"],
                        cal_high=gap["high"],
                        too_early=(u["allfirst"][a] < 64).sum(),
                        none=(u["allfirst"][a] > 320).sum(),
                        lead=np.median(delay[correct]) / 64,
                        delay=np.median(event[correct]) / 64,
                        **{k: v[a].sum() for k, v in y.items()},
                    )
                )
    support(d, t, x, plans, p, y, page, rows, u)
    paired(d, t, u, p, y, page, rows)
    pd.DataFrame(rows).to_csv(OUT / "pineview.csv", index=False, float_format="%.9g")


def run():
    d, h = development()[:2]
    t, u, x, plans, page = build(d, h)
    y = labels(u)
    ys = np.column_stack(list(y.values()))
    p = fit(d, t["r"], x, ys, plans)
    with np.load(OUT / "oakview-local.npz") as z:
        for k in ["r", "j", "i"]:
            np.testing.assert_array_equal(z[k], t[k])
        np.testing.assert_allclose(z["raw"], p["mix"][:, list(y).index("active")], atol=1e-7)
        oak = z["risk"]
    subsets = second(d, t, u, x, plans, y, p)
    evaluate(d, t, u, p, y, subsets, page, x, plans)
    fields = {key: p["cover"][:, k] for k, key in enumerate(y)}
    np.savez_compressed(
        OUT / "pineview-local.npz",
        r=t["r"],
        i=t["i"],
        j=t["j"],
        oak=oak,
        **fields,
        **page,
        factor_hit=p["factor"][:, 0],
        factor_down=p["factor"][:, 1],
        via_fire=p["via_fire"][:, 3],
    )


if __name__ == "__main__":
    run()
