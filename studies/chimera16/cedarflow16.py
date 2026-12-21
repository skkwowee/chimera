"""Cedar. Development spectator diagnostics of defensive replacements.

Compare equally weighted CT opportunities: one current holder closest to a site
within 650 radar-route units, each other CT outside 650 and within 1850.
Score an entry by another CT at the five-second checkpoint, and whether the
original holder is then absent. Either plant completion or round end counts as
no entry. Four unknown spatial labels are excluded from this task only.
Enter counts the candidate regardless of the holder. Replace needs the
candidate inside and holder outside or dead. Lost requires the holder dead.
These checkpoint labels do not order arrivals and departures. Multiple
candidates, including correlated outcomes, can accrue at one pause.

Body uses access, phase and resources. Motion adds the last second of
smoothed route progress. Team includes holder movement and pressure on
the candidate. Pressure adds incoming exposure, alignment and recent cue
proxies for the holder. Axis projects candidate movement onto current
navigation edges. Complete includes both extensions. Use standardised
ridge models fit independently in the pre-existing outer folds, with
prior-second and cyclic live teammate controls. The log heads predict
entry via logistic regression. Combine with held Wake probabilities
for absence among still-preplant rounds, or unconditional death for Lost,
as approximations. Marginal multiplies unadjusted Wake probabilities.
Strong is log_complete entry >=.50. High needs both >=.30 and holder
risk >=.15. Likely and active apply the same conditions to Wake.
Nominate compares one CT per clock and site among two or more candidates.

A separate win overlay uses only current and older evidence plus held
forecasts. Focus is the carrier's closer site by radar route, else the
site with greater attacking proximity. For each CT let p be the held
probability of living inside the focus radius at five seconds in ongoing
preplant play. Subtract .6 p (p - a) times the largest first gun death
risk among other CTs from Birchblend both, clipping to feasible limits.
Here a is exp(-filtered route / 850). Sturdy requires p > .50. Patch
replaces p only on eligible focus entrants with log_complete. Gate_patch
adds the same >.50 gate. Gate_body, gate_rotated, gate_axis and gate_log_axis
replace eligible entries using the corresponding controls. Entry and stay separate CTs outside and inside
650. Other diagnostic winner overlays price a possible entry or vacancy
at four probability points. All use spectator information that may be unavailable to the players.

Development only. Strict excludes event, both teams and map. Clock uses
equal eligible observations and review balances series then round then
pause. Positive gains favor the second model. Bootstrap intervals resample
series at fixed predictions. Overlapping panels, thresholds and models
were explored on these data, including more than 200 other price variants.
No independent test, intent or causal interpretation.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from scipy.special import expit, logit
from tarnearly16 import compare
from zephyrflow16 import calibrate


def read():
    d, h = development()[:2]
    with np.load(OUT / "oakgrid-local.npz") as f:
        r, live, focus, carrier, known, site, aux = (
            f[k] for k in ("r", "live", "focus", "carrier", "known", "site", "aux")
        )
        flags = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    with np.load(OUT / "pressgrid-local.npz") as f:
        raw = f["dist"][:, :, -1, :, 0]
        present = f["live"]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    nxt = np.minimum(r + 1, len(d) - 1)
    match = (group[nxt] == group[r]) & ((d.seconds.to_numpy()[nxt] - d.seconds.to_numpy()[r]) == 5)
    cont = site < 4
    np.testing.assert_array_equal(match | ~cont, known)
    near = (raw[nxt] <= 650) & present[nxt, None, :] & (cont & match)[:, None, None]
    np.testing.assert_array_equal(near[np.arange(len(r)), focus], aux[:, :, 0])
    (route,) = load("wakeroute", r, "dist")
    prior, see = load("birchflow-strict-factors", r, "exposure", "see")
    return dict(
        r=r,
        frame=d.iloc[r].reset_index(drop=True),
        live=live,
        focus=focus,
        known=known,
        carrier=carrier,
        flags=flags,
        raw=raw[r],
        near=near,
        route=route,
        peer=rotate(live),
        geom=np.maximum(prior, see),
        x=h[r, -1],
        dead=aux[:, :, 1],
    )


def held(z, s, ix):
    r = z["r"][ix]
    risk, ex, see = load(f"birchflow-{s}-factors", r, "risk", "exposure", "see")
    np.testing.assert_allclose(np.maximum(ex, see), z["geom"][ix])
    fate, site = load(f"wakesite-{s}-readout", r, "fate", "site")
    return dict(risk=risk, fate=fate, continuing=site[:, :4].sum(1))


def backup(x):
    return np.where(~np.eye(5, dtype=bool), x[..., None, :], 0).max(-1)


def dynamics(z, ix, held):
    row = np.arange(len(ix))
    live, focus, carrier, route, peer, geom = (z[k][ix] for k in ("live", "focus", "carrier", "route", "peer", "geom"))
    area = np.exp(-route[row, focus] / 850) * live[:, None, :]
    a, b, c = (area[:, t, 5:] for t in (-1, -3, -5))
    p, away = (held["fate"][:, 5:, k] for k in (3, 4))
    risk = held["risk"][:, 5:]
    urgent = backup(risk)
    idx = peer[:, 5:] - 5
    rv = np.take_along_axis(risk, idx, 1)
    alt = backup(away)
    other = backup(a)
    bomb = (area[:, -1] * carrier).sum(1)
    remote = np.exp(-route[row, 1 - focus, -1, 5:] / 850) * live[:, 5:]
    inside = z["raw"][ix][row, focus, 5:] <= 650
    changes = {}
    value = p * (p - a)

    def add(name, x=value, f=urgent):
        changes[name] = -0.6 * (x * f).sum(1)

    add("cover")
    add("sturdy", x=value * (p > 0.5))
    add("idle", f=urgent * (1 - other))
    add("safe", f=urgent * (1 - risk))
    add("all", f=risk.sum(1)[:, None] / 3)
    add("swap", f=backup(rv))
    add("self", f=risk)
    add("flat", f=0.08)
    add("anchor", f=backup(risk * a) * 2)
    add("angle", f=backup(geom[:, 5:]))
    add("vacancy", f=urgent * (1 - bomb[:, None]))
    add("spare", f=urgent * alt * 2)
    add("wrong", x=np.take_along_axis(value, idx, 1) * live[:, 5:])
    add("away", x=away * (away - remote))
    add("entry", x=value * ~inside)
    add("stay", x=value * inside)
    add("lag", x=p * (p - c))
    add("motion", x=p * (a - b))
    add("half", x=value * 0.5)
    add("push", x=value * 1.5)
    add("twice", x=value * 2)
    for t in (0.25, 0.40, 0.60, 0.75):
        add(f"gate{int(t * 100)}", x=value * (p > t))
    return changes, dict(
        high=urgent.max(1) >= 0.15,
        late=z["frame"].seconds.to_numpy()[ix] > 10,
        open=z["frame"].seconds.to_numpy()[ix] == 10,
        near=bomb > 0.47,
        no_c4=~carrier.any(1),
        sturdy=(p > 0.5).any(1),
    )


def score(z, s, rows):
    _, test = z["flags"][s]
    ix = np.flatnonzero(test.any(0))
    r = z["r"][ix]
    h = z["frame"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    felt = held(z, s, ix)
    intervention, extra = diagnose(z, s, rows, ix, felt)
    changes, flags = dynamics(z, ix, felt)
    recalc = {k: v.copy() for k, v in felt.items()}
    for kind, p in intervention.items():
        recalc["fate"][:, 5:, 3] = p
        updates, _ = dynamics(z, ix, recalc)
        if kind == "log_complete":
            changes.update(patch=updates["cover"], gate_patch=updates["sturdy"])
        else:
            changes["gate_" + kind] = updates["sturdy"]
    changes.update(extra)
    for policy in ("clock", "review"):
        (start,) = load(f"birchblend-{s}-{policy}", r, "both")
        (prior,) = load(f"zephyrflow-{s}-{policy}", r, "yarn")
        outcomes = prior @ LINK
        p = {k: (start + delta).clip(outcomes[:, 3], 1 - outcomes[:, 2]) for k, delta in changes.items()}
        p["both"] = start
        np.savez(OUT / f"cedarflow-{s}-{policy}-local.npz", r=r, **p)
        w = weights(h) if policy == "review" else np.full(len(r), 1 / len(r))
        scores = {k: dict(win=(v - y) ** 2) for k, v in p.items()}
        tests = [("both", k) for k in changes] + [
            (k, "cover") for k in ("swap", "self", "all", "wrong", "flat", "lag", "sturdy", "entry", "stay", "away")
        ]
        tests.extend(
            [
                ("patch", "gate_patch"),
                ("cover", "patch"),
                ("sturdy", "gate_patch"),
                ("stay", "gate_patch"),
                ("swap", "gate_patch"),
            ]
        )
        tests.extend((k, "gate_patch") for k in ("gate_body", "gate_rotated", "gate_axis", "gate_log_axis"))
        begin = len(rows)
        compare(rows, s, policy, "all", h, scores, tests, r >= 0)
        stats = {k: calibrate(y, v, w) for k, v in p.items()}
        for line in rows[begin:]:
            line.update({"ref_" + key: v for key, v in stats[line["ref"]].items()})
            line.update(stats[line["model"]])
        for name, sel in flags.items():
            compare(
                rows, s, policy, name, h, scores, [("both", "cover"), ("both", "sturdy"), ("both", "gate_patch")], sel
            )
        if s == "strict":
            for name in sorted(h["map"].unique()):
                keep = h["map"].to_numpy() == name
                if h.series[keep].nunique() > 1:
                    compare(
                        rows,
                        s,
                        policy,
                        name,
                        h,
                        scores,
                        [("both", "cover"), ("both", "sturdy"), ("both", "gate_patch")],
                        keep,
                    )
                else:
                    sub = h.iloc[keep]
                    sw = weights(sub) if policy == "review" else np.full(len(sub), 1 / len(sub))
                    ref = sw @ scores["both"]["win"][keep]
                    for k in ("cover", "sturdy", "gate_patch"):
                        mod = sw @ scores[k]["win"][keep]
                        rows.append(
                            dict(
                                split=s,
                                policy=policy,
                                scope=name,
                                task="win",
                                model=k,
                                ref="both",
                                n=len(sub),
                                series_n=1,
                                base=ref,
                                score=mod,
                                gain=ref - mod,
                            )
                        )


def opportunities(z):
    # Candidate site and slots come only from the pause. No need to
    # observe subsequent damage, survival or another player's vacancy.
    raw = z["raw"][:, :, 5:]
    live = z["live"]
    present = live[:, None, 5:]
    old = (raw <= 650) & present
    mask = (raw > 650) & (raw <= 1850) & present & old.any(2)[:, :, None]
    g, l, k = np.where(mask)
    i = k + 5
    j = np.where(old, raw, np.inf).argmin(2)[g, l] + 5
    assert (i != j).all()
    next_ = z["near"][g, l]
    at = next_[np.arange(len(i)), i]
    absent = ~next_[np.arange(len(i)), j]
    targets = np.column_stack([at, at & absent, at & z["dead"][g, j]])
    focus = z["focus"][g] == l
    held = old[g, l].sum(1)
    row = np.arange(len(i))
    loc = z["raw"][g, l]
    other = z["raw"][g, 1 - l]
    current = live[g]
    dist = (loc[row, i] - 650) / 1200
    anchor = loc[row, j] / 650
    bomb = (np.exp(-loc / 850) * z["carrier"][g]).sum(1)
    close = np.exp(-loc[:, :5] / 850) * current[:, :5]
    remote = np.exp(-other / 850) * current
    x = z["x"]
    near = np.linalg.norm(x[g, i, :3] - x[g, j, :3], axis=1) / 1200
    away = remote[row, i]
    far = remote[:, 5:].max(1)
    hp = x[g, i, 5] / 100
    phase = z["frame"].seconds.to_numpy()[g] / 100
    block = [
        dist,
        dist**2,
        (0.10 - dist).clip(0) * 10,
        (0.25 - dist).clip(0) * 4,
        near,
        anchor,
        held / 3,
        focus,
        bomb,
        away,
        far,
        hp,
        x[g, j, 5] / 100,
        x[g, i, 7] / 5000,
        phase,
        phase**2,
        close.max(1),
        close.sum(1) / 3,
        current[:, 5:].sum(1) / 5,
        current[:, :5].sum(1) / 5,
    ]
    route = z["route"]

    def motion(a, b=-1, c=-3):
        dx = ((route[g, l, c, a] - route[g, l, b, a]) / 240).clip(-1, 1)
        dy = ((route[g, 1 - l, c, a] - route[g, 1 - l, b, a]) / 240).clip(-1, 1)
        return [dx, abs(dx), dx**2, dy, dist * dx, anchor * dx, focus * dx]

    me = motion(i)
    body = block + me
    partner = motion(j)
    recent = (route[g, l, -3, :5] - route[g, l, -1, :5]) / 240
    rush = (recent.clip(-1, 1) * close).sum(1)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        base = f["state"][:, :25].reshape(len(live), 5, 5, -1)
        cue = f["cue"][:, :25].reshape(len(live), 5, 5, -1)

    def context(a):
        b = base[g, :, a - 5]
        c = cue[g, :, a - 5]
        danger = z["geom"][g, a]
        return [
            danger,
            b[:, :, 0].max(1),
            b[:, :, 9].max(1),
            b[:, :, 11].max(1),
            (c[:, :, 0] * b[:, :, 0]).max(1),
            c[:, :, 9].max(1),
            c[:, :, 6].max(1),
            danger * me[0],
            danger * dist,
        ]

    team = body + partner + [rush] + context(i)
    blocks = dict(
        body=block,
        motion=body,
        old=block + motion(i, -3, -5),
        peer=block + motion(z["peer"][g, i]),
        team=team,
        pressure=team + context(j),
        wrong=team + context(z["peer"][g, j]),
    )
    project, speed = load("wakeroute", z["r"], "project", "speed")

    def axial(a, delay=False):
        v = speed[g, l, -3 if delay else -1, a] / 120
        u = (
            speed[g, l, -4:-2, a].mean(axis=1) / 120
            if delay
            else ((route[g, l, -1, a] - project[g, l, a]) / 120).clip(-1.5, 1.5)
        )
        t = speed[g, l, -4 if delay else -2, a] / 120
        return [v, u, t, v * t, u * dist, u * me[0], u * anchor, abs(v), abs(u)]

    blocks["axis"] = team + axial(i)
    blocks["prior"] = team + axial(i, True)
    blocks["rotated"] = team + axial(z["peer"][g, i])
    blocks["complete"] = blocks["axis"] + context(j)
    stack = []
    columns = {}
    identity = {}
    for name, terms in blocks.items():
        keys = []
        for v in terms:
            if id(v) not in identity:
                identity[id(v)] = len(stack)
                stack.append(v)
            keys.append(identity[id(v)])
        columns[name] = np.asarray(keys)
    design = np.column_stack(stack).astype(float)
    assert np.isfinite(design).all()
    return dict(g=g, site=l, member=i, holder=j, x=design, keys=columns, targets=targets, focus=focus)


def logistic(a, b, y):
    # One held entry probability, with penalty in standardized units.
    beta = np.zeros(a.shape[1] + 1)
    beta[0] = logit(y.mean())
    design = np.c_[np.ones(len(a)), a]
    penalty = 60 * np.eye(design.shape[1])
    penalty[0, 0] = 0
    for _ in range(7):
        p = expit(design @ beta)
        grad = design.T @ (p - y) + penalty @ beta
        hess = (design.T * (p * (1 - p))) @ design + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < 1.0e-5:
            break
    return expit(beta[0] + b @ beta[1:])


def ridge(z, s, op, index):
    # Pool both sites, with standardisation on the training clocks only.
    g = op["g"]
    x, y = op["x"], op["targets"].astype(float)
    pred = {k: np.full(y.shape, np.nan) for k in op["keys"]}
    for k in ("axis", "complete"):
        pred["log_" + k] = np.full(y.shape, np.nan)
    seen = np.zeros(len(g), int)
    for train, test in zip(*z["flags"][s], strict=True):
        a, b = np.flatnonzero(train[g] & z["known"][g]), np.flatnonzero(test[g])
        if not len(b):
            continue
        assert not (train & test).any()
        avg = x[a].mean(0)
        u = x[a] - avg
        scale = u.std(0).clip(0.05)
        u /= scale
        v = (x[b] - avg) / scale
        level = y[a].mean(0)
        gram = u.T @ u + 75 * np.eye(u.shape[1])
        rhs = u.T @ (y[a] - level)
        for k, ids in op["keys"].items():
            beta = np.linalg.solve(gram[np.ix_(ids, ids)], rhs[ids])
            pred[k][b] = (level + v[:, ids] @ beta).clip(0, 1)
            if k in ("axis", "complete"):
                p = logistic(u[:, ids], v[:, ids], y[a, 0])
                pred["log_" + k][b] = np.column_stack([p, pred[k][b, 1:]])
        seen[b] += 1
    np.testing.assert_array_equal(seen, np.isin(g, index))
    return {k: v[seen > 0] for k, v in pred.items()}


def diagnose(z, s, rows, ix, felt):
    op = z["op"]
    pred = ridge(z, s, op, ix)
    subset = np.isin(op["g"], ix)
    g = op["g"][subset]
    i, j, focus, target = (op[k][subset] for k in ("member", "holder", "focus", "targets"))
    t = np.searchsorted(ix, g)
    np.testing.assert_array_equal(ix[t], g)
    risk = felt["risk"][t, j]
    enter = felt["fate"][t, i, 4 - focus.astype(int)]
    keep = felt["fate"][t, j, 4 - focus.astype(int)]
    dies = felt["fate"][t, j, 0]
    arrival = enter
    pred["marginal"] = np.c_[arrival, arrival * (1 - keep), arrival * dies]
    survive = felt["continuing"][t].clip(0.02, 1)
    for k in ("log_axis", "log_complete"):
        enter = pred[k][:, 0]
        pred[k][:, 1] = enter * (1 - keep / survive).clip(0, 1)
        pred[k][:, 2] = enter * dies
    # Coverage changes are calculated before excluding unscored coordinates.
    k = np.flatnonzero(focus)
    n = len(ix)
    u = pred["log_complete"][:, 0]
    w = pred["log_axis"][:, 0]
    alt = 1 - focus.astype(int)
    prior = felt["fate"][:, 5:, 3]
    intervention = {}
    for kind in ("body", "rotated", "axis", "log_axis", "log_complete"):
        adj = prior.copy()
        adj[t[k], i[k] - 5] = pred[kind][k, 0]
        intervention[kind] = adj
    assert len(np.unique(5 * t[k] + i[k])) == len(k)
    delta = {}
    for name, v in dict(
        update=u,
        baseline=w,
        static=pred["body"][:, 0],
        relay=pred["log_complete"][:, 1],
        severe=pred["log_complete"][:, 2],
        excess=u - arrival,
        drift=u - w,
        move=pred["axis"][:, 0] - pred["rotated"][:, 0],
        access=u * (1 - keep),
        joint=u * risk * 5,
        screen=(u - arrival) * risk * 5,
        other=u * alt,
        independent=arrival,
    ).items():
        delta[name] = np.bincount(t, weights=-0.04 * v * (alt if name == "other" else focus), minlength=n)
    raw = z["raw"][g, op["site"][subset], i]
    np.savez(
        OUT / f"cedarflow-{s}-response-local.npz",
        r=z["r"][g],
        site=op["site"][subset],
        i=i,
        j=j,
        risk=risk,
        enter=u,
        replace=pred["log_complete"][:, 1],
        held=arrival,
        holder=keep,
        focus=focus,
        dist=raw,
    )
    valid = z["known"][g]
    frame = z["frame"].iloc[g[valid]].reset_index(drop=True)
    g, target, risk, focus, arrival = (x[valid] for x in (g, target, risk, focus, arrival))
    pred = {k: v[valid] for k, v in pred.items()}
    stats = {}
    for k, v in pred.items():
        err = (v - target) ** 2
        assert np.isfinite(err).all()
        stats[k] = dict(enter=err[:, 0], replace=err[:, 1], lost=err[:, 2])
    comparisons = [
        ("body", "motion"),
        ("old", "motion"),
        ("peer", "motion"),
        ("motion", "team"),
        ("team", "pressure"),
        ("wrong", "pressure"),
        ("pressure", "marginal"),
    ]
    comparisons += [
        ("team", "axis"),
        ("prior", "axis"),
        ("rotated", "axis"),
        ("axis", "complete"),
        ("log_axis", "log_complete"),
        ("complete", "log_complete"),
        ("marginal", "log_complete"),
    ]
    compare(rows, s, "clock", "chance", frame, stats, comparisons, np.ones(len(frame), bool))
    forecast = pred["log_complete"][:, 0]
    for name, mask in dict(
        opp=g >= 0,
        strong=forecast >= 0.5,
        high=(forecast >= 0.30) & (risk >= 0.15),
        risk=risk >= 0.15,
        cold=risk < 0.03,
        focus=focus,
        far=~focus,
        likely=arrival >= 0.50,
        active=(arrival >= 0.30) & (risk >= 0.15),
    ).items():
        if mask.sum() < 5:
            continue
        for k in ("motion", "pressure", "marginal", "log_complete"):
            for level, task in enumerate(("enter", "replace", "lost")):
                y = target[mask, level]
                p = pred[k][mask, level]
                rows.append(
                    dict(
                        split=s,
                        policy="clock",
                        scope=name,
                        task=task,
                        model=k,
                        n=len(y),
                        hits=y.sum(),
                        score=np.mean((p - y) ** 2),
                        **calibrate(y, p, np.full(len(y), 1 / len(y))),
                    )
                )

    # Multiple candidates: single nominee independently selected by
    # each score. Same denominator and earlier CT slot breaks a tie.
    group, first, count = np.unique((2 * g + op["site"][subset][valid]), return_index=True, return_counts=True)
    assert (np.diff(first) > 0).all()
    assert len(group) == len(first)
    use = count >= 2
    selected = {}
    for name, p in pred.items():
        vmax = np.maximum.reduceat(p[:, 0], first)
        take = np.minimum.reduceat(np.where(p[:, 0] == np.repeat(vmax, count), np.arange(len(g)), len(g)), first)[use]
        selected[name] = {k: 1 - target[take, i].astype(float) for i, k in enumerate(("miss", "no_replace", "no_lost"))}
    compare(
        rows,
        s,
        "clock",
        "nominate",
        frame.iloc[first[use]].reset_index(drop=True),
        selected,
        [("body", "log_complete"), ("marginal", "log_complete"), ("rotated", "axis")],
        np.ones(use.sum(), bool),
    )
    return intervention, delta


if __name__ == "__main__":
    z = read()
    rows = []
    z["op"] = opportunities(z)
    for s in SPLITS:
        score(z, s, rows)

    f = pd.DataFrame(rows)
    f.to_csv(OUT / "cedarflow.csv", index=False, float_format="%.10f")
    print(
        f[
            (f.policy == "review")
            & (f.scope == "all")
            & (f.ref == "both")
            & f.model.isin(["cover", "patch", "gate_patch"])
        ][["split", "model", "base", "score", "gain", "series_low", "series_high", "series_up", "bias", "ece10"]]
        .round(7)
        .to_string(index=False)
    )
