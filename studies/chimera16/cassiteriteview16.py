"""Cassiterite. Does a helper's angle imply an opportunity or just danger?

Use Cerussite's active development pauses 32 ticks after an opposing gun
injury and all surviving teammates of the recipient. Marginal forecasts
for each helper use friendly state and telemetry, roster counts, public
map geometry and coarse potential audio/visual cues. Killers and living
enemy poses are never supplied to the models. Nominal gun and footstep
radii (2000,1100) and bearings from the eight ticks ending at impact
are estimates only. Suppress bins with a possible other friendly emitter.
This assumes a team could share rough reports, not that anyone heard,
noticed or communicated anything.

Primary endpoint clean: deal gun HP to the gunner, avoid all gun HP
from that gunner and survive for five seconds from the pause or to round
end. Actors with no fight, including cases of an already-dead gunner, stay
in the denominator. Primary comparison: factor vs direct on identical
inputs, fitting P(contact) times P(clean | contact) on training demos.
Contact is any gun HP exchange between the candidate and original gunner
in those five seconds. Test rows are never selected by actual contact.
All other tests are exploratory. Repeated injuries and overlapping clocks
remain. Bootstrap whole series, treating the refits as fixed.

Avoid means survive without opposing gun HP from ANY enemy plus hit the
gunner. Risk means taking gun HP from the original gunner and not
damaging them. Stable adds continuous net favorable casualty differential
from +3s to +5s for the injured side to clean. Late adds no gunfire by or
gun HP to/from the helper before one second to clean. Win adds winning
the round to clean. Screen and smoke proxies may miss vision changes.

Simple includes distance, activity, movement and estimated coarse gun
and step bearings. Wall adds Cerussite's directed nav and static sight
probes. Base adds readiness, flash and estimated smoke along the ray
to the injury marker. Gun casts a fan at five ranges along the helper's
coarse bearing and +/-12 degrees. It measures which test points could
see the injury marker and the helper before and after moving, proximity
to the updated crosshair, and angular overlap with the recipient's own
report. This does not triangulate or track any real attacker. Old freezes
the helper's orientation. Rotated offsets the fan by 90 degrees and peer
cyclically assigns these features to another responder if present.
Direct adds an analogous fan for potential steps. These hypothetical
rays ignore smoke and use only static geometry at the original eye height.

Score gains are reductions in summed Brier loss per injury, preserving
all marginal targets. Strict excludes both teams, event and map, teams
admits the map and maps excludes only the map. If_contact is conditional
Brier among the realized exchanges for diagnosis only. Joint prefixes
use the two-stage factorization. Rate multiplies contact by the training
base rate given contact. Shrink increases the direct ridge penalty tenfold,
shrunk_factor increases just the conditional penalty. Logit is a separate
direct regularized logistic control. Secondary controls are exploratory.

Rank always names one helper. Danger selects highest contact probability.
Choice restricts to at least two options. Short requires a gun report,
distance <=1400 and estimated travel <=500 units to line of sight.
Quiet adds no shot or gun injury after impact plus no estimated screen
at ticks 0,8,16. Margin subtracts risk from clean, half subtracts half
risk. Net means clean minus risk for that player. Rate differences only
describe the named players' observed outcomes. Reassigning behavior would
change the outcome distribution. First retains earliest threshold crossing
per round, other names the nearest helper on the same pause, and median
is seconds to damage among correct calls. Observed reports quiet gun
cues within 1400 and valid snaps (except layer all), residual vs joint_base.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from cerussiteview16 import design, geometry, labels
from foxgloveview16 import matrix
from history16 import OUT, development
from lazuliteview16 import assemble
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def outcomes(t, z, give, take, side):
    b, k = z["b"], z["k"]
    r = t["r"][b]
    slot = t["order"][b, k]
    pos = (r * 10 + slot) * 1000000 + t["clock"][b]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    hp = raw[
        (raw[:, 5] == 0)
        & (raw[:, 4] == 1)
        & (raw[:, 2] >= 0)
        & (raw[:, 3] >= 0)
        & (raw[:, 2] // 5 != raw[:, 3] // 5)
        & (raw[:, 6] > 0)
    ]

    def lag(v, col):
        keys = np.sort((v[:, 0] * 10 + v[:, col]) * 1000000 + v[:, 1])
        return np.minimum(9999, np.r_[keys, 10**15][np.searchsorted(keys, pos + 1)] - pos)

    incoming = lag(hp, 3)
    fire = lag(raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)], 2)
    dt = t["dt"][b, k]
    contact = (give <= 320) | (take <= 320)
    clean = (give <= 320) & (take > 320) & (dt > 320)
    risk = (give > 320) & (take <= 320)
    assert (incoming <= take).all()
    late = clean & (np.minimum.reduce([fire, incoming, lag(hp, 2)]) >= 64)
    y = dict(
        contact=contact,
        clean=clean,
        risk=risk,
        avoid=clean & (incoming > 320),
        stable=clean & side["hold"][b],
        late=late,
        win=clean & side["win"][b],
        live=(give <= 320) & (dt > 320),
    )
    z.update(incoming=incoming, fire=fire, give=give, take=take, dt=dt)
    return y


def smoke(d, t, b, k):
    # Ray to the injury marker, replacing the recipient by their last
    # pre-hit position. No other nonfriendly object is queried.
    pose = np.zeros((len(t["r"]), 1, 10, 15), "f")
    pose[:, 0, :5] = t["now"]
    pose[:, 0, 5, :3] = t["origin"]
    pose[:, 0, 5, 5] = 100
    blocked = np.zeros((len(pose), 5), bool)
    meta = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    for (s, m), ix in meta.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz") as f:
            blocked[ix] = render(meta.iloc[ix], pose[ix], f)[:, 0, :5, 5] > 0
    return blocked[b, k]


def bearing(p):
    return np.degrees(np.arctan2(p[..., 1], p[..., 0]))


def sector(d, t, z, kind=1, offset=0):
    # 15 hypothetical map points, no actual rival poses or sightline.
    # Projection uses impact-time listener eye and rounded world bearing.
    b, k = z["b"], z["k"]
    was = t["was"][b, k]
    now = t["now"][b, k]
    v = t["j"][b] % 5

    def eye(u):
        e = u[:, :3].astype(float).copy()
        e[:, 2] += 64 - 18 * u[:, 11]
        return e

    then, here = eye(was), eye(now)
    marker = t["origin"][b] + [0, 0, 45]
    angle = was[:, 3] + t["sector"][b, k, kind] + offset
    delta = np.deg2rad(angle[:, None] + np.array([-12, 0, 12]))
    unit = np.stack([np.cos(delta), np.sin(delta), np.zeros_like(delta)], axis=-1)
    probes = then[:, None, None] + unit[:, :, None] * np.array([200, 425, 750, 1150, 1650])[None, None, :, None]
    probes = probes.reshape(len(b), 15, 3)
    heard = t["heard"][b, k, kind]
    links = np.zeros((len(b), 3, 15), bool)
    for name, idx in d.iloc[t["r"][b]].groupby("map").indices.items():
        a = idx[heard[idx]]
        if not len(a):
            continue
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for i, src in enumerate([marker, then, here]):
            start = np.broadcast_to(src[a, None], probes[a].shape)
            links[a, i] = clear(scene, start.reshape(-1, 3), probes[a].reshape(-1, 3)).reshape(-1, 15)
        del mesh, scene, tri
    anchor, prior, current = links.transpose(1, 0, 2)
    seen = current & anchor
    recent = seen & ~prior
    lost = prior & anchor & ~current
    new_bearing = bearing(probes - here[:, None])
    center = t["was"][b, v, 3] + t["sector"][b, v, kind]
    overlap = (cosine(bearing(probes - marker[:, None]) - center[:, None]) > cosine(22.5)) & t["heard"][
        b, v, kind, None
    ]
    flash = now[:, 14] > 0
    ready = z["ready"] & ~flash

    def angle_fit(yaw):
        error = abs(wrap(new_bearing - yaw[:, None]))
        aim = np.exp(-error / 10) * seen
        return np.c_[
            aim.max(1),
            aim.mean(1),
            aim.max(1) * ready,
            (aim * recent).max(1),
            (aim * overlap).max(1),
            seen.any(1) & (aim.max(1) < 0.2),
        ]

    open_ = seen.mean(1)
    common = overlap & seen
    basic = np.c_[
        open_,
        seen.any(1),
        current.mean(1),
        anchor.mean(1),
        recent.mean(1),
        lost.mean(1),
        common.mean(1),
        common.any(1),
        ready * open_,
        z["quiet"] * open_,
    ]
    return basic, angle_fit(now[:, 3]), angle_fit(was[:, 3])


def features(d, t, z, x, f):
    b, k = z["b"], z["k"]
    n = len(b)
    me = t["now"][b, k]
    was = t["was"][b, k]
    shade = smoke(d, t, b, k)
    flashed = me[:, 14] > 0
    ready = z["ready"] & ~flashed
    state = np.c_[
        me[:, 5] < 50,
        me[:, 5] < 25,
        me[:, 6] > 0,
        me[:, 8].clip(0, 30) / 30,
        me[:, 9],
        (me[:, 8] == 0),
        me[:, 7] < 2000,
        flashed & (was[:, 14] > 0),
        flashed != (was[:, 14] > 0),
        ready,
        z["line"] & shade,
        z["noise"] & shade,
        shade,
        ready * z["noise"],
        z["aligned"] & ready,
        z["quiet"] & z["aligned"],
        t["heard"][b, t["j"][b] % 5, :],
    ]
    arc, aim, stale = sector(d, t, z)
    back, wrong, _ = sector(d, t, z, offset=90)
    steps, foot, _ = sector(d, t, z, kind=0)
    z.update(
        shade=shade,
        cone=arc[:, 0] > 0,
        matched=arc[:, 7] > 0,
        centered=aim[:, 0] > 0.36,
        ready_now=ready,
        flash=flashed,
        opening=arc[:, 4] > 0,
    )
    nested = np.full((len(t["r"]), 5), -1)
    nested[b, k] = np.arange(n)
    ids = nested[b[:, None], (k[:, None] + np.arange(1, 6)) % 5]
    other = ids[np.arange(n), (ids >= 0).argmax(1)]

    def append(whole):
        return (np.asarray(whole).astype(float)) / 1.5

    block = dict(
        simple=x[:, f["base"]],
        geo=x[:, np.setdiff1d(f["forward"], f["base"])],
        ready=append(state),
        arc=append(arc),
        aim=append(aim),
        stale=append(stale),
        rotated=append(np.c_[back, wrong]),
        peer=append(np.c_[arc, aim][other]),
        step=append(np.c_[steps, foot]),
    )
    base = "simple geo ready"
    return matrix(
        block,
        dict(
            simple="simple",
            wall="simple geo",
            base=base,
            cone=base + " arc",
            gun=base + " arc aim",
            old=base + " arc stale",
            rotated=base + " rotated",
            peer=base + " peer",
            direct=base + " arc aim step",
        ),
    )


def choices(d, t, z, y, p, rows, split):
    # Same-pause choice on two competing helpers with a plausible
    # response. Require both reach proxies <= 500 and a gun report.
    # Compare actual outcomes, never interventions.
    b = z["b"]

    def top(q, mask):
        ids = np.flatnonzero(mask)
        a = ids[np.lexsort((z["k"][ids], -q[ids], b[ids]))]
        return a[np.r_[True, np.diff(b[a]) != 0]]

    eligible = (z["reach"] <= 500) & z["noise"] & z["valid"] & (z["gap"] <= 1400)
    for name, ok in (("all", b >= 0), ("short", eligible), ("quiet", eligible & z["quiet"])):
        good = ok & (np.bincount(b, ok)[b] >= 2)
        if not good.any():
            continue
        contact = p["direct"]["contact"]
        predicted = p["factor"]["clean"]
        risk = p["factor"]["risk"]
        ref = top(contact, good)
        ci = bootstrap(d, z["r"][ref])
        for model, q in [
            ("direct", p["direct"]["clean"]),
            ("factor", predicted),
            ("margin", predicted - risk),
            ("half", predicted - 0.5 * risk),
            ("earliest", -z["gap"]),
            ("simple", p["simple"]["clean"]),
            ("direct_margin", p["direct"]["clean"] - p["direct"]["risk"]),
        ]:
            a = top(q, good)
            np.testing.assert_array_equal(b[a], b[ref])
            if name == "short" and split == "strict" and model == "margin":
                # Descriptive replay examples chosen after scoring.
                for mask in (y["clean"][a] & y["risk"][ref], y["risk"][a] & y["clean"][ref]):
                    pick = np.flatnonzero(mask)
                    if not len(pick):
                        continue
                    best = pick[(q[a[pick]] - q[ref[pick]]).argmax()]
                    i = a[best]
                    j = b[i]
                    pair = np.array([i, ref[best]])
                    row = d.iloc[z["r"][i]]
                    print(
                        "pair",
                        row.demo,
                        row["round"],
                        t["seconds"][j],
                        "victim",
                        t["j"][j] + 1,
                        "chosen/danger",
                        t["order"][j, z["k"][pair]] + 1,
                        "p",
                        q[pair],
                        "risk",
                        risk[pair],
                        "reach",
                        z["reach"][pair],
                        "turn",
                        z["turn"][pair],
                        "give/take",
                        z["give"][pair],
                        z["take"][pair],
                        "stable",
                        y["stable"][pair],
                        "win",
                        y["win"][pair],
                    )
            for label, v in (("net", y["clean"] * 1.0 - y["risk"]), ("stable", y["stable"])):
                rows.append(
                    dict(
                        scope="choice_" + name,
                        split=split,
                        label=label,
                        model=model,
                        reference="danger",
                        n=len(a),
                        hits=v[a].sum(),
                        other=v[ref].sum(),
                        different=(a != ref).sum(),
                        clean=y["clean"][a].sum(),
                        risk=y["risk"][a].sum(),
                        late=y["late"][a].sum(),
                        stable=y["stable"][a].sum(),
                        contact=y["contact"][a].sum(),
                        peer_clean=y["clean"][ref].sum(),
                        peer_risk=y["risk"][ref].sum(),
                        **ci(v[a] * 1.0 - v[ref]),
                    )
                )


def logistic(x, v, train, test):
    """Strong nonlinear-link control, strict split for clean and risk."""
    from scipy.optimize import minimize
    from scipy.special import expit

    control = x[train]
    y = v[train]
    mean = control[:, 1:].mean(0)
    control[:, 1:] -= mean
    w = np.zeros((x.shape[1], y.shape[1]))
    prior = y.mean(0)
    w[0] = np.log(prior / (1 - prior))
    # Reparameterize by training-only curvature near the base rates.
    hessian = 0.05 * (control.T @ control) + 2.5 * np.eye(len(w))
    transform = np.linalg.inv(np.linalg.cholesky(hessian).T)
    reset = w.copy()

    def target(flat):
        weight = reset + transform @ flat.reshape(w.shape)
        scores = control @ weight
        cost = np.sum(np.logaddexp(0, scores) - y * scores) + 1.25 * np.sum(weight[1:] ** 2)
        grad = control.T @ (expit(scores) - y)
        grad[1:] += 2.5 * weight[1:]
        return cost, (transform.T @ grad).ravel()

    result = minimize(target, np.zeros(w.size), jac=True, method="L-BFGS-B", options={"maxiter": 65, "ftol": 1e-7})
    w = reset + transform @ result.x.reshape(w.shape)
    w[0] -= mean @ w[1:]
    return expit(x[test] @ w), result.nit, result.success


def fits(d, z, x, f, y):
    # Fit joint and conditional heads only on their own training pools.
    from exactbridge16 import partners

    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[z["r"]]
    _, ii, g = np.unique(groups, return_index=True, return_inverse=True)
    r = z["r"][ii]
    arena = d["map"].to_numpy()[r]
    groups = [np.flatnonzero(g == q) for q in range(len(ii))]
    by = [a[y["contact"][a]] for a in groups]
    labels = np.column_stack(list(y.values())).astype(float)
    gg, cc = [np.stack([x[a].T @ x[a] for a in v]) for v in [groups, by]]
    # Every output except contact implies a contact. Hence X'Y shared.
    xy = np.stack([x[a].T @ labels[a] for a in groups])
    assert all((~target | y["contact"]).all() for target in y.values())
    for split in ["strict", "teams", "maps"]:
        folds = (
            [(arena != key, arena == key) for key in np.unique(arena)]
            if split == "maps"
            else list(partners(d, r, 0, "both", split == "strict"))
        )
        np.testing.assert_array_equal(sum(te.astype(int) for tr, te in folds), np.ones(len(ii)))
        values = {}
        diagnostics = []
        logistic_labels = np.column_stack([y["clean"], y["risk"]]).astype(float)
        direct = x[:, f["direct"]].copy(order="C")
        logit = np.zeros_like(logistic_labels)
        for tr, te in folds:
            train = gg[tr].sum(0)
            events = cc[tr].sum(0)
            rhs = xy[tr].sum(0)
            rows = np.flatnonzero(te[g])
            if split == "strict":
                logit[rows], length, valid = logistic(direct, logistic_labels, tr[g], rows)
                diagnostics.append((length, valid))
            for model, c in f.items():
                test = x[np.ix_(rows, c)]

                def solve(stat, penalty=25, c=c, test=test, rhs=rhs):
                    matrix = stat[np.ix_(c, c)] + penalty * np.eye(len(c))
                    matrix[0, 0] -= penalty
                    return (test @ np.linalg.solve(matrix, rhs[c])).clip(0, 1)

                pred = solve(train)
                values.setdefault(model, np.zeros_like(labels))[rows] = pred
                if model in ("base", "direct", "gun", "peer", "old", "rotated", "simple"):
                    name = "factor" if model == "direct" else "joint_" + model
                    q = solve(events)
                    if model == "direct":
                        values.setdefault("rate", np.zeros_like(labels))[rows] = pred[:, :1] * (rhs[0] / rhs[0, 0])
                        values.setdefault("shrink", np.zeros_like(labels))[rows] = solve(train, penalty=250)
                        values.setdefault("shrunk_factor", np.zeros_like(labels))[rows] = pred[:, :1] * solve(
                            events, penalty=250
                        )
                    q[:, 0] = 1
                    values.setdefault(name, np.zeros_like(labels))[rows] = pred[:, :1] * q
                    values.setdefault("cond_" + model, np.zeros_like(labels))[rows] = q
        p = {key: dict(zip(y, v.T, strict=True)) for key, v in values.items()}
        if split == "strict":
            p["logit"] = dict(zip(["clean", "risk"], logit.T, strict=True))
            print("logit folds, mean iterations/convergence", len(diagnostics), np.mean(diagnostics, axis=0))
        yield split, p


def score(d, t, z, y, p, split, rows):
    b = z["b"]
    n = len(t["r"])
    ci = bootstrap(d, t["r"])

    def agg(a):
        return np.bincount(b, weights=a, minlength=n)

    for label, val in y.items():
        loss = {key: agg((v[label] - val) ** 2) for key, v in p.items() if not key.startswith("cond") and label in v}
        if label in ("clean", "risk"):
            controls = [("factor", "rate"), ("factor", "shrink"), ("shrunk_factor", "factor"), ("direct", "shrink")]
            if split == "strict":
                controls.extend([("factor", "logit"), ("logit", "direct")])
            for key, other in controls:
                rows.append(
                    dict(
                        scope="score",
                        split=split,
                        label=label,
                        model=key,
                        reference=other,
                        n=n,
                        hits=val.sum(),
                        pred=p[key][label].sum() / n,
                        rate=val.sum() / n,
                        loss=loss[key].mean(),
                        **ci(loss[other] - loss[key]),
                    )
                )
        for key, other in [
            ("wall", "simple"),
            ("base", "wall"),
            ("gun", "base"),
            ("gun", "old"),
            ("gun", "rotated"),
            ("gun", "peer"),
            ("direct", "gun"),
            ("factor", "direct"),
            ("joint_base", "base"),
            ("factor", "joint_base"),
            ("factor", "joint_simple"),
            ("joint_gun", "joint_old"),
            ("joint_gun", "joint_peer"),
            ("joint_gun", "joint_rotated"),
        ]:
            if label == "contact" and (key.startswith("joint") or key == "factor"):
                continue
            if label != "clean" and (key, other) not in [
                ("gun", "base"),
                ("direct", "gun"),
                ("factor", "direct"),
                ("factor", "joint_base"),
                ("factor", "joint_simple"),
            ]:
                continue
            rows.append(
                dict(
                    scope="score",
                    split=split,
                    label=label,
                    model=key,
                    reference=other,
                    n=n,
                    hits=val.sum(),
                    pred=p[key][label].sum() / n,
                    rate=val.sum() / n,
                    loss=loss[key].mean(),
                    **ci(loss[other] - loss[key]),
                )
            )
    # Conditional score audit on observed contacts. Never used for alerts.
    eng = y["contact"]
    stats = bootstrap(d, z["r"][eng])
    for label in ("clean", "risk", "stable"):
        for model, reference in (
            ("gun", "base"),
            ("direct", "gun"),
            ("gun", "old"),
            ("gun", "rotated"),
            ("gun", "peer"),
            ("direct", "simple"),
        ):
            v = y[label][eng]
            q = p["cond_" + model][label][eng]
            q0 = p["cond_" + reference][label][eng]
            rows.append(
                dict(
                    scope="if_contact",
                    split=split,
                    label=label,
                    model=model,
                    reference=reference,
                    n=len(v),
                    hits=v.sum(),
                    pred=q.mean(),
                    rate=v.mean(),
                    loss=np.mean((v - q) ** 2),
                    **stats((v - q0) ** 2 - (v - q) ** 2),
                )
            )

    # Choose one helper per injury irrespective of whether combat follows.
    def top(v):
        order = np.lexsort((z["k"], -v, b))
        a = order[np.r_[True, np.diff(b[order]) != 0]]
        np.testing.assert_array_equal(b[a], np.arange(n))
        return a

    ranking = dict(
        nearest=top(-z["gap"]),
        cost=top(-z["reach"] - 0.0001 * z["gap"]),
        danger=top(p["direct"]["contact"]),
        base=top(p["base"]["clean"]),
        direct=top(p["direct"]["clean"]),
        factor=top(p["factor"]["clean"]),
        margin=top(p["factor"]["clean"] - p["factor"]["risk"]),
    )
    for model, a in ranking.items():
        for label in ("clean", "risk", "stable", "late"):
            v = y[label]
            rows.append(
                dict(
                    scope="rank",
                    split=split,
                    label=label,
                    model=model,
                    reference="danger",
                    n=n,
                    hits=v[a].sum(),
                    rate=v[a].mean(),
                    **ci(v[a].astype(float) - v[ranking["danger"]]),
                )
            )
    choices(d, t, z, y, p, rows, split)
    # Alert thresholds fixed across splits. Compare same-clock alternatives.
    for model in ("direct", "factor", "joint_base"):
        if split != "strict" and model != "factor":
            continue
        for label, thresholds in (("clean", (0.1, 0.15)), ("risk", (0.15, 0.25)), ("late", (0.05, 0.08))):
            for cut in thresholds:
                q = p[model][label]
                a = first(z["r"], z["clock"], q, q >= cut)
                if len(a) < 25:
                    continue
                v = y[label][a]
                stats = bootstrap(d, z["r"][a])(v.astype(float))
                seconds = (z["take"] if label == "risk" else z["give"])[a[v]] / 64
                rows.append(
                    dict(
                        scope="first",
                        split=split,
                        label=label,
                        model=model,
                        reference="nearest",
                        cut=cut,
                        n=len(a),
                        hits=v.sum(),
                        rate=v.mean(),
                        pred=q[a].mean(),
                        low=stats["low"],
                        high=stats["high"],
                        median=np.median(seconds) if len(seconds) else np.nan,
                        other=y[label][ranking["nearest"][b[a]]].sum(),
                        danger=y[label][ranking["danger"][b[a]]].sum(),
                        clean=y["clean"][a].sum(),
                        risk=y["risk"][a].sum(),
                        stable=y["stable"][a].sum(),
                        late=y["late"][a].sum(),
                    )
                )
                if split == "strict" and model == "factor" and label == "clean" and cut == 0.1:
                    for group in (y["late"] & y["win"], y["risk"]):
                        ix = a[group[a] & z["noise"][a] & z["quiet"][a]]
                        if len(ix) == 0:
                            continue
                        i = ix[q[ix].argmax()]
                        j = b[i]
                        row = d.iloc[z["r"][i]]
                        print(
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][i]] + 1,
                            "p",
                            q[i],
                            "risk",
                            p[model]["risk"][i],
                            "gap/reach",
                            z["gap"][i],
                            z["reach"][i],
                            "bearing,turn",
                            z["sector"][i],
                            z["turn"][i],
                            "fire give take die",
                            z["fire"][i],
                            z["give"][i],
                            z["take"][i],
                            z["dt"][i],
                            "net",
                            t["net"][j],
                            "stable",
                            y["stable"][i],
                            "centered",
                            z["centered"][i],
                        )
    if split != "strict":
        return
    # Observed tactical outcomes and excess vs model without fine angles.
    ready = z["ready_now"]
    short = z["reach"] <= 250
    mask = z["valid"] & z["quiet"] & z["noise"] & (z["gap"] <= 1400)
    for layer, src in dict(
        all=b >= 0,
        quiet=mask,
        blocked=mask & ~z["line"],
        new=mask & z["new"],
        access=mask & short,
        deep=mask & ~short,
        cone=mask & z["cone"] & ready,
    ).items():
        for name, flag in dict(
            all=b >= 0,
            aligned=z["aligned"],
            centered=z["centered"],
            off=~z["centered"],
            overlap=z["matched"],
            smoke=z["shade"],
            flash=z["flash"],
            step=t["heard"][b, z["k"], 0],
        ).items():
            a = src & flag
            if a.sum() < 60:
                continue
            v = y["clean"][a]
            stats = bootstrap(d, z["r"][a])(v - p["joint_base"]["clean"][a])
            rows.append(
                dict(
                    scope="observed",
                    split=split,
                    label="clean",
                    model=layer,
                    reference=name,
                    n=a.sum(),
                    hits=v.sum(),
                    rate=v.mean(),
                    pred=p["factor"]["clean"][a].mean(),
                    risk=y["risk"][a].sum(),
                    stable=y["stable"][a].sum(),
                    late=y["late"][a].sum(),
                    contact=y["contact"][a].sum(),
                    **stats,
                )
            )


def main():
    d = development()[0]
    t = assemble(d)
    b, k = np.where(t["ally"])
    _, give, take, side = labels(d, t, b, k)
    x, f, z = design(t, b, k, *geometry(d, t, b, k))
    y = outcomes(t, z, give, take, side)
    x, f = features(d, t, z, x, f)
    print("Eligible", len(b), len(np.unique(z["r"])), len(t["r"]), {key: v.sum() for key, v in y.items()})
    rows = []
    for split, p in fits(d, z, x, f, y):
        score(d, t, z, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "cassiteriteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
