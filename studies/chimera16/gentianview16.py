"""Gentian. Which mobile player deals or takes the first gun damage?

Development only. Reconstruct the Foxglove initial sample: each active gun
kill, every living non-killer with complete half-second history, no own
gun discharge in that span, averaging at least 150 horizontal units/s both
over the last 16 ticks and last 8 ticks. At the kill, forecast the first
untied opposing firearm HP exchange involving this player through +128.
Out means the selected player deals before receiving damage. In means
the reverse. Neither includes no exchange, tied first hits and short rounds
without qualifying contact. No sampling on future events.

Primary comparison is conditional direction Brier with versus without
estimated personal pulses among realized exchanges. Both regressions
train only on exchanges from other groups and predict on all clocks.
This separately tests an ability to call the direction if contact occurs.
A forecast cannot know whether or when it will occur. Other comparisons
integrate all possibilities. Ticks +1..31, +32..63, +64..128 represent
early, middle and late first exchanges respectively. All bins are decided
by damage, not discharge. A 1s lead to damage may involve a shot sooner.

Assume friendly telemetry and approximate contact reports through impact.
Salal screen flags use wall geometry, smoke, field of view and flash
proxies at -16 and the kill, not continuous perception. Personal firearm
and step activity reported by demos is turned into anonymous potential
pulses via Elderberry (2000 and 1100 units respectively, four angular
sectors, 8-tick bins, omit self and remove friendly-matched bins).
No hidden rival location or identity enters the model. No inference of
actual hearing, communication, intention or causal influence is warranted.

Base includes friendly geometry and activity, public roster and clock,
personal turns and strides, health, gear, reload, screen estimates and
flash. Cue adds the most recent two 8-tick pulse bins per channel, front
and non-front flags, and any pulse 16 to 31 ticks ago. Peer replaces that
block with the next eligible same-role teammate, retaining self if alone.
Now and Old use just the last or previous 16-tick flags. Mix interacts
recent pulses with orientation to the friendly marker, proximity, personal
screen and active gun. Turn adds signed alignment of yaw change over
the last 16 ticks with side reports in the preceding 16 ticks, measured
against the earlier gaze. Lag substitutes earlier yaw change and Swap
uses the peer's side flags. Blind requires no personal screen at either
sample. Clean also requires no allied screen and personal readiness
(active gun with ammo, no reload or flash, ignoring firing cooldown).

Ridge with penalty 30 and unpenalized intercept, clipped to [0,1].
Risk estimates any qualifying contact directly, Q estimates dealing
first conditional on that event. Norm divides the two marginal ridge
forecasts with .005 smoothing per channel. Logcue and Logbase check
binary logistic regression on exchanges. Given_time scores realized
phase retrospectively only. Separate hazards train on cases still at
risk at each boundary. Full multiplies the probability of reaching each
phase by its hazard and the phase-specific direction probability, shrunk
halfway toward pooled Q. Timing and Direction add Cue only to the named
component, None uses Base throughout, Flat uses pooled Q for every phase.
Direct is normalized seven-state ridge. Soft fits simultaneous seven-way
multinomial logistic regression. Soft_timing uses the softmax cue model
for total mass per phase with the no-cue model for conditional direction.
Soft_direction does the reverse. Both logistic checks use penalty 8.
Integrated_path sums squared errors for the seven states. Net scores
expected signed damage order (+1 outgoing, -1 incoming, 0 otherwise).

First crossing per round and threshold, ties to highest forecast then row.
Direction counts correct order among all untied encounters at those calls.
Long counts true positives with >=1s lead, lead is median seconds on hits.
Matched compares correct order on identical Full risk calls, counting
non-contacts as zero. Gains are observed minus predicted for calibration,
accuracy differences for Matched and Brier reductions otherwise. Strict
holds out teams, tournament and map. Teams allows shared maps and Maps
holds out only maps. Overlapping checks, 5,000 fixed-fit series bootstrap
replicates, unadjusted exploratory intervals.
"""

from inspect import signature

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load, norm
from elderberryview16 import events, positions, wrap
from exactbridge16 import partners
from foxgloveview16 import matrix, peer_index, sight, sound
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def sample():
    t, raw = load()
    positions(t)
    a = t["past"].copy()
    e, i = t["e"], t["actor"]
    hist = a[e, :, i]
    speed = norm(hist[:, 3, :2] - hist[:, 1, :2]) * 4
    current = norm(hist[:, 3, :2] - hist[:, 2, :2]) * 8
    valid = (hist[:, :, 5] > 0).all(1) & (speed >= 150) & (current >= 150)
    for k in [2, 1, 0]:
        missing = norm(a[:, k, :, :3]) == 0
        a[:, k][missing] = a[:, k + 1][missing]
    t.update(past=a, e=e[valid], actor=i[valid])
    events(t, raw)
    e, i = t["e"], t["actor"]
    quiet = t["own"][e, i, 1].sum(1) == 0
    e, i = e[quiet], i[quiet]
    for key in ("deal", "hurt", "fire", "death"):
        t[key] = t[key][quiet]
    t.update(e=e, actor=i)
    # Rotate anonymous bearings to the earlier gaze. Only events that were
    # already in the past at -16 will contribute to the alignment block.
    pre = dict(r=t["r"], tick=t["tick"], i=t["i"], x=t["x"][:, [0, 0]], past=a, e=e, actor=i)
    events(pre, raw)
    t["report"] = pre["sounds"][e, i, :, 2:]
    t["home"] = i // 5 != t["i"][e] // 5
    return t


def truth(t):
    r = t["r"][t["e"]]
    out = t["deal"] < t["hurt"]
    inc = t["hurt"] < t["deal"]
    valid = out | inc
    lag = np.minimum(t["deal"], t["hurt"])
    phase = np.where(valid, np.searchsorted([31, 63, 128], lag) + 1, 0)
    label = np.where(valid, 2 * phase - inc.astype(int), 0)
    assert valid.sum() == 2682 and len(valid) == 17504
    return dict(r=r, out=out, inc=inc, any=valid, lag=lag, phase=phase, label=label)


def inputs(t):
    e, i = t["e"], t["actor"]
    home = t["home"]
    p = t["past"][e, :, i].astype(float)
    me = p[:, 3]
    side = i[:, None] // 5 == np.arange(10) // 5
    live = t["live"][e]
    ally = side & live & (i[:, None] != np.arange(10))
    marker = np.where(home, t["j"][e], t["i"][e])
    mate = t["x"][e, (~home).astype(int), marker]
    relative = mate[:, :3] - me[:, :3]
    dist = norm(relative)
    bearing = wrap(np.rad2deg(np.arctan2(relative[:, 1], relative[:, 0])) - me[:, 3])
    face = np.cos(np.deg2rad(bearing))
    near = np.exp(-dist / 500)
    d = norm(t["x"][e, 1, :, :3] - me[:, None, :3])
    close = np.exp(-d / 600) * ally
    user = t["weapon"][e, 1, i]
    active = (user != "") & (me[:, 8] > 0) & (me[:, 9] == 0)
    ready = active & (me[:, 14] <= 0)
    rifle = np.isin(user, ["ak47", "galilar", "m4a1", "m4a1_silencer", "m4a1silencer", "famas", "aug", "sg556"])
    scope = np.isin(user, ["awp", "ssg08", "scar20", "g3sg1"])
    suit = np.c_[
        active,
        me[:, 6] / 100,
        me[:, 7] / 5000,
        t["helmet"][e, 1, i],
        me[:, 8].clip(0, 30) / 30,
        me[:, 8] < 4,
        me[:, 9:11],
        me[:, 14] > 0,
        p[:, 1, 14] > 0,
        rifle,
        scope,
    ]
    earlier = sight(t["geom"][:, 0], e, i)
    now = sight(t["geom"][:, 1], e, i)
    screen = np.c_[earlier, now, now[:, 0] * active, now[:, 2] * active, near * now[:, 0]]
    shots = t["own"][e, :, 1].sum(2) > 0
    base = np.c_[
        np.ones(len(e)),
        home,
        i < 5,
        t["seconds"][e] / 90,
        me[:, 13],
        me[:, 5] / 100,
        me[:, 11],
        (p[:, 1, 5] - me[:, 5]) / 100,
        ally.sum(1),
        (live & ~side).sum(1),
        close.max(1),
        close.sum(1),
        (shots * ally).sum(1),
        (shots * close).max(1),
        dist / 1200,
        face,
        near,
        face * near,
        face > 0.95,
        t["own"][e, i, 0].sum(1),
    ]

    def orient(a, b):
        delta = p[:, b, :2] - p[:, a, :2]
        theta = np.deg2rad(p[:, b, 3])
        yaw = wrap(p[:, b, 3] - p[:, a, 3])
        return np.c_[
            np.sin(np.deg2rad(yaw)),
            abs(yaw) / 60,
            abs(yaw) > 10,
            norm(delta) / 60,
            (delta[:, 0] * np.cos(theta) + delta[:, 1] * np.sin(theta)) / 60,
            (delta[:, 1] * np.cos(theta) - delta[:, 0] * np.sin(theta)) / 60,
        ]

    motion = np.c_[orient(0, 1), orient(1, 2), orient(2, 3), abs(me[:, 4]) / 45]
    step, gun, s, g = sound(t, e, i)
    peer = peer_index(e, home)
    report = t["report"].any(2)
    axis = report[:, :, 1].astype(float) - report[:, :, 3]
    trans = np.sin(np.deg2rad(wrap(me[:, 3] - p[:, 1, 3])))
    before = np.sin(np.deg2rad(wrap(p[:, 1, 3] - p[:, 0, 3])))

    def response(move, cue):
        shift = move[:, None] * cue
        return np.c_[shift, shift > 0.2, shift < -0.2, shift * active[:, None]]

    interaction = np.c_[s * active, g * active, s * near, g * near, s * face, g * face, s * now[:, 0], g * now[:, 0]]
    blocks = dict(
        base=base,
        gear=suit,
        move=motion,
        eye=screen,
        step=step,
        gun=gun,
        recent=np.c_[s, g],
        prior=np.c_[step[:, 4], gun[:, 4]],
        other=np.c_[step[peer], gun[peer]],
        mix=interaction,
        turn=response(trans, axis),
        lag=response(before, axis),
        swap=response(trans, axis[peer]),
    )
    stable = "base gear move eye"
    specs = dict(
        base=stable,
        now=stable + " recent",
        old=stable + " prior",
        cue=stable + " step gun",
        step=stable + " step",
        gun=stable + " gun",
        peer=stable + " other",
        nogear="base move eye step gun",
        noeye="base gear move step gun",
        mix=stable + " step gun mix",
        turn=stable + " step gun mix turn",
        lag=stable + " step gun mix lag",
        swap=stable + " step gun mix swap",
    )
    t.update(
        ready=ready,
        step=s,
        gun=g,
        blind=(now[:, 0] + earlier[:, 0]) == 0,
        alone=(now[:, 4] + earlier[:, 4]) == 0,
        multi=peer != np.arange(len(e)),
        turned=abs(wrap(me[:, 3] - p[:, 1, 3])) >= 12,
    )
    return matrix(blocks, specs)


def folds(d, r, split):
    if split == "maps":
        arena = d["map"].to_numpy()[r]
        return [(arena != m, arena == m) for m in np.unique(arena)]
    return list(partners(d, r, 0, "both", split == "strict"))


def logistic(x, y, test):
    """Fixed L2 penalty and Newton iteration sensitivity on training exchanges."""
    beta = np.zeros(x.shape[1])
    beta[0] = np.log((y.sum() + 1) / (len(y) - y.sum() + 1))
    pen = np.eye(len(beta)) * 8
    pen[0, 0] = 0
    for _ in range(10):
        p = expit(x @ beta)
        grad = x.T @ (p - y) + pen @ beta
        hess = (x.T * (p * (1 - p))) @ x + pen
        step = np.linalg.solve(hess, grad)
        beta -= step
        if abs(step).max() < 1e-6:
            break
    return expit(test @ beta)


def forecast(d, x, specs, y):
    r = y["r"]
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(groups, return_index=True, return_inverse=True)
    blocks = [np.flatnonzero(g == q) for q in range(len(ix))]
    n = len(g)
    phase = y["phase"]
    all_rows = np.ones(n, bool)
    targets = np.eye(7)[y["label"]]
    tasks = dict(
        direct=(all_rows, np.c_[targets, phase == 1, y["any"], y["out"], y["inc"]]),
        middle=(phase != 1, (phase == 2)[:, None]),
        late=((phase == 0) | (phase == 3), (phase == 3)[:, None]),
        conditional=(y["any"], y["out"][:, None]),
    )
    for j in [1, 2, 3]:
        tasks["given" + str(j)] = (phase == j, y["out"][:, None])
    cache = {}
    for name, (mask, z) in tasks.items():
        gram = []
        goal = []
        for group in blocks:
            k = group[mask[group]]
            gram.append(x[k].T @ x[k])
            goal.append(x[k].T @ z[k].astype(float))
        cache[name] = (np.stack(gram), np.stack(goal))
    for split in ["strict", "teams", "maps"]:
        selected = specs if split == "strict" else {k: specs[k] for k in ("base", "cue", "step", "gun", "peer", "turn")}
        pred = {key: {name: np.zeros(z.shape) for name, (_, z) in tasks.items()} for key in selected}
        held = folds(d, r[ix], split)
        np.testing.assert_array_equal(sum(te.astype(int) for tr, te in held), np.ones(len(ix)))
        for tr, te in held:
            b = np.flatnonzero(te[g])
            for task, (gram, goal) in cache.items():
                stats = gram[tr].sum(0)
                cov = goal[tr].sum(0)
                for key, c in selected.items():
                    penalty = np.eye(len(c)) * 30
                    penalty[0, 0] = 0
                    w = np.linalg.solve(stats[np.ix_(c, c)] + penalty, cov[c])
                    pred[key][task][b] = (x[np.ix_(b, c)] @ w).clip(0, 1)
            for key in ("base", "cue"):
                c = selected[key]
                a = np.flatnonzero(tr[g] & y["any"])
                pred[key].setdefault("logistic", np.zeros(n))[b] = logistic(
                    x[np.ix_(a, c)], y["out"][a].astype(float), x[np.ix_(b, c)]
                )
                if split == "strict":
                    a = np.flatnonzero(tr[g])
                    strength = {"alpha": 8} if "alpha" in signature(LogisticRegression).parameters else {"C": 0.125}
                    clf = LogisticRegression(**strength, tol=0.0002, max_iter=180)
                    clf.fit(x[np.ix_(a, c[1:])], y["label"][a])
                    pred[key].setdefault("soft", np.zeros((n, 7)))[b] = clf.predict_proba(x[np.ix_(b, c[1:])])
        yield split, {key: derive(z) for key, z in pred.items()}


def derive(z):
    raw = z["direct"]
    direct = raw[:, :7] / raw[:, :7].sum(1, keepdims=True)
    hazards = np.c_[raw[:, 7], z["middle"], z["late"]]
    reach = np.c_[np.ones(len(raw)), np.cumprod(1 - hazards, axis=1)[:, :2]]
    timing = hazards * reach
    pooled = z["conditional"][:, 0]
    separate = np.column_stack([z["given" + str(j)] for j in (1, 2, 3)])
    q = (separate + pooled[:, None]) / 2
    normalized = (raw[:, 9] + 0.005) / (raw[:, 9] + raw[:, 10] + 0.01)
    return dict(
        risk=raw[:, 8],
        q=pooled,
        normalized=normalized,
        clock=timing,
        q_time=q,
        direct=direct,
        logistic=z.get("logistic"),
        soft=z.get("soft"),
    )


def paths(timing, direction):
    split = np.stack([timing * (1 - direction), timing * direction], axis=-1).reshape(len(timing), 6)
    p = np.c_[1 - timing.sum(1), split]
    assert p.min() > -1e-8
    np.testing.assert_allclose(p.sum(1), 1)
    return p


def methods(p):
    plain = p["base"]
    cue = p["cue"]
    extra = {} if cue["soft"] is None else dict(soft=cue["soft"], base_soft=plain["soft"])
    if extra:
        a = extra["soft"]
        b = extra["base_soft"]

        def times(z):
            return z[:, 1::2] + z[:, 2::2]

        extra["soft_timing"] = paths(times(a), b[:, 2::2] / times(b))
        extra["soft_direction"] = paths(times(b), a[:, 2::2] / times(a))
    return dict(
        **extra,
        direct=cue["direct"],
        base_direct=plain["direct"],
        none=paths(plain["clock"], plain["q_time"]),
        timing=paths(cue["clock"], plain["q_time"]),
        direction=paths(plain["clock"], cue["q_time"]),
        full=paths(cue["clock"], cue["q_time"]),
        flat=paths(cue["clock"], cue["q"][:, None]),
        turn=paths(p["turn"]["clock"], p["turn"]["q_time"]),
    )


def binary(d, y, p, t, split, rows):
    event = y["any"]
    r = y["r"]
    strict = split == "strict"
    quiet = t["blind"] & t["alone"] & t["ready"]
    scopes = {"all": np.ones(len(r), bool), "clean": quiet}
    if strict:
        scopes.update(
            blind=t["blind"],
            ready=t["ready"],
            step=t["step"],
            gun=t["gun"],
            multiple=t["multi"],
            turned=t["turned"],
            rescuer=t["home"],
            ally=~t["home"],
        )
    for scope, mask in scopes.items():
        for outcome in ("risk", "q"):
            evaluate = mask & (event if outcome == "q" else True)
            loc = np.flatnonzero(evaluate)
            stats = bootstrap(d, r[loc])
            truth = (event if outcome == "risk" else y["out"])[loc]
            pairs = [("cue", "base"), ("cue", "step"), ("cue", "gun"), ("cue", "peer")]
            if strict and scope in ("all", "clean"):
                pairs.extend(
                    [
                        ("now", "old"),
                        ("cue", "noeye"),
                        ("cue", "nogear"),
                        ("mix", "cue"),
                        ("turn", "mix"),
                        ("turn", "lag"),
                        ("turn", "swap"),
                    ]
                )
            scores = {key: v[outcome] for key, v in p.items()}
            if outcome == "q":
                scores.update(logcue=p["cue"]["logistic"], logbase=p["base"]["logistic"], norm=p["cue"]["normalized"])
                pairs.extend([("logcue", "logbase"), ("cue", "norm")])
                if strict:
                    for key, name in [("cue", "soft"), ("base", "base_soft")]:
                        mat = p[key]["soft"]
                        scores[name] = mat[:, 2::2].sum(1) / mat[:, 1:].sum(1)
                    pairs.extend([("cue", "soft"), ("soft", "base_soft")])
            for name, ref in pairs:
                pred = scores[name][loc]
                loss = (truth - pred) ** 2
                other = (truth - scores[ref][loc]) ** 2
                rows.append(
                    dict(
                        test=outcome,
                        scope=scope,
                        split=split,
                        model=name,
                        ref=ref,
                        n=len(loc),
                        rate=truth.mean(),
                        pred=pred.mean(),
                        acc=((pred >= 0.5) == truth).mean(),
                        brier=loss.mean(),
                        baseline=other.mean(),
                        **stats(other - loss),
                    )
                )
    for age in [1, 2, 3]:
        loc = np.flatnonzero(y["phase"] == age)
        truth = y["out"][loc]
        stats = bootstrap(d, r[loc])
        checks = [("cue", "base"), ("turn", "cue")]
        if strict:
            checks.extend([("turn", "mix"), ("turn", "lag"), ("turn", "swap")])
        for name, ref in checks:
            pred = p[name]["q_time"][loc, age - 1]
            other = p[ref]["q_time"][loc, age - 1]
            rows.append(
                dict(
                    test="given_time",
                    scope="all",
                    cut=age,
                    split=split,
                    model=name,
                    ref=ref,
                    n=len(loc),
                    rate=truth.mean(),
                    pred=pred.mean(),
                    brier=((truth - pred) ** 2).mean(),
                    **stats((truth - other) ** 2 - (truth - pred) ** 2),
                )
            )


def evaluate(d, t, y, p, split, rows):
    r = y["r"]
    pred = methods(p)
    target = np.eye(7)[y["label"]]
    scopes = {"all": np.ones(len(r), bool)}
    if split == "strict":
        scopes.update(clean=t["blind"] & t["alone"] & t["ready"], blind=t["blind"])

    def losses(q):
        net = q[:, 2::2].sum(1) - q[:, 1::2].sum(1)
        return dict(
            path=((q - target) ** 2).sum(1),
            net=(net - (y["out"].astype(float) - y["inc"])) ** 2,
            late=(q[:, 5:].sum(1) - (y["phase"] == 3)) ** 2,
            risk=(1 - q[:, 0] - y["any"]) ** 2,
        )

    score = {k: losses(v) for k, v in pred.items()}
    for scope, mask in scopes.items():
        stats = bootstrap(d, r[mask])
        checks = [
            ("full", "direct"),
            ("full", "none"),
            ("timing", "none"),
            ("full", "timing"),
            ("direction", "none"),
            ("full", "flat"),
            ("turn", "full"),
            ("direct", "base_direct"),
        ]
        if split == "strict":
            checks.extend(
                [
                    ("full", "soft"),
                    ("soft", "base_soft"),
                    ("soft_timing", "base_soft"),
                    ("soft", "soft_timing"),
                    ("soft_direction", "base_soft"),
                ]
            )
        for name, ref in checks:
            for key, loss in score[name].items():
                base = score[ref][key][mask]
                rows.append(
                    dict(
                        test="integrated_" + key,
                        split=split,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        brier=loss[mask].mean(),
                        baseline=base.mean(),
                        **stats(base - loss[mask]),
                    )
                )
    if split == "strict":
        calls(d, t, y, pred, rows)


def calls(d, t, y, pred, rows):
    r = y["r"]
    tick = t["tick"][t["e"]]
    allrows = np.ones(len(r), bool)
    for scope, mask in {"all": allrows, "blind": t["blind"], "clean": t["blind"] & t["alone"] & t["ready"]}.items():
        for target in ("risk", "late", "out", "in"):
            if scope != "all" and target in ("out", "in"):
                continue
            cuts = {
                "risk": [0.25, 0.40, 0.55],
                "late": [0.12, 0.20, 0.30],
                "out": [0.15, 0.25, 0.40],
                "in": [0.15, 0.25, 0.40],
            }[target]
            truth = dict(risk=y["any"], late=y["phase"] == 3, out=y["out"], **{"in": y["inc"]})[target]
            for cut in cuts:
                for model in ("full", "direct", "none", "soft", "base_soft"):
                    z = pred[model]
                    out = z[:, 2::2].sum(1)
                    inc = z[:, 1::2].sum(1)
                    prob = {"risk": 1 - z[:, 0], "late": z[:, 5:].sum(1), "out": out, "in": inc}[target]
                    ids = first(r, tick, prob, mask & (prob >= cut))
                    if len(ids) < 15:
                        continue
                    correct = truth[ids]
                    lag = y["lag"][ids[correct]]
                    named = ((out[ids] >= inc[ids]) == y["out"][ids]) & y["any"][ids]
                    rows.append(
                        dict(
                            test="calls_" + target,
                            scope=scope,
                            split="strict",
                            model=model,
                            cut=cut,
                            n=len(ids),
                            rounds=len(np.unique(r[mask])),
                            hits=correct.sum(),
                            rate=correct.mean(),
                            pred=prob[ids].mean(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            long=(lag >= 64).sum(),
                            dealt=y["out"][ids].sum(),
                            received=y["inc"][ids].sum(),
                            direction=named.sum(),
                            **bootstrap(d, r[ids])(correct - prob[ids]),
                        )
                    )
                    if target == "risk" and model in ("full", "soft") and cut == 0.4 and scope == "all":
                        for status in (correct & named & (y["lag"][ids] >= 64), correct & ~named, ~correct):
                            a = ids[status & t["blind"][ids] & t["step"][ids]]
                            if len(a):
                                k = a[prob[a].argmax()]
                                print(
                                    model,
                                    "case r,tick,slot,risk,out,in,ready,shot,deal,received",
                                    r[k],
                                    tick[k],
                                    t["actor"][k],
                                    prob[k],
                                    out[k],
                                    inc[k],
                                    t["ready"][k],
                                    t["fire"][k],
                                    t["deal"][k],
                                    t["hurt"][k],
                                )
                    if model == "full" and target == "risk":
                        for method in ["direct", "timing", "none", "flat", "turn", "soft"]:
                            q = pred[method][ids]
                            forecast = q[:, 2::2].sum(1) >= q[:, 1::2].sum(1)
                            right = (forecast == y["out"][ids]) & y["any"][ids]
                            rows.append(
                                dict(
                                    test="matched",
                                    scope=scope,
                                    split="strict",
                                    model="full",
                                    ref=method,
                                    cut=cut,
                                    n=len(ids),
                                    hits=correct.sum(),
                                    direction=named.sum(),
                                    other=right.sum(),
                                    **bootstrap(d, r[ids])(named.astype(float) - right),
                                )
                            )


def main():
    t = sample()
    d = development()[0]
    y = truth(t)
    x, spec = inputs(t)
    rows = []
    for split, p in forecast(d, x, spec, y):
        binary(d, y, p, t, split, rows)
        evaluate(d, t, y, p, split, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gentianview.csv", index=False, float_format="%.8f")
    print(
        df.query("scope=='all' and split=='strict' and test in ('risk','q','given_time','integrated_path')")[
            ["test", "cut", "model", "ref", "n", "acc", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        df.query("scope=='all' and model=='full' and test.str.startswith('calls')")[
            ["test", "cut", "n", "hits", "pred", "rate", "lead", "long", "dealt", "received", "direction"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
