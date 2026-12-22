"""Omphacite. Does hit prediction transfer from other missed shots?

Development spectator data. Follow Jadeite's opening miss and first retry
in outside shooters at the nonlethal helper wound. Forecast at the end of
the miss through first trio death inclusive, wound +16 ticks, original kill
+128 ticks or round end. Immediate means opposing gun damage on the first
retry, early the same event within six ticks. Ignore later hits. No filter
on survival or remaining exposure. Exact is Brier over 15 retry ticks on
which the shooter could deal immediate damage and one residual class.

The source is every firearm report without same-tick opposing gun damage
with another report by this actor in the same round within 15 ticks.
Require a Refuge injury anchor within 320 ticks by the miss, a pose through
the miss no more than eight ticks old and a living shooter and opponent
at the pose. Consecutive misses produce overlapping pairs. Predict damage
on the next report. Use only source demos from the training partition in
each fit. Broad results condition on a retry, never on its observed delay.
The main forecast does not require a retry. Hold Jadeite Named retry
probabilities fixed and combine one impact estimate per possible delay.
Use Jadeite's updated opponent mask in the target and the source pose
mask in Broad. These are estimates of alignment, not visibility, actual
sensation, intended targets, or the causal effects of a shot.

Simple uses angles to approximate body centers, facing pressure, distance,
pose age, prior discharge gap and equipment. Timed adds hypothetical
latency. Local fits that same design on Jadeite training retries. Compact fits
Simple on those training retries. Blind removes outgoing aim. Angle uses a compact subset. Ageless omits pose age.
Move adds lateral and vertical offsets and projects current strides forward to miss +6 ticks.
No extrapolation of aim. Reverse mirrors that movement at scoring. Other
fixed-fit controls use a teammate's heading at the same position, an
earlier heading, or a reversed latency order. Blend averages Adaptive
and Timed hit forecasts. The direct binary models, retry hazard, estimated
later damage conditional on a second miss and round pricing follow Jadeite.
Only diagnostic Oracle observes future event flags at scoring.

Retain all Jadeite demo exclusions, first reading and unique report checks.
Broad first is earliest qualifying pair per round. Pose freshness means
an age of at most two ticks. Active requires a discharge in the preceding
ten ticks. Six requires six scheduled ticks left. Gains are first minus
second Brier, with 10,000 overlapping whole-series bootstrap resamples
holding forecasts fixed. Unadjusted intervals. Calibration and first
crossing alarms give predicted and observed rates. Highest score at first
threshold crossing per round. Lead in seconds on hits at 64 Hz.
"""

import jadeitecue16 as g
import numpy as np
import pandas as pd
from enstatitecue16 import OUT, TICKS, expit, logistic, passage, transform
from hedenbergitecue16 import position


def extra():
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, j, g, k, hp = f["events"].T
    assert t.min() >= 0 and t.max() < 10**7
    key = (10 * r.astype(np.int64) + i) * 10**7 + t
    fire = (i >= 0) & (k == 2) & (g == 1)
    harm = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (g == 1) & (k == 0) & (hp > 0)
    source = np.unique(key[fire])
    landed = np.isin(source, key[harm])
    next0 = np.diff(source)
    valid = (~landed[:-1]) & (next0 <= 15)
    r = source[:-1] // 10**8
    t = source[:-1] % 10**7
    actor = (source[:-1] // 10**7) % 10
    with np.load(OUT / "refugegrid-local.npz") as f:
        anchor = f["r"] * 10**7 + f["tick"]
        stamp = r * 10**7 + t
        a = np.searchsorted(anchor, stamp, side="right") - 1
        delta = stamp - anchor[a]
        off = f["off"]
        b = np.searchsorted(off, delta, side="right") - 1
        age = delta - off[b]
        valid &= (a >= 0) & (delta <= 320) & (age <= 8)
        idx = np.flatnonzero(valid)
        print("all retries", len(idx), landed[1:][idx].sum())

        x = f["x"][a[idx], b[idx]]
    gap = np.r_[999, next0[:-1]][idx].clip(1, 999)
    assert np.all(source[idx] // 10**7 == source[idx + 1] // 10**7)
    u = actor[idx]
    active = (x[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 != u[:, None] // 5)
    use = active.any(1) & (x[np.arange(len(idx)), u, 5] > 0)
    x = x[use]
    idx = idx[use]
    return r[idx], t[idx], actor[idx], x, age[idx], gap[use], active[use], next0[idx], landed[1:][idx]


def featurize(x, u, age, gap, alive):
    j = np.arange(len(u))
    p, v = position(x[:, None], 0)
    vec = p - p[j, u, None, :]
    vec[:, :, 2] -= 16
    dist = np.linalg.norm(vec, axis=-1).clip(1)
    ang = np.rad2deg(np.arccos(((vec * v[j, u, None, :]).sum(2) / dist).clip(-1, 1)))
    rev = np.rad2deg(np.arccos(((-vec * v).sum(2) / dist).clip(-1, 1)))
    close = np.exp(-dist / 650)
    face = np.exp(-ang / 5)
    scaled = np.exp(-ang * dist / 1500)
    threat = np.exp(-rev / 8)
    rho = np.exp(-gap / 10)

    def best(a):
        return np.where(alive, a, 0.0).max(1)

    a = x[j, u]
    return np.c_[
        best(face),
        best(close),
        best(scaled),
        best(threat),
        best(face * threat),
        best(face * close),
        best(np.exp(-ang / 1.5)),
        best(np.exp(-ang / 18)),
        alive.sum(1),
        age / 8,
        age * best(face) / 8,
        rho,
        rho * best(face),
        a[:, 5] / 100,
        a[:, 7] / 4500,
        a[:, 8].clip(0, 30) / 30,
        a[:, 10],
        a[:, 11],
        a[:, 14] > 0,
    ]


def times(x, t):
    return np.c_[x, t / 10, t <= 6, t >= 8, (t / 10) * x[:, 0]]


def views(r, t, x, age, u, gap, alive):
    j = np.arange(len(u))
    team = (np.arange(10)[None, :] // 5 == u[:, None] // 5) & (x[:, :, 5] > 0) & (np.arange(10)[None, :] != u[:, None])
    dist = np.linalg.norm(x[:, :, :3] - x[j, u, None, :3], axis=2)
    nearest = np.where(team.any(1), np.where(team, dist, np.inf).argmin(1), u)
    with np.load(OUT / "refugegrid-local.npz") as bank:
        key = bank["r"] * 10**7 + bank["tick"]
        stamp = r * 10**7 + t
        a = np.searchsorted(key, stamp, side="right") - 1
        off = bank["off"]
        b = np.searchsorted(off, stamp - key[a] - age - 8, side="right") - 1
        delta = stamp - key[a] - age - off[b]
        past = bank["x"][a, b]
    ok = (a >= 0) & (b >= 0) & (delta >= 8) & (delta <= 24)
    assert np.all((key[a] + off[b])[ok] <= stamp[ok] - age[ok] - 8)
    p, v = position(x[:, None], 0)
    head = v[j, u, None, :]
    movement = np.where(ok[:, None, None], (p - past[:, :, :3]) / delta.clip(1)[:, None, None], 0.0)
    movement *= np.linalg.norm(movement, axis=2, keepdims=True) < 6

    def screen(pos):
        vec = pos - pos[j, u, None, :]
        vec[:, :, 2] -= 16
        along = (vec * head).sum(2)
        residual = vec - head * along[:, :, None]
        lateral = np.linalg.norm(residual[:, :, :2], axis=2)
        vertical = residual[:, :, 2]
        dist = np.linalg.norm(vec, axis=2)
        spread = 5 + dist * 0.012
        s1 = np.exp(-lateral / spread)
        s2 = np.exp(-abs(vertical) / (spread + 12))
        s3 = np.exp(-abs(vertical - 14) / (spread + 4))

        def top(score):
            return np.where(alive & (along > 0), score, 0).max(1)

        return np.c_[
            top(s1 * s2),
            top(s1 * s3),
            top(np.exp(-np.linalg.norm(residual, axis=2) / 12)),
            top(np.exp(-lateral / 8) * s2),
            top(np.exp(-lateral / 24) * s2),
        ]

    def heading(z):
        y = x.copy()
        y[j, u, 3:5] = z
        return featurize(y, u, age, gap, alive)

    simple = featurize(x, u, age, gap, alive)
    old = heading(np.where(ok[:, None], past[j, u, 3:5], x[j, u, 3:5]))
    peer = heading(x[j, nearest, 3:5])
    current = screen(p)
    forward = screen(p + (age + 6)[:, None, None] * movement)
    back = screen(p - (age + 6)[:, None, None] * movement)
    speed = np.linalg.norm(movement[j, u], axis=1)
    static = np.c_[simple, current, speed]
    return dict(
        simple=simple,
        ageless=np.delete(simple, [9, 10], axis=1),
        blind=simple[:, [1, 3, 8, 9, 11, 13, 14, 15, 16, 17, 18]],
        angle=simple[:, [0, 1, 2, 6, 7, 9]],
        peer=peer,
        old=old,
        move=np.c_[static, forward],
        reverse=np.c_[static, back],
        static=static,
    )


def identity(r, u, t):
    return (r.astype(np.int64) * 10 + u) * 10**7 + t


def source_data(d, r, z, s, X):
    source, t, u, x, age, gap, alive, lag, y = extra()
    names = d.groupby(["series", "demo"]).ngroup().to_numpy()
    index, ix = np.unique(names[np.r_[r, z["r"]]], return_index=True)
    assert np.isin(names[source], index).all()
    ids = ix[np.searchsorted(index, names[source])]
    q = s["q"]
    key = identity(source, u, t)
    assert (np.diff(key) > 0).all()
    target = identity(s["r"][q], s["actor"][q], s["now"][q])
    idx = np.searchsorted(key, target).clip(0, len(key) - 1)
    match = key[idx] == target
    same = match & (s["retry"][q] < 999)
    np.testing.assert_array_equal(lag[idx[same]], s["retry"][q[same]])
    np.testing.assert_array_equal(y[idx[same]], X["instant"][q[same]])
    print(
        "source",
        len(y),
        y.sum(),
        "age",
        np.quantile(age, [0, 0.5, 1]),
        "matched retries in main",
        same.sum(),
        "source retry after main closure",
        (match & ~same).sum(),
        flush=True,
    )
    first = np.lexsort((u, t, source))
    first = first[np.unique(source[first], return_index=True)[1]]
    raw = views(source, t, x, age, u, gap, alive)
    held = views(s["r"], s["now"], s["poses"], s["lag"], s["actor"], X["gap"], s["candidates"])
    return dict(
        ids=ids,
        source=source,
        lag=lag,
        y=y,
        first=first,
        raw=raw,
        held=held,
        frame=d.iloc[source].reset_index(drop=True),
        demo=names[source],
    )


def rate(s, F, X, tr, te, trial):
    # Fit just Jadeite's Named branch for all arms.
    i, j, event = trial
    use = tr[i]
    calendar = np.eye(15)[:, :11] * 4.0
    raw = F["full"]
    x, std = transform(raw, tr)
    tags = ("phase", "kit", "item")
    z = np.column_stack([std(raw[i[use]]), calendar[j[use]], *(X[tag][i[use], j[use]] for tag in tags)])
    coef = logistic(z, event[use], penalty=75)
    b = x.shape[1]
    score = (std(raw[te]) @ coef[:b])[:, None] + (calendar @ coef[b : b + 11])[None, :]
    b += 11
    for tag in tags:
        v = X[tag][te]
        score += v @ coef[b : b + v.shape[-1]]
        b += v.shape[-1]
    assert b == len(coef)
    h = expit(score) * (s["left"][te, None] >= TICKS)
    return -np.diff(np.cumprod(1 - h, axis=1), prepend=1.0, axis=1)


def learn(x, y, tr):
    a, std = transform(x, tr)
    beta = logistic(a, y[tr] * 1.0, penalty=125)
    return lambda v: expit(std(v) @ beta)


def fit(s, F, X, src, cv, wide):
    q = s["q"]
    a = s["a"]
    trial = passage(s)
    broad = {}
    outputs = {}
    prices = {}
    mass = np.full((len(q), 15), np.nan)
    direct = np.full((len(q), 2), np.nan)

    def assign(bank, k, index, v):
        if k not in bank:
            bank[k] = np.full((len(index), *v.shape[1:]), np.nan)
        bank[k][index] = v

    y = src["y"]
    raw = src["raw"]
    target = src["held"]
    clock = times(raw["simple"], src["lag"])
    for train, test in zip(*cv, strict=True):
        use = train[src["ids"]]
        check = test[src["ids"]]
        assert not np.intersect1d(src["demo"][use], src["demo"][check]).size
        tr = train[a] & (a < s["n"]) & s["available"] & ~s["dead"]
        held = test[a[q]]
        te = q[held]
        probs = {}
        for tag in ("simple", "blind", "angle", "move", "static", "ageless"):
            fn = learn(raw[tag], y, use)
            variants = [tag]
            if tag == "simple" and wide:
                variants += ["old", "peer"]
            if tag == "move" and wide:
                variants += ["reverse"]
            for key in variants:
                assign(broad, key, check, fn(raw[key][check]))
                probs[key] = fn(target[key][te])[:, None]
        if not len(te):
            continue
        hazard = rate(s, F, X, tr, te, trial)
        mass[held] = hazard
        tree = g.branches(s, F, X, tr, te, {"named": hazard})
        law = learn(clock, y, use)
        grid = np.tile(TICKS, len(te))
        repeated = np.repeat(target["simple"][te], 15, axis=0)
        potential = times(repeated, grid)
        probs["timed"] = law(potential).reshape(-1, 15)
        if wide:
            probs["reflect"] = law(times(repeated, 16 - grid)).reshape(-1, 15)
        observed = tr & (s["retry"] < 999)
        local = learn(
            times(target["simple"][observed], s["retry"][observed]),
            X["instant"][observed],
            np.ones(observed.sum(), bool),
        )
        probs["local"] = local(potential).reshape(-1, 15)
        probs["compact"] = learn(target["simple"], X["instant"], observed)(target["simple"][te])[:, None]
        records = {k: hazard * v for k, v in probs.items()}
        for k in ("named", "adaptive"):
            records[k] = tree[k][:, :, 1]
        records["blend"] = 0.5 * (records["adaptive"] + records["timed"])
        for k, v in records.items():
            assign(outputs, k, held, v)
        # Keep the same conditional late-damage distribution if the retry misses.
        retry_miss = hazard - records["named"]
        tail = tree["named"][:, :, 2] / retry_miss.clip(1e-15)
        extra = {
            key: np.stack([hazard, records[key], tail * (hazard - records[key])], axis=2) for key in ("timed", "simple")
        }
        # Use Jadeite's two spare branch slots for the transfer models.
        values = g.rounds(
            s,
            F,
            X,
            tr,
            te,
            dict(named=tree["named"], adaptive=tree["adaptive"], pulse=extra["timed"], combined=extra["simple"]),
        )
        values["timed"] = values.pop("pulse")
        values["simple"] = values.pop("combined")
        comparison, values["direct"] = g.direct(s, F, X, tr, te)
        direct[held] = comparison[:, [2, 1]]
        for k, v in values.items():
            assign(prices, k, held, v)
    for v in [*broad.values(), *outputs.values(), *prices.values(), mass, direct]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    assert all(np.all(v <= mass) for v in outputs.values())
    assert np.all(mass.sum(1) <= 1 + 1e-10) and not np.any(mass[s["left"][q, None] < TICKS])
    return broad, outputs, prices, mass, direct


def source_report(rows, src, broad, split):
    y = src["y"]
    frame = src["frame"]
    for scope, idx in (("all", np.arange(len(y))), ("first", src["first"])):
        for one, two in [
            ("blind", "simple"),
            ("angle", "simple"),
            ("ageless", "simple"),
            ("old", "simple"),
            ("peer", "simple"),
            ("simple", "move"),
            ("static", "move"),
            ("reverse", "move"),
        ]:
            if one not in broad:
                continue
            g.summarize(
                rows,
                frame.iloc[idx],
                "broad",
                split,
                scope,
                one + "_vs_" + two,
                ["given_retry"],
                ((broad[one][idx] - y[idx]) ** 2)[:, None],
                ((broad[two][idx] - y[idx]) ** 2)[:, None],
            )
        if split == "strict":
            for tag in ("angle", "simple", "move"):
                g.summarize(
                    rows,
                    frame.iloc[idx],
                    "broad_cal",
                    split,
                    scope,
                    tag,
                    ["given_retry"],
                    broad[tag][idx, None],
                    y[idx, None],
                )


def alarms(rows, frame, s, X, outputs, direct):
    q = s["q"]
    rounds = len(np.unique(s["r"][q]))
    retry = s["retry"][q]
    for key in ("named", "adaptive", "direct", "simple", "timed", "move"):
        for j, endpoint, cut in ((0, "immediate", 0.15), (1, "early", 0.12)):
            ok = X["instant"][q] & ((retry <= 6) | (j == 0))
            p = direct[:, j] if key == "direct" else outputs[key][:, : 6 if j else 15].sum(1)
            idx = g.crossing(s, np.flatnonzero(p >= cut), p)
            if not len(idx):
                continue
            hit = ok[idx]
            rows.append(
                dict(
                    panel="alarm",
                    split="strict",
                    scope="round",
                    design=key,
                    endpoint=endpoint,
                    n=len(idx),
                    one=p[idx].mean(),
                    two=hit.mean(),
                    threshold=cut,
                    hits=hit.sum(),
                    rounds=rounds,
                    median_s=np.median(retry[idx[hit]]) / 64 if hit.any() else np.nan,
                )
            )
            if key != "timed":
                continue
            for tag, flag in [("success", hit), ("miss", ~hit & (retry[idx] < 999)), ("no_retry", retry[idx] == 999)]:
                if not flag.any():
                    continue
                i = idx[np.argmax(flag * p[idx])]
                a = q[i]
                f = frame.iloc[i]
                print(
                    "example",
                    endpoint,
                    tag,
                    f.series,
                    f.demo,
                    f["round"],
                    s["now"][a],
                    g.slot(s["actor"][a]),
                    X["selected"][a],
                    "pose age",
                    s["lag"][a],
                    "transfer direct",
                    np.round([p[i], direct[i, j]], 5),
                    "retry damage win",
                    retry[i],
                    X["wound"][a],
                    s["win"][a],
                    flush=True,
                )


def report(rows, z, s, X, src, split, broad, outputs, prices, mass, direct):
    source_report(rows, src, broad, split)
    q = s["q"]
    frame = z["frame"].iloc[s["a"][q] - s["n"]]
    all0 = np.arange(len(q))
    unique = np.unique(identity(s["r"][q], s["actor"][q], s["now"][q]), return_index=True)[1]
    scopes = dict(all=all0, first=g.crossing(s, all0, np.zeros(len(q))), unique=unique)
    if split == "strict":
        scopes.update(
            fresh=np.flatnonzero(s["lag"][q] <= 2),
            aged=np.flatnonzero(s["lag"][q] > 2),
            six=np.flatnonzero(s["left"][q] >= 6),
            active=np.flatnonzero(X["active"][q]),
        )
    truth = (s["retry"][q, None] == TICKS) * X["instant"][q, None]
    actual = np.c_[truth.sum(1), truth[:, :6].sum(1)]
    keys = ["immediate", "early", "exact"]

    def loss(v):
        err = v - truth
        binary = err.sum(1) ** 2
        return np.c_[binary, err[:, :6].sum(1) ** 2, binary + (err**2).sum(1)]

    scores = {k: loss(v) for k, v in outputs.items()}
    scores["direct"] = (direct - actual) ** 2
    for scope, idx in scopes.items():
        comparisons = [
            ("named", "simple"),
            ("adaptive", "simple"),
            ("compact", "simple"),
            ("named", "timed"),
            ("adaptive", "timed"),
            ("direct", "timed"),
            ("simple", "timed"),
            ("local", "timed"),
            ("simple", "move"),
        ]
        if scope == "all":
            comparisons += [
                ("reflect", "timed"),
                ("angle", "simple"),
                ("ageless", "simple"),
                ("peer", "simple"),
                ("blind", "simple"),
                ("old", "simple"),
                ("static", "move"),
                ("reverse", "move"),
                ("adaptive", "blend"),
                ("direct", "simple"),
            ]
        for one, two in comparisons:
            if one not in scores:
                continue
            width = scores[one].shape[1] if scope in ("all", "first") else 2
            g.summarize(
                rows,
                frame.iloc[idx],
                "forecast",
                split,
                scope,
                one + "_vs_" + two,
                keys[:width],
                scores[one][idx, :width],
                scores[two][idx, :width],
            )
        if scope in ("all", "first"):
            win = s["win"][q[idx]]
            for tag in ("resources", "direct", "named", "adaptive", "simple", "oracle"):
                g.summarize(
                    rows,
                    frame.iloc[idx],
                    "win",
                    split,
                    scope,
                    tag + "_vs_timed",
                    ["actor_side"],
                    ((prices[tag][idx] - win) ** 2)[:, None],
                    ((prices["timed"][idx] - win) ** 2)[:, None],
                )
    fired = np.flatnonzero(s["retry"][q] < 999)

    # Diagnostic subset. No access to realized retry delay at prediction.
    def given(p):
        return p[fired].sum(1) / mass[fired].sum(1)

    for tag in ("named", "adaptive", "simple", "local"):
        v = given(outputs[tag])
        u = given(outputs["timed"])
        y = X["instant"][q[fired]]
        g.summarize(
            rows,
            frame.iloc[fired],
            "conditional",
            split,
            "retry",
            tag + "_vs_timed",
            ["given_retry"],
            ((v - y) ** 2)[:, None],
            ((u - y) ** 2)[:, None],
        )
    if split == "strict":
        for tag in ("named", "adaptive", "direct", "simple", "timed", "move"):
            v = direct if tag == "direct" else np.c_[outputs[tag].sum(1), outputs[tag][:, :6].sum(1)]
            g.summarize(rows, frame, "calibration", split, "all", tag, keys[:2], v, actual)
        alarms(rows, frame, s, X, outputs, direct)


def main():
    d, z, r, o, w, b, s = g.setup()
    F = g.design(z, o, w, b, s)
    X = g.inputs(o, s)
    src = source_data(d, r, z, s, X)
    rows = []
    for split, cv in g.clocks(d, z, r):
        results = fit(s, F, X, src, cv, split == "strict")
        report(rows, z, s, X, src, split, *results)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "omphacitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
