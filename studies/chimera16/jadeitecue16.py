"""Jadeite. Does the next shot itself hurt someone after the opening miss?

Spectator development. Keep Hedenbergite's overlapping outside shooters
at the close of their first firearm report with no enemy damage. The
opening landmark was the nonlethal wound by the killer's teammate. End
the clock at the first trio death inclusive, landmark +16 ticks, original
kill +128 ticks or round end. Cues are demo records, not perception. A
miss says nothing about the intended target. No future exposure filter.
Count time in ticks after the miss at 64 Hz. Earlier active weapon names
are observations at most one second old, not guaranteed at the report.

Learn the first retry hazard given no earlier retry, then the probability
of enemy damage on that retry. If that shot also misses, integrate a third
fit for first damage later through closure. Estimate this last transition
at every possible retry time, conditional on the remaining scheduled
time. Never supply realized retry time at test. Pulse retains generic
elapsed-time effects. Combined adds cadence and family by elapsed tick.
Named also adds elapsed interactions for ten individual weapons. Other
names fall back to Combined's feature set. Fixed uses the same individual
names without elapsed interactions. Adaptive also varies the immediate
hit probability with the potential lag and weapon. Item uses the same
weapon identity in conversion without the time interactions. Direct fits separate
binary outcomes at the initial clock with name and time indicators.

Strict probe controls hold training fixed. Rotate swaps names within
family where possible. Peer substitutes a teammate's last name record.
Reflect changes the recent report gap to 13 minus gap. Wrong substitutes
a teammate's heading at both retry and immediate conversion. View does
that only in immediate conversion. When substituting use nearest living teammate or
self if none. Swapping a name leaves family and prior reports unchanged.

Exact Brier sums the 15 retry ticks and no retry. Exact hit similarly
scores the timing of a damaging immediate retry. Early hit means a
damaging retry by tick six, excluding later conversions. Late counts the
first damage after a second miss. Joint separates no retry and all retry
times crossed with immediate, later or no damage. Actor-side round pricing
integrates over retry by six or later and those three outcomes. Oracle
observes these future events for diagnosis only. No causal interpretation.

Follow Enstatite's team/event/map exclusions and sensitivity refits. First
keeps the earliest reading per round. Unique keeps one reading per round,
actor and miss tick. Gains equal first minus second loss. Series intervals
use 10,000 resamples with forecasts fixed and no multiplicity correction.
Calibration and alarm columns give forecast and observed rates. Thresholds
are exploratory. Alarms choose the top probability at first crossing per
round and give median lead in seconds on successes.
"""

import numpy as np
import pandas as pd
from enstatitecue16 import (
    OUT,
    TICKS,
    clocks,
    crossing,
    design,
    equipment,
    expit,
    logistic,
    passage,
    preparation,
    setup,
    slot,
    summarize,
    transform,
)

NAMES = ("ak-47", "m4a1-s", "m4a4", "mp9", "usp-s", "glock-18", "desert eagle", "p250", "tec-9", "five-seven")


def inputs(o, s):
    x = preparation(o, s)
    n = len(s["actor"])
    j = np.arange(n)
    u = s["actor"]
    team = (np.arange(10)[None, :] // 5 == u[:, None] // 5) & (s["hp"] > 0) & (np.arange(10)[None, :] != u[:, None])
    pose = s["poses"][:, :, :3]
    dist = np.linalg.norm(pose - pose[j, u, None, :], axis=2)
    nearest = np.where(team.any(1), np.where(team, dist, np.inf).argmin(1), u)
    _, other, _ = equipment({**s, "actor": nearest})
    basis = np.eye(7)[(TICKS - 4).clip(0, 6)]

    def named(v):
        return np.column_stack([v == item for item in NAMES])

    def block(v):
        return (v[:, None, :, None] * basis[None, :, None, :]).reshape(n, 15, -1) * 3.0

    names = named(x["selected"])
    x["names"] = names
    x["item"] = block(names)
    x["rotate"] = block(names[:, [0, 2, 1, 3, 5, 6, 7, 8, 9, 4]])
    x["sub"] = block(named(other))
    x["fixed"] = np.broadcast_to(names[:, None, :] * 3.0, (n, 15, len(NAMES)))
    retry = s["retry"] < 999
    wound = x["wound"]
    x["instant"] = retry & (wound == s["retry"])
    x["late"] = (wound < 999) & (wound > s["retry"])
    assert np.array_equal(x["instant"] | x["late"], s["out"][:, 1])
    assert np.all((wound == 999) | (wound <= s["left"]))
    q = s["q"]
    print(
        "name counts",
        names[q].sum(0),
        "changed",
        np.sum((x["sub"][q] != x["item"][q]).any((1, 2))),
        "immediate / by6 / later",
        x["instant"][q].sum(),
        (x["instant"][q] & (s["retry"][q] <= 6)).sum(),
        x["late"][q].sum(),
        flush=True,
    )
    return x


def hazard(s, F, X, tr, te, trial, wide):
    i, j, event = trial
    use = tr[i]
    calendar = np.eye(15)[:, :11] * 4.0
    raw = F["full"]
    x, std = transform(raw, tr)
    base = np.c_[std(raw[i[use]]), calendar[j[use]]]
    positions = i[use], j[use]
    forms = dict(pulse=(), combined=("phase", "kit"), named=("phase", "kit", "item"))
    if wide:
        forms["fixed"] = ("phase", "kit", "fixed")
    out = {}
    for name, tags in forms.items():
        z = np.column_stack([base, *(X[tag][positions] for tag in tags)])
        coef = logistic(z, event[use], penalty=75)
        elapsed = (calendar @ coef[x.shape[1] : base.shape[1]])[None, :]
        variants = {name: tags}
        if name == "named" and wide:
            variants.update(
                rotate=("phase", "kit", "rotate"),
                peer=("phase", "kit", "sub"),
                reflect=("reflect", "kit", "item"),
                wrong=tags,
            )
        for k, columns in variants.items():
            traits = F["controls"]["wrong"] if k == "wrong" else raw
            score = (std(traits[te]) @ coef[: x.shape[1]])[:, None] + elapsed
            start = base.shape[1]
            for tag in columns:
                v = X[tag][te]
                end = start + v.shape[-1]
                score += v @ coef[start:end]
                start = end
            assert start == len(coef)
            h = expit(score) * (s["left"][te, None] >= TICKS)
            out[k] = -np.diff(np.cumprod(1 - h, axis=1), prepend=1.0, axis=1)
    return out


def branches(s, F, X, tr, te, prob):
    # Common head given a retry. This isolates the effect of timing.
    once = tr & (s["retry"] < 999)
    x, std = transform(F["full"], once)
    wt = logistic(x, X["instant"][once] * 1.0, penalty=90)
    immediate = expit(std(F["full"][te]) @ wt)[:, None]

    def conditional(keep, y, late):
        def cols(j, t):
            left = s["left"][j] - t
            pre = np.c_[
                F["full"][j], X["family"][j], t / 10, t <= 6, t >= 8, left / 10, left >= 4, left >= 6, left >= 8
            ]
            return pre if late else np.c_[pre, X["names"][j], X["phase"][j, t - 1]]

        idx = np.flatnonzero(keep)
        raw = cols(idx, s["retry"][idx])
        a, scale = transform(raw, np.arange(len(raw)))
        coef = logistic(a, y[idx] * 1.0, penalty=125)
        possible = cols(np.repeat(te, 15), np.tile(TICKS, len(te)))
        return expit(scale(possible) @ coef).reshape(-1, 15)

    room = s["left"] - s["retry"]
    later = conditional(once & ~X["instant"] & (room > 0), X["late"], True)
    later *= s["left"][te, None] > TICKS
    adaptive = conditional(once, X["instant"], False)

    def tree(v, r):
        return np.stack([v, v * r, v * (1 - r) * later], axis=2)

    result = {k: tree(v, immediate) for k, v in prob.items()}
    if "wrong" in prob:
        wrong = expit(std(F["controls"]["wrong"][te]) @ wt)[:, None]
        result["wrong"] = tree(prob["wrong"], wrong)
        result["view"] = tree(prob["named"], wrong)
    result["adaptive"] = tree(prob["named"], adaptive)
    raw = np.c_[F["full"], X["family"], X["names"]]
    a, st = transform(raw, once)
    item = expit(st(raw[te]) @ logistic(a, X["instant"][once] * 1.0, penalty=125))
    result["item"] = tree(prob["named"], item[:, None])
    return result


def rounds(s, F, X, tr, te, forecasts):
    x, std = transform(F["core"], tr)
    test = std(F["core"][te])
    y = s["win"][tr]
    retry = s["retry"]
    flags = np.c_[retry < 999, retry <= 6, X["instant"], X["late"]]
    weights = logistic(np.c_[x, flags[tr] * 4.0], y, penalty=60)
    states = np.array(
        [[0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 0, 1]]
    )
    price = expit((test @ weights[:-4])[:, None] + 4 * (states @ weights[-4:]))

    def evaluate(p):
        retry, hit, late = p.transpose(2, 0, 1)
        miss = retry - hit - late
        v = np.c_[
            1 - retry.sum(1),
            miss[:, :6].sum(1),
            miss[:, 6:].sum(1),
            hit[:, :6].sum(1),
            hit[:, 6:].sum(1),
            late[:, :6].sum(1),
            late[:, 6:].sum(1),
        ]
        assert v.min() > -1e-10 and np.allclose(v.sum(1), 1)
        return (v * price).sum(1)

    values = {k: evaluate(p) for k, p in forecasts.items() if k in ("pulse", "combined", "named", "adaptive")}
    values["resources"] = expit(test @ logistic(x, y, penalty=60))
    values["oracle"] = expit(test @ weights[:-4] + 4 * (flags[te] @ weights[-4:]))
    return values


def outcomes(s, X):
    return np.c_[s["retry"] <= 6, X["instant"] & (s["retry"] <= 6), X["instant"], X["late"], s["out"][:, 1]] * 1.0


def direct(s, F, X, tr, te):
    raw = np.c_[F["full"], X["family"], X["names"], s["left"][:, None] >= np.arange(4, 12)]
    x, std = transform(raw, tr)
    y = np.c_[outcomes(s, X), s["win"]]
    coef = np.column_stack([logistic(x, v, penalty=110) for v in y[tr].T])
    p = expit(std(raw[te]) @ coef)
    return p[:, :-1], p[:, -1]


def fit(s, F, X, cv, wide):
    q = s["q"]
    a = s["a"]
    trial = passage(s)
    forecasts = {}
    prices = {}
    comparator = np.full((len(q), 5), np.nan)

    def assign(bank, name, idx, v):
        if name not in bank:
            bank[name] = np.full((len(q), *v.shape[1:]), np.nan)
        bank[name][idx] = v

    for train, test in zip(*cv, strict=True):
        tr = train[a] & (a < s["n"]) & s["available"] & ~s["dead"]
        held = test[a[q]]
        te = q[held]
        if not len(te):
            continue
        prob = hazard(s, F, X, tr, te, trial, wide)
        tree = branches(s, F, X, tr, te, prob)
        values = rounds(s, F, X, tr, te, tree)
        comparator[held], values["direct"] = direct(s, F, X, tr, te)
        for name, y in tree.items():
            assign(forecasts, name, held, y)
        for name, p in values.items():
            assign(prices, name, held, p)
    for v in [*forecasts.values(), *prices.values(), comparator]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    for v in forecasts.values():
        assert np.all(v[:, :, 0] >= v[:, :, 1:].sum(2)) and np.all(v.sum(1) <= 1 + 1e-10)
        assert (v[s["left"][q, None] < TICKS] == 0).all()
        assert (v[:, :, 2][s["left"][q, None] <= TICKS] == 0).all()
    return forecasts, prices, comparator


def binary(p):
    retry, hit, late = p.transpose(2, 0, 1)
    return np.c_[retry[:, :6].sum(1), hit[:, :6].sum(1), hit.sum(1), late.sum(1), (hit + late).sum(1)]


BINARY = ["early_retry", "early_hit", "immediate", "late", "damage"]


def alarms(rows, frame, s, X, forecasts, comparator):
    q = s["q"]
    rounds = len(np.unique(s["r"][q]))
    observed = outcomes(s, X)[q]
    for key in ("pulse", "combined", "named", "adaptive", "direct"):
        p = comparator if key == "direct" else binary(forecasts[key])
        for j, cut in ((1, 0.12), (2, 0.15), (3, 0.04)):
            score = p[:, j]
            idx = crossing(s, np.flatnonzero(score >= cut), score)
            if not len(idx):
                continue
            hit = observed[idx, j] > 0
            lead = X["wound"][q[idx[hit]]]
            rows.append(
                dict(
                    panel="alarm",
                    split="strict",
                    scope="round",
                    design=key,
                    endpoint=BINARY[j],
                    n=len(idx),
                    one=score[idx].mean(),
                    two=hit.mean(),
                    threshold=cut,
                    hits=hit.sum(),
                    rounds=rounds,
                    median_s=np.median(lead) / 64 if hit.any() else np.nan,
                )
            )
            if key != "named":
                continue
            for label, choose in (("hit", hit), ("miss", ~hit), ("no_retry", s["retry"][q[idx]] == 999)):
                if not choose.any():
                    continue
                i = idx[np.argmax(score[idx] * choose)]
                k = q[i]
                f = frame.iloc[i]
                print(
                    "example",
                    BINARY[j],
                    label,
                    f.series,
                    f.demo,
                    f["round"],
                    s["now"][k],
                    slot(s["actor"][k]),
                    X["selected"][k],
                    "prior item lag",
                    X["lag"][k],
                    "gap",
                    X["gap"][k],
                    "forecast",
                    round(score[i], 6),
                    "family",
                    round(binary(forecasts["combined"])[i, j], 6),
                    "retry damage win",
                    s["retry"][k],
                    X["wound"][k],
                    s["win"][k],
                    flush=True,
                )


def report(rows, z, s, X, split, forecasts, prices, comparator):
    q = s["q"]
    frame = z["frame"].iloc[s["a"][q] - s["n"]]
    all0 = np.arange(len(q))
    unique = np.unique(np.c_[s["r"][q], s["now"][q], s["actor"][q]], axis=0, return_index=True)[1]
    scopes = dict(
        all=all0, first=crossing(s, all0, np.zeros(len(q))), unique=unique, six=np.flatnonzero(s["left"][q] >= 6)
    )
    if split == "strict":
        same = s["actor"][q] // 5 == s["k"][q] // 5
        scopes.update(
            known=np.flatnonzero(X["names"][q].any(1)),
            pistol=np.flatnonzero(X["family"][q, -1]),
            rifle=np.flatnonzero(X["family"][q, :3].any(1)),
            killer_side=np.flatnonzero(same),
            rival_side=np.flatnonzero(~same),
        )
    y = outcomes(s, X)[q]
    rt = 1.0 * (s["retry"][q, None] == TICKS)
    target = np.stack([rt, rt * X["instant"][q, None], rt * X["late"][q, None]], axis=2)
    np.testing.assert_array_equal(binary(target), y)
    keys = BINARY + ["exact", "exact_hit", "joint"]

    def loss(p):
        e, h, l = (p - target).transpose(2, 0, 1)
        none = e.sum(1) ** 2
        return np.c_[
            (binary(p) - y) ** 2,
            none + (e**2).sum(1),
            h.sum(1) ** 2 + (h**2).sum(1),
            none + (h**2 + l**2 + (e - h - l) ** 2).sum(1),
        ]

    score = {k: loss(v) for k, v in forecasts.items()}
    score["direct"] = (comparator - y) ** 2
    for scope, idx in scopes.items():
        for one, two in [
            ("pulse", "combined"),
            ("pulse", "named"),
            ("combined", "named"),
            ("direct", "named"),
            ("named", "adaptive"),
            ("direct", "adaptive"),
            ("item", "adaptive"),
        ] + [(name, "named") for name in ("fixed", "peer", "rotate", "reflect", "wrong", "view")]:
            if one not in score:
                continue
            if scope != "all" and one not in ("combined", "pulse", "direct"):
                continue
            if scope != "all" and two != "named":
                continue
            columns = range(score[one].shape[1]) if scope == "all" else ([0, 1, 2, 5] if one != "direct" else [0, 1, 2])
            summarize(
                rows,
                frame.iloc[idx],
                "forecast",
                split,
                scope,
                one + "_vs_" + two,
                [keys[k] for k in columns],
                score[one][idx][:, columns],
                score[two][idx][:, columns],
            )
        if scope in ("all", "first"):
            win = s["win"][q[idx]]
            for one in ("resources", "pulse", "combined", "direct", "adaptive", "oracle"):
                summarize(
                    rows,
                    frame.iloc[idx],
                    "win",
                    split,
                    scope,
                    one + "_vs_named",
                    ["actor_side"],
                    ((prices[one][idx] - win) ** 2)[:, None],
                    ((prices["named"][idx] - win) ** 2)[:, None],
                )
        if split == "strict" and scope in ("all", "first", "six"):
            for key in ("pulse", "combined", "named", "adaptive", "direct"):
                v = comparator if key == "direct" else binary(forecasts[key])
                summarize(rows, frame.iloc[idx], "calibration", split, scope, key, BINARY, v[idx], y[idx])
    if split == "strict":
        alarms(rows, frame, s, X, forecasts, comparator)
        print("unique outcomes", y[unique].sum(0), "first", y[scopes["first"]].sum(0), flush=True)


def main():
    d, z, r, o, w, b, s = setup()
    F = design(z, o, w, b, s)
    X = inputs(o, s)
    rows = []
    for split, cv in clocks(d, z, r):
        results = fit(s, F, X, cv, split == "strict")
        report(rows, z, s, X, split, *results)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "jadeitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
