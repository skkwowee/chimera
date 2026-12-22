"""Enstatite. Does the last shot interval predict when the next report arrives?

Development, spectator only. Hedenbergite's clock starts at the end of an
outside player's first firearm report without enemy damage following a
nonlethal helper hit. A retry can arrive in the next 1..15 ticks or never,
through the same scheduled and interruption boundaries as Hedenbergite.
No future exposure requirement. One tick is 1/64 s. The family proxy uses
only earlier item records. Cadence uses recorded reports, not perceptions.

Exact Brier sums over 15 mutually exclusive retry ticks plus no retry.
Joint Brier splits each retry by whether the actor does any enemy damage
through closure, possibly after the retry. Early retry damage means retry
by tick six AND damage before closure, not necessarily damage by tick six.
Pulse, phase, weapon and combined hold conditional conversion fixed. Delay,
untimed and equipped integrate a lag-dependent conversion fit over candidate
retry times. The oracle win fit observes the future flags for diagnosis only.
One minus two is Brier gain of the second model, except calibration and
alarms where one and two are forecast and observed rates. Unadjusted
whole-series intervals condition on fits. Alarm thresholds exploratory.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from hedenbergitecue16 import OUT, clocks, crossing, design, expit, logistic, passage, setup, slot, summarize, transform

TICKS = np.arange(1, 16)
FAMILIES = (
    ("ak-47",),
    ("m4a1-s", "m4a4"),
    ("aug", "famas", "galil ar", "sg 553"),
    ("awp", "ssg 08", "scar-20", "g3sg1"),
    ("mp7", "mp9", "mp5-sd", "p90", "mac-10", "pp-bizon", "ump-45"),
    ("glock-18", "p250", "usp-s", "tec-9", "five-seven", "dual berettas", "cz75-auto", "p2000", "desert eagle"),
)


def equipment(s):
    # Previous development samples only. Ignore any snapshots at or
    # after the report. The player may since have changed items.
    cache = Path(os.environ.get("BRAUNITE_CACHE", OUT / "riebeckite_local"))
    with np.load(cache / "riebeckitekit-prefix-local.npz") as z:
        a = z["r"] * 10**7 + z["tick"]
        armed = z["names"][z["code"][:, 1]]
    with np.load(OUT / "estuarygun-local.npz") as f:
        stamp = np.r_[a, f["r"] * 10**7 + f["tick"]]
        names = np.vstack([armed, f["items"]])
    key, index = np.unique(stamp, return_index=True)
    ref = s["r"] * 10**7 + s["now"]
    i = np.searchsorted(key, ref) - 1
    lag = ref - key[i]
    known = (i >= 0) & (lag <= 64)
    assert np.all((lag > 0)[known])
    selected = np.where(known, names[index[i], s["actor"]], "")
    family = np.column_stack([np.isin(selected, items) for items in FAMILIES])
    return family, selected, lag


def cadence(gap, active, regular):
    t = TICKS[None, :]
    d = gap[:, None] - t
    warm = active[:, None]
    pair = regular[:, None]
    return (
        np.stack(
            [
                warm & (d == 0),
                warm & (abs(d) == 1),
                warm & (d == -1),
                warm & (d == 1),
                warm & (d >= 2),
                warm & (d <= -2),
                pair & (d == 0),
                pair & (abs(d) == 1),
                warm & (t == 6),
            ],
            2,
        )
        * 2.0
    )


def preparation(o, s):
    n = len(s["actor"])
    j = np.arange(n)
    u = s["actor"]
    history = s["history"][j, u]

    def intervals(h):
        return np.sort(np.where(h[:, 1:], np.arange(1, 64), 999), axis=1)[:, :3].T

    gap, older, third = intervals(history)
    active = gap <= 10
    regular = active & (older - gap <= 10)
    old = np.where(regular, older - gap, 999)
    team = (np.arange(10)[None, :] // 5 == u[:, None] // 5) & (s["hp"] > 0) & (np.arange(10)[None, :] != u[:, None])
    pose = s["poses"][:, :, :3]
    dist = np.linalg.norm(pose - pose[j, u, None, :], axis=2)
    nearest = np.where(team.any(1), np.where(team, dist, np.inf).argmin(1), u)
    before, penult, _ = intervals(s["history"][j, nearest])
    family, selected, lag = equipment(s)
    basis = np.eye(7)[(TICKS - 4).clip(0, 6)]
    kit = (family[:, None, :, None] * basis[None, :, None, :]).reshape(n, 15, -1) * 3.0
    wound = np.where(s["out"][:, 1] > 0, o["y"][s["m"], 1] - s["delay"], 999)
    assert (wound >= s["retry"]).all()
    q = s["q"]
    print(
        "samples, hits on retry, later",
        len(q),
        np.sum((wound[q] < 999) & (wound[q] == s["retry"][q])),
        np.sum((wound[q] < 999) & (wound[q] > s["retry"][q])),
    )
    print(
        "coverage",
        family[q].sum(0),
        "lag",
        np.quantile(lag[q][family[q].any(1)], [0, 0.5, 1]),
        "recent",
        active[q].sum(),
        "regular",
        regular[q].sum(),
        flush=True,
    )
    return dict(
        phase=cadence(gap, active, regular),
        reflect=cadence(13 - gap, active, regular),
        peer=cadence(before, before <= 10, (before <= 10) & (penult - before <= 10)),
        stale=cadence(old, regular, regular & (third - older <= 10)),
        kit=kit,
        family=family,
        selected=selected,
        lag=lag,
        active=active,
        regular=regular,
        gap=gap,
        wound=wound,
    )


def rates(s, F, X, tr, te, trial, wide):
    raw = F["full"]
    i, j, event = trial
    use = tr[i]
    calendar = np.eye(15)[:, :11] * 4.0
    x, std = transform(raw, tr)
    base = np.c_[std(raw[i[use]]), calendar[j[use]]]
    width = x.shape[1]
    positions = i[use], j[use]

    # A different hazard for each elapsed tick given no earlier retry.
    def fit(tags):
        z = base
        if tags:
            z = np.column_stack([base, *(X[tag][positions] for tag in tags)])
        coef = logistic(z, event[use], penalty=75)
        at = (std(raw[te]) @ coef[:width])[:, None] + (calendar @ coef[width : width + 11])[None, :]

        def apply(test, traits=None):
            score = at
            if traits is not None:
                score = score + ((std(traits[te]) - std(raw[te])) @ coef[:width])[:, None]
            start = width + 11
            for key in test:
                a = X[key][te]
                end = start + a.shape[-1]
                score = score + a @ coef[start:end]
                start = end
            assert start == len(coef)
            h = expit(score) * (s["left"][te, None] >= TICKS)
            return -np.diff(np.cumprod(1 - h, axis=1), prepend=1.0, axis=1)

        return apply

    out = {}
    for name, tags in (("pulse", ()), ("phase", ("phase",)), ("weapon", ("kit",)), ("combined", ("phase", "kit"))):
        fn = fit(tags)
        out[name] = fn(tags)
        if name == "phase" and wide:
            for tag in ("reflect", "peer", "stale"):
                out[tag] = fn((tag,))
            out["wrong"] = fn(tags, F["controls"]["wrong"])
            out["borrow"] = fn(("peer",), F["controls"]["borrow"])
    return out


def conversion(s, F, X, tr, te):
    # The matched Hedenbergite head gives a common P(damage | retry).
    # Add a separate fit that can vary with the hypothetical retry tick.
    once = tr & (s["retry"] < 999)
    y = s["out"][:, 1]
    baseline = F["full"]
    x, std = transform(baseline, once)
    const = expit(std(baseline[te]) @ logistic(x, y[once], penalty=90))

    def context(j, step):
        t = step + 1
        left = s["left"][j] - t
        return np.c_[
            baseline[j],
            X["family"][j],
            X["phase"][j, step],
            t / 10,
            t <= 6,
            t >= 8,
            left / 12,
            left >= 4,
            left >= 6,
            left >= 8,
        ]

    selected = np.flatnonzero(once)
    k = s["retry"][selected] - 1
    raw = context(selected, k)
    a, scale = transform(raw, np.arange(len(raw)))
    weights = logistic(a, y[once], penalty=115)
    candidates = context(np.repeat(te, 15), np.tile(TICKS - 1, len(te)))
    varied = expit(scale(candidates) @ weights).reshape(-1, 15)
    return const[:, None], varied


def value(s, F, tr, te, mass):
    # States are no retry, early and late retry with or without damage.
    x, std = transform(F["core"], tr)
    test = std(F["core"][te])
    y = s["win"][tr]
    early = s["retry"] <= 6
    flags = np.c_[s["out"][:, 0], early, s["out"][:, 1]]
    active = flags[tr]
    weights = logistic(np.c_[x, active * 4], y, penalty=60)
    outcomes = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 0, 1]])
    price = expit((test @ weights[:-3])[:, None] + 4 * (outcomes @ weights[-3:]))

    def expected(p):
        hit = p[:, :, 1]
        other = p[:, :, 0] - hit
        v = np.c_[1 - p[:, :, 0].sum(1), other[:, :6].sum(1), other[:, 6:].sum(1), hit[:, :6].sum(1), hit[:, 6:].sum(1)]
        return (v * price).sum(1)

    values = {k: expected(p) for k, p in mass.items() if k in ("phase", "pulse", "combined", "delay")}
    values["resources"] = expit(test @ logistic(x, y, penalty=60))
    values["oracle"] = expit(test @ weights[:-3] + 4 * (flags[te] @ weights[-3:]))
    x, std = transform(F["full"], tr)
    values["direct"] = expit(std(F["full"][te]) @ logistic(x, y, penalty=110))
    return values


def fit(s, F, X, cv, wide):
    q = s["q"]
    a = s["a"]
    trial = passage(s)
    forecasts = {}
    prices = {}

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
        prob = rates(s, F, X, tr, te, trial, wide)
        const, varied = conversion(s, F, X, tr, te)
        branches = {k: np.stack([v, v * const], axis=2) for k, v in prob.items()}
        for key, base in (("delay", "phase"), ("untimed", "pulse"), ("equipped", "combined")):
            p = prob[base]
            branches[key] = np.stack([p, p * varied], axis=2)
        for name, y in branches.items():
            assign(forecasts, name, held, y)
        for name, p in value(s, F, tr, te, branches).items():
            assign(prices, name, held, p)
    for v in [*forecasts.values(), *prices.values()]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    for v in forecasts.values():
        assert np.all(v[:, :, 0] >= v[:, :, 1]) and np.all(v.sum(1) <= 1 + 1e-10)
        assert (v[s["left"][q, None] < TICKS] == 0).all()
    return forecasts, prices


def report(rows, z, s, X, split, forecasts, prices):
    q = s["q"]
    frame = z["frame"].iloc[s["a"][q] - s["n"]]
    all0 = np.arange(len(q))
    distinct = np.unique(np.c_[s["r"][q], s["now"][q], s["actor"][q]], axis=0, return_index=True)[1]
    scopes = dict(
        all=all0,
        first=crossing(s, all0, np.zeros(len(q))),
        unique=distinct,
        active=np.flatnonzero(X["active"][q]),
        six=np.flatnonzero(s["left"][q] >= 6),
    )
    if split == "strict":
        scopes.update(cold=np.flatnonzero(~X["active"][q]), regular=np.flatnonzero(X["regular"][q]))
    y = (s["retry"][q, None] == TICKS) * 1.0
    yt = y * s["out"][q, 1, None]
    keys = ["exact", "retry", "by6", "damage", "early_retry_damage", "joint"]

    def loss(p):
        err = p[:, :, 0] - y
        inj = p[:, :, 1] - yt
        none = err.sum(1) ** 2
        return np.c_[
            none + (err**2).sum(1),
            none,
            err[:, :6].sum(1) ** 2,
            inj.sum(1) ** 2,
            inj[:, :6].sum(1) ** 2,
            none + ((err - inj) ** 2 + inj**2).sum(1),
        ]

    scores = {k: loss(v) for k, v in forecasts.items()}
    for name, idx in scopes.items():
        for one, two in [("pulse", "phase"), ("phase", "combined"), ("weapon", "combined"), ("pulse", "combined")] + (
            [("phase", "delay"), ("combined", "equipped"), ("untimed", "delay"), ("pulse", "weapon")]
            + [(k, "phase") for k in ("stale", "reflect", "peer", "wrong", "borrow")]
            if name == "all"
            else []
        ):
            if one not in scores:
                continue
            jj = range(6) if name == "all" else [0, 3]
            summarize(
                rows,
                frame.iloc[idx],
                "forecast",
                split,
                name,
                one + "_vs_" + two,
                [keys[j] for j in jj],
                scores[one][idx][:, jj],
                scores[two][idx][:, jj],
            )
        if name in ("all", "first"):
            win = s["win"][q[idx]]
            for one, two in [
                ("resources", "phase"),
                ("pulse", "phase"),
                ("phase", "combined"),
                ("resources", "combined"),
                ("direct", "combined"),
                ("oracle", "combined"),
            ]:
                summarize(
                    rows,
                    frame.iloc[idx],
                    "win",
                    split,
                    name,
                    one + "_vs_" + two,
                    ["actor_side"],
                    ((prices[one][idx] - win) ** 2)[:, None],
                    ((prices[two][idx] - win) ** 2)[:, None],
                )
    if split != "strict":
        return
    for key in ("pulse", "phase", "weapon", "combined", "delay", "equipped"):
        v = forecasts[key]
        p = v[:, :, 0]
        a = np.c_[p.sum(1), p[:, :6].sum(1), v[:, :, 1].sum(1), p.max(1)]
        actual = np.c_[y.sum(1), y[:, :6].sum(1), yt.sum(1), y[all0, p.argmax(1)]]
        summarize(rows, frame, "calibration", split, "all", key, ["retry", "by6", "damage", "peak_tick"], a, actual)
        if key not in ("phase", "pulse", "combined"):
            continue
        for endpoint, score, ok, cut, lead in (
            ("exact", p.max(1), y[all0, p.argmax(1)] > 0, 0.30, s["retry"][q]),
            ("damage", v[:, :, 1].sum(1), yt.sum(1) > 0, 0.18, X["wound"][q]),
        ):
            idx = crossing(s, np.flatnonzero(score >= cut), score)
            if not len(idx):
                continue
            hit = ok[idx]
            rows.append(
                dict(
                    panel="alarm",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=endpoint,
                    n=len(idx),
                    one=score[idx].mean(),
                    two=hit.mean(),
                    threshold=cut,
                    hits=hit.sum(),
                    rounds=len(scopes["first"]),
                    median_s=np.median(lead[idx[hit]]) / 64 if hit.any() else np.nan,
                )
            )
            if endpoint == "exact" and key == "combined":
                for choose in (hit & (yt[idx].sum(1) > 0), ~hit, ~hit & (y[idx].sum(1) > 0)):
                    if choose.any():
                        i = idx[np.argmax(score[idx] * choose)]
                        j = q[i]
                        f = frame.iloc[i]
                        print(
                            "example",
                            f.series,
                            f.demo,
                            f["round"],
                            s["now"][j],
                            slot(s["actor"][j]),
                            X["selected"][j],
                            X["gap"][j],
                            p[i].argmax() + 1,
                            round(score[i], 5),
                            s["retry"][j],
                            X["wound"][j],
                            s["win"][j],
                            flush=True,
                        )


def main():
    d, z, r, o, w, b, s = setup()
    F = design(z, o, w, b, s)
    X = preparation(o, s)
    rows = []
    for split, cv in clocks(d, z, r):
        forecasts, prices = fit(s, F, X, cv, split == "strict")
        report(rows, z, s, X, split, forecasts, prices)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "enstatitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
