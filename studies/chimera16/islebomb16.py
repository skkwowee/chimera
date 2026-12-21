"""Does a projected carrier contest change round forecasts?

Development only. Reuse the havenbomb carrier cohort and replay-selected
escort and CT. At injury, the carrier, escort, and defender each have
a survival bit. Summarize other deaths by side, giving 160 states.
Observed states, escort hits and plant labels are training targets only.
Fit T-win logits conditional on outcomes within each training fold.
At held clocks integrate over all branches using strict held actor risks.
Swap one actor's risk with another living teammate while preserving the
number distribution for each side. The dyad and locations stay fixed.

Escort means a living noncarrier T damages this CT before either member
of the carrier/defender pair hits the other, by 3s and at or before carrier
death. This does not require the named escort to hit first. Plant means
team completion within 15s. The chain models an escort hit conditional on
the casualty state, plant conditional on both, and T win under each of
four possible combinations. This is a statistical factorization, not a
causal sequence. Person-level hazards are independent before summation.
Some states are implausible. Anchored shifts forecast logits at each
held clock to match havenbomb held marginals, without changing the odds
ratios across casualty scenarios. Independent substitutes these held
probabilities directly. Adjusted adds anchored minus count to the
previous fordhelp two-second round forecast and clips to [0,1].
No_cover drops the dependence of plant on the escort hit given the
casualty scenario. Early is before 45s. Injured requires a carrier who
survived the index wound. Near uses the 850-unit route cutoff. Scores
weight series, rounds and observations equally within each parent.
Intervals bootstrap held series without repeating the fits. No claim of player perception or agency.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from estuaryvalue16 import standard
from gapfresh16 import rotate
from havenbomb16 import cohort, design, masks
from history16 import OUT, development
from inletrole16 import fit, intercept
from order16 import weights
from scipy.special import expit

CAT = np.indices((2, 2, 2, 4, 5)).reshape(5, -1).T
TC = CAT[:, 0] + CAT[:, 1] + CAT[:, 3]
CC = CAT[:, 2] + CAT[:, 4]


def archive(name):
    with np.load(OUT / (name + "-local.npz")) as f:
        return dict(f)


def sources(z, c, m):
    bank = archive("estuarybank")
    net = archive("grovenet-strict-holder")
    prior = archive("grovebomb-win")
    haven = archive("havenbomb")
    with np.load(OUT / "grovebomb-local.npz") as f:
        live = bank["live"]
        sel = f["carry"].any(1) & (live[:, :5].sum(1) > 1) & live[:, 5:].any(1)
    for field in ("r", "tick"):
        for f in (net, prior, bank):
            np.testing.assert_array_equal(z[field], f[field][sel])
        np.testing.assert_array_equal(z[field], haven[field])
    np.testing.assert_array_equal(c, haven["carrier"])
    for k in ("a", "h"):
        np.testing.assert_array_equal(m[k], haven[k])
    risk = net["actor224"][sel, :, :, 0].astype(float) * z["live"][:, :, None]
    scores = dict(holder=net["win224"][sel], previous=prior["count"][sel], previous_C4=prior["carrier"][sel])
    strict = {k: bank["strict_" + k][:, sel] for k in ("train", "test", "offset")}
    np.testing.assert_array_equal(strict["test"].sum(0), 1)
    return strict, risk, scores, haven


def counts(p):
    out = np.ones((len(p), 1))
    for value in p.T:
        v = value[:, None]
        out = np.pad(out * (1 - v), ((0, 0), (0, 1))) + np.pad(out * v, ((0, 0), (1, 0)))
    return out


def scenarios(risk, c, h, a):
    n = len(c)
    s = np.arange(10)
    t = (s < 5) & (c[:, None] != s) & (h[:, None] != s)
    v = (s >= 5) & (a[:, None] != s)
    tsum = counts(risk[t].reshape(n, 3))
    csum = counts(risk[v].reshape(n, 4))
    prob = tsum[:, CAT[:, 3]] * csum[:, CAT[:, 4]]
    row = np.arange(n)
    for i, pick in enumerate([c, h, a]):
        p = risk[row, pick, None]
        prob *= np.where(CAT[None, :, i], p, 1 - p)
    np.testing.assert_allclose(prob.sum(1), 1)
    np.testing.assert_allclose(prob @ TC, risk[:, :5].sum(1), atol=1e-7)
    np.testing.assert_allclose(prob @ CC, risk[:, 5:].sum(1), atol=1e-7)
    return prob


def branches(z, m, c, step, p):
    u = np.arange(len(c))
    h, a = m["h"], m["a"]
    live = z["live"]
    nt = live[:, :5].sum(1)
    nc = live[:, 5:].sum(1)
    dead = z["died"] <= step
    t = dead[:, :5].sum(1)
    v = dead[:, 5:].sum(1)
    rc, rh, ra = [dead[u, j].astype(int) for j in (c, h, a)]
    actual = np.ravel_multi_index((rc, rh, ra, t - rc - rh, v - ra), (2, 2, 2, 4, 5))
    survT = nt[:, None] - TC
    survC = nc[:, None] - CC
    count = np.stack(
        np.broadcast_arrays(
            TC * 3,
            CC * 3,
            2 * (survT == 0),
            2 * (survC == 0),
            survT == 1,
            survC == 1,
            TC / nt[:, None] * 3,
            CC / nc[:, None] * 3,
        ),
        2,
    )
    holder, other, ct = CAT[:, :3].T
    goal = np.exp(-m["range"][:, None] / 750)
    danger = m["exposed"][:, None]
    actors = np.stack(
        np.broadcast_arrays(
            2 * holder,
            2 * other,
            2 * ct,
            holder * ct,
            other * ct,
            other * holder,
            holder * goal,
            ct * goal,
            holder * danger,
            other * danger,
            ct * danger,
        ),
        2,
    )
    w = dict(real=scenarios(p, c, h, a))
    alt = rotate(live)
    for key, slot in dict(carrier=c, defender=a, escort=h).items():
        # Skip the carrier for the swapped escort, even if no one else remains.
        if key == "escort":
            others = live.copy()
            others[u, c] = False
            peer = rotate(others)[u, slot]
        else:
            peer = alt[u, slot]
        swapped = p.copy()
        swapped[u, slot] = p[u, peer]
        swapped[u, peer] = p[u, slot]
        w[key] = scenarios(swapped, c, h, a)
        np.testing.assert_allclose(w[key] @ TC, w["real"] @ TC, atol=1e-7)
    return np.concatenate([count, actors], 2).astype(float), actual, w


def anchor(logits, prob, target):
    # One intercept per row, preserving the odds ratio between any two
    # scenarios. Targets are frozen held probabilities, never labels.
    lo = np.full(len(target), -60.0)
    hi = np.full(len(target), 60.0)
    for _ in range(25):
        mid = (lo + hi) * 0.5
        below = (prob * expit(logits + mid[:, None])).sum(1) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out = expit(logits + ((lo + hi) * 0.5)[:, None])
    np.testing.assert_allclose((out * prob).sum(1), target, atol=1e-6)
    return out


def fold(base, x, truth, offset, tr, te, cat, idx, probs, y, plant, escort, step):
    # Ordinary-clock prior was trained once per strict fold. Standardize within fold.
    context = intercept(np.c_[offset, 0.25 * standard(base, tr), 0.12 * standard(x, tr)])
    target = y[tr]
    a = context[tr]
    b = context[te]
    q = cat[np.arange(len(idx)), idx]
    out = {}
    w = probs["real"][te]

    def avg(t):
        return (w * t).sum(1)

    def logits(value, cols, tag=None, prior=True):
        extra = np.empty((len(idx), 0)) if tag is None else tag
        mult = 1 if prior else 3.5
        train = np.c_[a * mult, q[tr, :cols], extra[tr]]
        co = fit(train, value[tr], 150 if prior else 75, offset[tr] if prior else 0)
        left = (b * mult) @ co[: b.shape[1]]
        if prior:
            left = left + offset[te]
        const = left[:, None] + (cat[te, :, :cols] @ co[b.shape[1] : b.shape[1] + cols])
        return const, co[b.shape[1] + cols :]

    if step == 128:
        out["direct"] = expit(b @ fit(a, target, 150, offset[tr]) + offset[te])
        out["ordinary"] = expit(offset[te])
    width = cat.shape[2]
    for key, dim in [("count", 8), ("roles", width)]:
        val = expit(logits(y, dim)[0])
        out[key] = avg(val)
        if key == "roles":
            for name, mass in probs.items():
                if name != "real":
                    out["swap_" + name] = (mass[te] * val).sum(1)
    # Event head with independent ridge strength, trained on actual training fates.
    E = escort[:, None].astype(float) * 2
    P = plant[:, None].astype(float) * 2
    escort_logits = logits(escort, width, prior=False)[0]
    pe = expit(escort_logits)
    pp = expit(logits(plant, width, prior=False)[0])
    for key, event, prob in [("plant", P, pp), ("escort", E, pe)]:
        v, coef = logits(y, width, event)
        p0 = expit(v)
        p1 = expit(v + 2 * coef[0])
        out[key] = avg(p0 + prob * (p1 - p0))
        forecast = truth["integrate_pair"] if key == "plant" else truth["p_escort"]
        out["separate_" + key] = avg(p0 + forecast[te, None] * (p1 - p0))
        out["forecast_" + key] = avg(prob)
    pp0, t = logits(plant, width, E, prior=False)
    plant0, plant1 = expit(pp0), expit(pp0 + 2 * t[0])
    both, coef = logits(y, width, np.c_[E, P, E * P / 2])
    v00 = expit(both)
    v01 = expit(both + 2 * coef[1])
    v10 = expit(both + 2 * coef[0])
    v11 = expit(both + 2 * coef.sum())
    value = (1 - pe) * ((1 - plant0) * v00 + plant0 * v01) + pe * ((1 - plant1) * v10 + plant1 * v11)
    out["chain"] = avg(value)
    out["forecast_joint"] = avg((1 - pe) * plant0 + pe * plant1)

    given_escort = truth["p_escort"][te]
    given_plant = truth["integrate_pair"][te]

    def branch(e, u, v):
        return avg((1 - e) * ((1 - u) * v00 + u * v01) + e * ((1 - v) * v10 + v * v11))

    out["independent"] = branch(given_escort[:, None], given_plant[:, None], given_plant[:, None])
    e = anchor(escort_logits, w, given_escort)
    piv = np.c_[pp0, pp0 + 2 * t[0]]
    joint = np.c_[w * (1 - e), w * e]
    fresh = anchor(piv, joint, given_plant)
    u, v = np.split(fresh, 2, axis=1)
    out["anchored"] = branch(e, u, v)
    out["no_cover"] = branch(pe, pp, pp)
    out["adjusted"] = np.clip(truth["benchmark"][te] + out["anchored"] - out["count"], 0, 1)

    return out


def predict(d, z, b, c, X, m):
    strict, risk, out, truth = sources(z, c, m)
    y = d.win.to_numpy(float)[z["r"]]
    escort = truth["y_escort"].astype(float)
    plant = (b["delay"] <= 15).astype(float)
    np.testing.assert_array_equal(plant, truth["y_plant"])
    truth["benchmark"] = out["previous"]
    frame = d.iloc[z["r"]]
    for step, k in ((128, 1), (320, 2)):
        cat, idx, probs = branches(z, m, c, step, risk[:, :, k])
        for n, (tr, te, offset) in enumerate(zip(strict["train"], strict["test"], strict["offset"], strict=True)):
            if not te.any():
                continue
            for field in ("event", "map", "series"):
                assert set(frame[field][te]).isdisjoint(frame[field][tr])
            pairs = frame.pair.str.split("|", regex=False)
            assert set(pairs[te].explode()).isdisjoint(pairs[tr].explode())
            fitted = fold(
                X["pair"],
                X["full"][:, X["pair"].shape[1] :],
                truth,
                offset,
                tr,
                te,
                cat,
                idx,
                probs,
                y,
                plant,
                escort,
                step,
            )
            for key, value in fitted.items():
                name = key if key in ("direct", "ordinary") else key + str(step)
                if name not in out:
                    out[name] = np.full(len(c), np.nan)
                out[name][te] = value
            if n % 20 == 0:
                print(step, n, flush=True)
    assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in out.values())
    return out, y, plant, escort, truth


def report(d, z, c, m, p, y, plant, escort, truth):
    r = z["r"]
    group = masks(z, m)
    near = group["near"]
    group.update(
        early_injured=(c == z["j"]) & (z["tick"] - z["start"] < 64 * 45),
        injured=c == z["j"],
        early=(z["tick"] - z["start"] < 64 * 45),
        near_injured=near & (c == z["j"]),
    )
    rows = []
    for name in (
        "all",
        "first",
        "near",
        "near_first",
        "contest",
        "clean",
        "injured",
        "early",
        "near_injured",
        "early_injured",
    ):
        s = group[name]
        frame = d.iloc[r[s]].reset_index(drop=True)
        wt = weights(frame)
        tests = [("holder", "direct"), ("previous", "direct"), ("ordinary", "direct"), ("previous_C4", "direct")]
        for suffix in ("128", "320"):
            tests += [
                (a + suffix if a not in ("direct", "holder", "previous") else a, b + suffix)
                for a, b in [
                    ("direct", "count"),
                    ("direct", "roles"),
                    ("direct", "chain"),
                    ("count", "roles"),
                    ("count", "chain"),
                    ("previous", "chain"),
                    ("holder", "chain"),
                    ("roles", "plant"),
                    ("roles", "escort"),
                    ("roles", "chain"),
                    ("plant", "chain"),
                    ("escort", "chain"),
                    ("separate_plant", "plant"),
                    ("separate_escort", "escort"),
                    ("swap_carrier", "roles"),
                    ("swap_escort", "roles"),
                    ("swap_defender", "roles"),
                    ("independent", "anchored"),
                    ("chain", "anchored"),
                    ("roles", "anchored"),
                    ("count", "anchored"),
                    ("previous", "adjusted"),
                    ("previous", "anchored"),
                    ("holder", "anchored"),
                    ("no_cover", "chain"),
                    ("direct", "anchored"),
                ]
            ]
        tests += [("count128", "count320"), ("chain128", "chain320"), ("roles128", "roles320")]
        for ref, key in tests:
            if name not in ("all", "near", "first", "near_first") and ref not in (
                "direct",
                "previous",
                "roles128",
                "count128",
                "swap_carrier128",
            ):
                continue
            old = (p[ref][s] - y[s]) ** 2
            new = (p[key][s] - y[s]) ** 2
            ci = compare(frame, old - new, wt)
            rows.append(
                dict(
                    task="win",
                    scope=name,
                    n=int(s.sum()),
                    rounds=len(np.unique(r[s])),
                    ref=ref,
                    key=key,
                    base=wt @ old,
                    brier=wt @ new,
                    gain=wt @ (old - new),
                    shift=wt @ np.abs(p[ref][s] - p[key][s]),
                    forecast=wt @ p[key][s],
                    rate=wt @ y[s],
                    low=ci["series_low"],
                    high=ci["series_high"],
                    series_up=ci["series_up"],
                    series=ci["series_n"],
                    omit=ci["series_omit_min"],
                )
            )
        if name not in ("all", "near", "first", "near_first"):
            continue
        for task, target, ref in [
            ("plant", plant, "integrate_pair"),
            ("joint", plant, "integrate_pair"),
            ("escort", escort, "p_escort"),
        ]:
            for suffix in ("128", "320"):
                key = "forecast_" + task + suffix
                old = (truth[ref][s] - target[s]) ** 2
                new = (p[key][s] - target[s]) ** 2
                ci = compare(frame, old - new, wt)
                rows.append(
                    dict(
                        task=task,
                        scope=name,
                        n=int(s.sum()),
                        rounds=len(np.unique(r[s])),
                        ref=ref,
                        key=key,
                        base=wt @ old,
                        brier=wt @ new,
                        gain=wt @ (old - new),
                        forecast=wt @ p[key][s],
                        rate=wt @ target[s],
                        low=ci["series_low"],
                        high=ci["series_high"],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "islebomb.csv", index=False, float_format="%.9f")
    print(
        table[(table.scope.isin(["all", "first", "near"])) & table.ref.isin(["direct", "roles320"])][
            ["scope", "ref", "key", "base", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z, b, c, _ = cohort()
    X, m = design(z, b, c)
    p, y, plant, escort, truth = predict(d, z, b, c, X, m)
    np.savez_compressed(OUT / "islebomb-local.npz", r=z["r"], tick=z["tick"], **p)
    report(d, z, c, m, p, y, plant, escort, truth)


if __name__ == "__main__":
    main()
