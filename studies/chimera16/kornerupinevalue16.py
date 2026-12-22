"""Kornerupine. Price no plant, plant at the nearer site and plant elsewhere.

Primary strict development T-win Brier on the first eligible quiet-pair
read per round. Half equally mixes Iolite Pressure with Branch. Freeze
inputs 32 ticks after a gun death. Retain Pressure itself on all reads
where the bomb is already down. Only development data and spectator
information. No tactical recommendation or suggestion of intention.

Use the Sugilite radar landmarks and the site nearer the latest observed
carrier by route (held at the kill and still alive, not confirmed now).
With no carrier use the site with higher T approach mass. Measure each
side's strength near both footprints and their lanes, including smoke
and approximate flash, and response to the last half-second's movement.
Fit P(plant), then P(other site | plant), in legal outer training demos.
Fit separate conditional T-win regressions on no-plant and plant clocks.
Training plants also supply a site-relative block: how well is the site
that will host the plant currently supported versus its alternative?
Evaluate both hypothetical destinations on every preplant test read.
Average the two prices by their conditional probabilities before mixing
with no plant. No held predictions enter any fitting. Fit the Iolite
ordinary roster logit in the same outer training demos for the offsets.

Direct fits the same raw covariates without branch outcomes, and Match
mixes Direct with Pressure. Binary refits with plant vs no plant only.
Half_site uses a uniform site allocation given a plant. Flip reverses
conditional site probabilities. Dry removes smoke and flash in the
added tactical fields. Peer cycles recent displacements across living
teammates. The active plant state and both Iolite fits are unaffected.
Oracle_site is a diagnostic with actual site on actual plants, estimated
site otherwise, and the same probability of planting. Oracle_plant
substitutes true plant status alone. Oracle_both substitutes both.
Those three never supply deployable scores or other predictors.

Exploratory follow-up after the primary read. Compact removes all
new proximity and exposure terms from the plant occurrence model.
Anchor does this for the outcome given no plant too. Plain also pools
both sites in the plant price. Race fits separate probabilities that
the round ends before a plant with T or CT winning. Normalize those
two probabilities together with Compact's plant probability to sum to one,
then use the original site-conditional plant values. Race_pool switches
to Plain's plant value, and Race_wrong swaps destinations. Gate is the
equal average of Pressure and Race. Mass is the probability of planting
on the alternate site, not the probability given a plant. Compact_mass
uses Compact plant probability, versus rawmass with the same probability
but with site choice learned without added geography. Secondary analyses
are exploratory. Uncertainty intervals do not include development search.

Separate the value of the added routing evidence from all price terms:
Anchor_base retains Anchor's conditional values with the original
site forecast using no new geometry. Contrast adjusts Pressure by
the same probability difference between Anchor and Anchor_base,
clipping at zero and one. Equal keeps the mean of Pressure and Anchor.
Named plant probability controls use held alternatives from the
same legal refit but never train on these probabilities. Compare
alarm coverage, lead to actual plants and false positives at 20%
on the first preplant read when eligible. Wrong rotates movement,
Unscreened drops utility in the added site terms. The retrospectively
observed alternate plant is not evidence of a change of intention.
Agree and Disagree compare the eight-cell estimate of the focus site
with the minimum route over the entire radar footprint. Disconnected
nav cells and distance fallbacks can produce unstable site assignments.
The sensitivity holds forecasts fixed and omits conflicting rows.

Mask clear32 retrospectively excludes any next death within 500ms.
Evaluate all clocks once each after collapsing player perspectives.
No horizon censoring beyond round end. Bootstrap whole series with
fixed predictions. Overlapping development folds, no reserve checks.
"""

import numpy as np
import pandas as pd
from grovegrid16 import routes
from sugilitevalue16 import OUT, SPLIT, development, expit, features, fit, intercept, prepare, probe, report, saved


def targets(z, u, data, post, d):
    r = z["r"][u]
    with np.load(OUT / "fuseclock-local.npz") as f:
        times = np.full(len(d), np.inf)
        times[f["r"]] = f["tick"]
        where = np.zeros((len(d), 3))
        where[f["r"]] = f["bomb"]
    delay = times[r] - z["tick"][u]
    np.testing.assert_array_equal(post, delay <= 0)
    plant = np.isfinite(delay) & (delay > 0)
    actual = np.linalg.norm(where[r, None, None] - data[-1], axis=3).min(2).argmin(1)
    other = (actual != data[4]) & plant
    return plant, other, delay


def lanes(data, blocks):
    now, _, live, c4, focus, dist, *_ = data
    n = len(now)
    row = np.arange(n)
    dims = dist.reshape(n, 10, 2, 24)
    reach = dims[:, :, :, :8].min(3)
    hand = (c4[:, :, None] * reach).sum(1)
    reach = np.exp(-reach / 850) * live[:, :, None]
    hp = now[:, :, 5] / 100

    def summary(x):
        return x.reshape(n, 2, 5, 2).sum(2).transpose(0, 2, 1)

    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    gate = np.concatenate(
        [
            summary(reach),
            summary(reach * hp[:, :, None]),
            summary(reach * ready[:, :, None]),
            (np.exp(-hand / 850) * c4.any(1)[:, None])[:, :, None],
        ],
        2,
    )
    outs = {}
    for k, i, j in [("live", "contest", "elsewhere"), ("dry", "dry", "fardry"), ("peer", "peer", "farpeer")]:
        # Mean territory, second arrival, force, visible pressure,
        # redundant pressure and uncovered approach on each ring.
        def take(x):
            x = x.reshape(n, 6, 3)
            return 0.5 * x[:, :, 0] + 0.5 * x[:, :, 1]

        near = np.c_[gate[row, focus], take(blocks[i])]
        far = np.c_[gate[row, 1 - focus], take(blocks[j])]
        outs[k] = np.stack([near, far], 1)
    return outs


def scale(a, sel):
    return ((a - a[sel].mean(0)) / a[sel].std(0).clip(0.05)).clip(-5, 5)


def run(z, d, u, s, prepared, paths, plant, other):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    keys = ["pressure", "direct", "binary", "branch", "half_site", "flip", "oracle_site", "oracle_plant", "oracle_both"]
    keys += ["compact", "anchor", "anchor_base", "plain", "race", "race_pool", "race_wrong"]
    if s == "strict":
        keys += ["dry", "peer"]
    out = {k: np.full(len(r), np.nan) for k in keys}
    diag = {
        k: np.full(len(r), np.nan)
        for k in (
            "plant",
            "other",
            "near",
            "far",
            "none",
            "mass",
            "rawplant",
            "rawmass",
            "compact_mass",
            "race_plant",
            "race_mass",
        )
    }
    if s == "strict":
        diag.update({k: np.full(len(r), np.nan) for k in ("wrong", "unscreened")})
    for train, test in zip(*z[s], strict=True):
        fitset, held = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[fitset]]))
        assert not legal[r[held]].any()
        raw = reg[legal]
        mu = raw.mean(0)
        sd = raw.std(0).clip(0.05)
        prior = intercept(((here - mu) / sd).clip(-5, 5)) @ fit(intercept(((raw - mu) / sd).clip(-5, 5)), y[legal], 100)
        x = intercept(scale(base, fitset))
        direct = expit(prior[held] + x[held] @ fit(x[fitset], target[fitset], 300, prior[fitset]))
        for a in out.values():
            a[held] = direct
        t = fitset & ~post
        v = held & ~post
        yes = t & plant
        no = t & ~plant

        def predict(a, h, b, truth, ridge, offset=False, v=v, prior=prior):
            if offset:
                return expit(prior[v] + b @ fit(a[h], truth[h], ridge, prior[h]))
            return expit(b @ fit(a[h], truth[h], ridge))

        def branch(key, t=t, v=v, yes=yes, no=no, prior=prior, predict=predict):
            q = paths[key]
            raw = intercept(scale(np.c_[base, q[:, 0], q[:, 1]], t))
            prob = predict(raw, t, raw[v], plant, 125)
            alternate = predict(raw, yes, raw[v], other, 100)
            none = predict(raw, no, raw[v], target, 300, True)
            # Pricing contrast between the site actually reached and the other.
            gap = q[:, 0] - q[:, 1]
            gap = (gap / gap[yes].std(0).clip(0.05)).clip(-5, 5)
            priced = np.c_[raw[yes], gap[yes] * (1.0 - 2.0 * other[yes, None])]
            beta = fit(priced, target[yes], 300, prior[yes])
            a = prior[v] + raw[v] @ beta[: raw.shape[1]]
            b = gap[v] @ beta[raw.shape[1] :]
            near, far = expit(a + b), expit(a - b)
            converted = near + (far - near) * alternate
            expected = none + prob * (converted - none)
            if key != "live":
                diag["wrong" if key == "peer" else "unscreened"][v] = alternate * diag["rawplant"][v]
                out[key][v] = expected
                return
            out["direct"][v] = predict(raw, t, raw[v], target, 300, True)
            pure = predict(raw, yes, raw[v], target, 300, True)
            out["binary"][v] = none + prob * (pure - none)
            out["branch"][v] = expected
            out["half_site"][v] = none + prob * ((near + far) * 0.5 - none)
            out["flip"][v] = none + prob * (far + (near - far) * alternate - none)
            actual = np.where(other[v], far, near)
            out["oracle_site"][v] = none + prob * (np.where(plant[v], actual, converted) - none)
            out["oracle_plant"][v] = np.where(plant[v], converted, none)
            out["oracle_both"][v] = np.where(plant[v], actual, none)
            simple = intercept(scale(base, t))
            rawprob = predict(simple, t, simple[v], plant, 125)
            rawalt = predict(simple, yes, simple[v], other, 100)
            rawno = predict(simple, no, simple[v], target, 300, True)
            rawyes = predict(simple, yes, simple[v], target, 300, True)
            out["compact"][v] = none + rawprob * (converted - none)
            out["anchor"][v] = rawno + rawprob * (converted - rawno)
            out["anchor_base"][v] = rawno + rawprob * (near + (far - near) * rawalt - rawno)
            out["plain"][v] = rawno + rawprob * (rawyes - rawno)
            w = predict(simple, t, simple[v], (~plant) & (target == 1), 180)
            l = predict(simple, t, simple[v], (~plant) & (target == 0), 180)
            norm = w + l + rawprob
            out["race"][v] = (w + rawprob * converted) / norm
            out["race_pool"][v] = (w + rawprob * rawyes) / norm
            out["race_wrong"][v] = (w + rawprob * (far + (near - far) * alternate)) / norm
            for name, arr in dict(
                compact_mass=rawprob * alternate,
                race_plant=rawprob / norm,
                race_mass=rawprob * alternate / norm,
                plant=prob,
                other=alternate,
                near=near,
                far=far,
                none=none,
                mass=prob * alternate,
                rawplant=rawprob,
                rawmass=rawprob * rawalt,
            ).items():
                diag[name][v] = arr

        branch("live")
        if s == "strict":
            for k in ["dry", "peer"]:
                branch(k)
    out["half"] = (out["pressure"] + out["branch"]) / 2
    out["contrast"] = (out["pressure"] + out["anchor"] - out["anchor_base"]).clip(0, 1)
    out["equal"] = (out["pressure"] + out["anchor"]) / 2
    out["gate"] = (out["pressure"] + out["race"]) / 2
    out["match"] = (out["pressure"] + out["direct"]) / 2
    assert np.isfinite(list(out.values())).all()
    assert all(np.isfinite(a[~post]).all() for a in diag.values())
    return out, diag


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))
    plant, other, delay = targets(z, u, data, post, d)
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
        pre=~post,
    )
    x = routes(d, z["r"][u], data[0][:, None])[:, 0]
    c4 = data[3]
    mass = (np.exp(-x / 800) * data[2][:, :, None])[:, :5].sum(1)
    robust = np.where(c4.any(1), (c4[:, :, None] * x).sum(1).argmin(1), mass.argmax(1))
    agree = robust == data[4]
    print("unstable", int((first & ~post & ~agree).sum()), int((first & other & ~agree).sum()), flush=True)
    rows = []
    for s in SPLIT:
        p, a = run(z, d, u, s, prepared, paths, plant, other)
        print(s, {k: round(float(((b[first] - y[first]) ** 2).mean()), 7) for k, b in p.items()}, flush=True)
        for tag, sel in groups.items():
            if s != "strict" and tag not in ("first", "all", "clear32"):
                continue
            tests = [
                ("half", "pressure"),
                ("half", "match"),
                ("branch", "direct"),
                ("branch", "binary"),
                ("direct", "pressure"),
            ]
            tests.extend(
                [("equal", "pressure"), ("anchor", "pressure"), ("anchor", "anchor_base"), ("contrast", "pressure")]
            )
            tests.extend([("gate", "pressure"), ("race", "pressure"), ("race", "race_pool"), ("race", "plain")])
            if tag in ("first", "all"):
                tests.extend(
                    [("compact", "branch"), ("anchor", "compact"), ("anchor", "plain"), ("race", "race_wrong")]
                )
                tests.extend([("branch", k) for k in ("half_site", "flip")])
                tests.extend([(k, "branch") for k in ("oracle_site", "oracle_plant", "oracle_both")])
                if s == "strict":
                    tests.extend([("branch", k) for k in ("peer", "dry")])
            for name, ref in tests:
                report(rows, s, tag, sel, name, ref, p, y, fr)
            if tag in ("first", "all"):
                for k, b, t in [
                    ("plant", "rawplant", plant),
                    ("mass", "rawmass", other),
                    ("compact_mass", "rawmass", other),
                    ("race_plant", "rawplant", plant),
                    ("race_mass", "rawmass", other),
                ]:
                    report(rows, s, k + "_" + tag, sel & ~post, k, b, a, t, fr)
        for key in ["compact_mass", "rawmass"]:
            active = first & ~post & (a[key] >= 0.20)
            success = active & other
            rows.append(
                dict(
                    split=s,
                    scope="alarm20",
                    model=key,
                    ref="alternate",
                    n=int(active.sum()),
                    hits=int(success.sum()),
                    forecast=a[key][active].mean(),
                    observed=other[active].mean(),
                    leadsec=np.median(delay[success]) / 64,
                )
            )
        if s == "strict":
            for key in ("wrong", "unscreened"):
                report(rows, s, "compact_mass_first", first & ~post, "compact_mass", key, a, other, fr)
            for k, flag in [("agree", agree), ("disagree", ~agree)]:
                sel = first & ~post & flag
                report(rows, s, k + "_mass", sel, "compact_mass", "rawmass", a, other, fr)
                report(rows, s, k + "_win", sel, "anchor", "pressure", p, y, fr)
            best = np.where(first & other & ~post & agree, a["compact_mass"] - a["rawmass"], -1).argmax()
            print(
                "case",
                fr.iloc[best][["series", "demo", "round"]].to_dict(),
                z["tick"][u[best]],
                delay[best],
                data[4][best],
                y[best],
                {
                    j: round(float((p | a)[j][best]), 3)
                    for j in ["rawmass", "compact_mass", "near", "far", "pressure", "anchor", "anchor_base"]
                },
                flush=True,
            )
            assert abs(((y[first] - p["pressure"][first]) ** 2).mean() - 0.18187693) < 1.0e-8
            for k in ["branch", "half_site"]:
                i = np.argmax(
                    np.where(first & ~post & (lag > 32), abs(p["branch"] - p["pressure" if k == "branch" else k]), -1)
                )
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    delay[i],
                    other[i],
                    data[4][i],
                    data[0][i, :, 5],
                    {j: round(float(b[i]), 3) for j, b in (p | a).items()},
                    flush=True,
                )
            for sel in [first & ~post, ~post]:
                print(
                    "mean abs conditional spread, mass-weighted, shift",
                    np.mean(abs(a["near"] - a["far"])[sel]),
                    np.mean((abs(a["near"] - a["far"]) * a["plant"])[sel]),
                    np.mean(abs(p["branch"] - p["binary"])[sel]),
                )
    pd.DataFrame(rows).to_csv(OUT / "kornerupinevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
