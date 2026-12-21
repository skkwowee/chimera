"""What changes in the five-second to fifteen-second bridge with navigation?

Use previously held development predictions and fresh conditional
refits within the same training masks. No fit uses outer forecasts. Every upper-level mixture below
uses fixed formulas. The development panels overlap. Their bootstrap
intervals hold predictions fixed and omit selection uncertainty.

load(split, r) reads a matching development bank. price(bank, law,
policy) integrates a supplied 29-state probability law, including
no assigned opening kill. Policy is clock or review. Optional ref
replaces the six-state Shoalwatch step2. Returned 'five' uses the
four outcomes at +5s. 'guard','loose','north','safety' and 'curve'
use six outcomes at +15s including eventual round winner. The guard
counts minimum casualties and surviving openers. Loose switches these
restrictions off at application. The curve recipe is as in Tarnearly.
"""

import argparse
import time

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import normalize, odds, solve
from larchearly16 import LINK, WIN, joint
from northearly16 import DEAD, EARLY, FLIP, OPEN, TEAM, integrate, shift
from northearly16 import path as north
from scipy.special import expit
from tarnearly16 import TO5, TO15, compare, loss, normalize_p
from tarnearly16 import path as bridge
from tarnearly16 import setup as source


def load(split, r):
    r = np.asarray(r)
    bank = {"r": r}
    with np.load(bridge(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        for k in ("branch", "loose", "wipe", "refit"):
            bank[k] = f[k]
    with np.load(north(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        bank["north"] = f["branch"]
    for policy in ("clock", "review"):
        with np.load(OUT / f"shoalwatch-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            bank[policy] = f["step2"]
    return bank


def price(bank, law, policy, ref=None):
    q = normalize_p(np.asarray(law, dtype=float))
    assert q.shape == (len(bank["r"]), 29)
    p = bank[policy] if ref is None else np.asarray(ref, dtype=float)
    assert p.shape == (len(q), 6)
    assert p.min() >= -1.0e-7
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
    current = normalize_p(integrate(q, bank["branch"]))
    five = current @ TO5
    guard = current @ TO15
    loose = normalize_p(integrate(q, bank["loose"])) @ TO15
    before = integrate(q, bank["north"])
    safety = shift(p, guard, loose, 0.5)
    delta = odds(guard @ LINK[:, 1]) - odds(before @ LINK[:, 1])
    v = safety * np.exp(0.5 * delta.clip(-2, 2)[:, None] * LINK[:, 1])
    curve = v / v.sum(1, keepdims=True)
    np.testing.assert_allclose(curve.sum(1), 1, atol=2.0e-7)
    return dict(five=five, guard=guard, loose=loose, north=before, safety=safety, curve=curve)


def path(s):
    return OUT / f"umberflow-{s}-local.npz"


def context():
    z = source()
    r = z["r"]
    n = len(r)
    row = np.arange(n)
    with np.load(OUT / "quayroute-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        route = f["x"]
        old = f["lag"]
        live = f["live"]
    with np.load(OUT / "quaygrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        buttons = f["x"]
        lag = f["lag"]
    with np.load(OUT / "pressgrid-local.npz") as f:
        c = f["carrier"][r]
    with np.load(OUT / "tarnroute-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        actor = f["x"].reshape(n, 10, 5, -1)
        peer = f["lag"].reshape(n, 10, 5, -1)
    # A deliberately wrong living teammate receives the carrier's role.
    other = np.where(live, rotate(live), np.arange(10))
    swapped = c[row[:, None], other]
    np.testing.assert_array_equal(c.sum(1), swapped.sum(1))

    def collect(x, arm, enc, holder):
        def pick(v):
            return (v * holder).sum(1)

        direct = x[:, :, 0] * 1500
        cost = (direct + 1500 * x[:, :, 5]).clip(0)
        clear = x[:, :, 9] * 1800
        progress = x[:, :, 14]
        facing = x[:, :, 17]
        active = arm[:, :, 3]
        zone = arm[:, :, 9]
        drawn = arm[:, :, 0]
        near = enc[:, :, :, 0].max(2)
        close = (enc[:, :, :, 0] * enc[:, :, :, 5]).max(2)
        aimed = (enc[:, :, :, 0] * enc[:, :, :, 3]).max(2)

        # Distances go to a reference point, not the trigger boundary.
        # Exponential proximity softens the time available to move.
        def group(v):
            return (v * live).reshape(n, 2, 5)

        def both(v):
            return np.c_[group(v).sum(2), group(v).max(2)]

        gather = []
        for horizon in (180.0, 500.0, 1100.0):
            m = np.exp(-cost / horizon)
            a = np.exp(-direct / horizon)
            open_ = np.exp(-clear / horizon)
            at = pick(m)
            margin = group(m).sum(2)
            gather.append(
                np.c_[
                    at,
                    pick(a),
                    pick(open_),
                    pick(progress * m),
                    pick(facing * m),
                    pick(near * m),
                    pick(zone * m),
                    pick(m * drawn),
                    pick(m * close),
                    at * (margin[:, 0] - margin[:, 1]),
                    both(m),
                    both(m * progress),
                    both(m * near),
                ]
            )
        inside = pick(zone)
        context = np.c_[
            pick(zone * progress),
            inside,
            pick(zone * near),
            pick(zone * close),
            pick(active * near),
            pick(near),
            pick(close),
            pick(aimed),
            pick(drawn * near),
            pick(facing),
            pick(progress),
            pick(progress * near),
            pick(x[:, :, 13]),
            pick(arm[:, :, 4] * near),
            pick(drawn * (1 - zone)),
            pick(active) * (z["count"][:, 0] == 1),
            inside * (z["count"][:, 1] == 1),
        ]
        return np.c_[context, *gather].astype("f")

    z["new"] = collect(route, buttons, actor, c)
    z["prior"] = collect(old, lag, peer, c)
    z["peer"] = collect(route, buttons, actor, swapped)
    z["arming"] = buttons[:, :, 3].any(1)
    # On branches where the last opposing player dies in the first
    # second, a round-ending unplanted kill leaves no time for a fresh
    # planting attempt. Only impose this when no current signal exists.
    last = (z["count"][:, 1 - TEAM] == 1) & EARLY[None]
    z["blocked"] = last & ~z["arming"][:, None]
    assert not np.any(z["blocked"][row, z["code"]] & (z["first"] == 1))
    return z


def fit(z, s):
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        tr, te = f[s + "_train"], f[s + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    states = z["state"]
    index = z["offset"]
    code = z["code"]
    marks = z["mark"]
    raw = z["new"]
    n = len(raw)
    options = ("new", "prior", "peer")
    bank = {k: np.full((use.sum(), 2, 29), np.nan, dtype="f") for k in options}
    actual = np.c_[states[np.arange(n), index[code]], marks[code]].astype("f")
    for j, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(z["series"][a]) & set(z["series"][b])
        base = normalize(z["plant_x"], a)
        mean = raw[a].mean(0)
        sd = raw[a].std(0).clip(0.08)
        x = ((raw - mean) / sd).clip(-5, 5)
        v = np.c_[base, x, actual]
        for i, (label, mask) in enumerate(((z["first"] == 1, a), (z["plant"], a & (z["first"] == 0)))):
            co = solve(v[mask], label[mask], np.ones(mask.sum()), 120)
            k = base.shape[1]
            w = k + x.shape[1]
            m = w + states.shape[2]
            eta = (base[b] @ co[:k] + co[-1])[:, None] + (states[b] @ co[w:m])[:, index] + marks @ co[m:-1]
            for opt in options:
                shift0 = ((z[opt][b] - mean) / sd).clip(-5, 5) @ co[k:w]
                bank[opt][b[use], i] = expit(eta + shift0[:, None])
        if j % 15 == 0:
            print(s, j, round(time.perf_counter() - start, 1), flush=True)
    assert all(np.isfinite(v).all() for v in bank.values())
    np.savez(path(s), r=z["r"][use], **bank)
    print(s, round(time.perf_counter() - start, 1), flush=True)


def alternatives(z, s, ix, q):
    # Keep each pause's probability of a unique event. Exchange time
    # conditionals within side and response, or shooter survival
    # conditionals within side and response and timing. All empirical
    # conditionals come from training histories in that same outer fold.
    with np.load(FILE) as f:
        tr, te = f[s + "_train"], f[s + "_test"]
        np.testing.assert_array_equal(ix, np.flatnonzero(te.any(0)))
    tally = np.stack([np.bincount(z["code"][a], minlength=29) for a in tr])
    prior = tally[te[:, ix].argmax(0)]
    age = q.copy()
    total = q[:, 1:15] + q[:, 15:]
    prior_early = (prior[:, 1:15] + 0.5) / (prior[:, 1:15] + prior[:, 15:] + 1.0)
    age[:, 1:15] = total * prior_early
    age[:, 15:] = total * (1 - prior_early)
    outcome = q.copy()
    for left in range(1, 29, 7):
        for j in [left, left + 2, left + 5]:
            settled = q[:, j] + q[:, j + 1]
            active = (prior[:, j] + 0.5) / (prior[:, j] + prior[:, j + 1] + 1.0)
            outcome[:, j] = settled * active
            outcome[:, j + 1] = settled * (1 - active)
    # A bookkeeping control deletes follow-on gun kills. Keep the
    # shooter's death as a separate potential casualty.
    j = np.arange(29)
    single = q @ np.eye(29)[np.where(OPEN, 1 + 7 * ((j - 1) // 7) + DEAD, 0)]
    first = q @ np.eye(29)[np.where(OPEN, 1 + 7 * ((j - 1) // 7), 0)]
    return dict(reverse=q[:, FLIP], prior_time=age, prior_survival=outcome, single=single, first=first)


def adjust_plant(v, p, base, rate=0.5):
    delta = (odds(p) - odds(base)).clip(-2, 2)
    updated = v * np.exp(rate * delta[:, None] * LINK[:, 1])
    return updated / updated.sum(1, keepdims=True)


def project(flow_source, desired):
    flow = flow_source @ LINK
    cond = flow_source[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
    return joint(flow, cond, desired @ WIN)


def combine(current, old):
    # Change the 15s resolution by the new gun law's marginal price.
    # Separately transfer the full plant logit change over North to
    # the desired winner. Reconcile that winner within feasible bounds.
    joint0 = shift(current["curve"], current["guard"], old["guard"])
    winner = adjust_plant(current["safety"], current["guard"] @ LINK[:, 1], current["north"] @ LINK[:, 1], 1)
    return project(joint0, winner)


def revise(branch, q, candidates, block):
    # Preserve the inferred chance of preplant play at +5 conditional
    # on no earlier plant. The original continuation may be zero on
    # wiped branches. Keep that zero when changing both plant hazards.
    early = branch[:, :, 6:8].sum(2).astype(float)
    play = branch[:, :, :6].sum(2)
    later = branch[:, :, 2:4].sum(2)
    resume = play / (1 - early).clip(min=1e-8)
    resumed = later / play.clip(min=1e-12)
    assert resume.max() < 1.001
    resume = resume.clip(0, 1)

    def forecast(a, b):
        return (q * (a + (1 - a) * resume * b)).sum(1)

    fresh = candidates["new"]
    a = fresh[:, 0]
    b = fresh[:, 1]
    pred = dict(
        launch=forecast(a, b),
        blocked=forecast(a * (~block), b),
        front=forecast(a, resumed),
        back=forecast(early, b),
        cutoff=forecast(early * (~block), resumed),
    )
    for k in ("prior", "peer"):
        pred[k] = forecast(candidates[k][:, 0], candidates[k][:, 1])
    return pred


def run(z, s, rows):
    with np.load(OUT / f"tarnmass-{s}-local.npz") as f:
        r = f["r"]
        named = {
            k: normalize_p(f[k]) for k in ("nav", "team", "nav_half", "nav_new", "air_half", "focus_half", "team_half")
        }
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(r, z["r"][ix])
    target = z["truth"][ix] @ TO15
    q = named["nav_half"]
    named.update(alternatives(z, s, ix, q))
    bank = load(s, r)
    frame = development()[0].iloc[r].reset_index(drop=True)
    with np.load(path(s)) as f:
        np.testing.assert_array_equal(f["r"], r)
        candidate = revise(bank["branch"], q, dict(f), z["blocked"][ix])
    wiped = normalize_p(integrate(q, bank["wipe"])) @ TO15
    free = normalize_p(integrate(q, bank["refit"])) @ TO15
    full = r >= 0
    for policy in ("clock", "review"):
        values = {k: price(bank, v, policy) for k, v in named.items()}
        previous = values["team"]
        current = values["nav_half"]
        pred = {k: v["curve"] for k, v in values.items()}
        with np.load(OUT / f"tarnearly-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_allclose(pred["team"], f["curve"], atol=1e-7)
        ref = bank[policy]
        base = current["curve"]
        safety = current["safety"]
        guard = current["guard"]
        loose = current["loose"]
        before = current["north"] @ LINK[:, 1]
        estimated = guard @ LINK[:, 1]
        pred["off"] = adjust_plant(ref, estimated, before)
        pred["count"] = adjust_plant(shift(ref, wiped, loose, 0.5), wiped @ LINK[:, 1], before)
        pred["refit"] = adjust_plant(shift(ref, guard, free, 0.5), estimated, before)
        pred["safety"] = safety
        pred["step2"] = ref
        pred["widen"] = adjust_plant(safety, estimated, before, 1)
        pred["pass"] = shift(base, guard, previous["guard"])
        for key in (
            "nav_half",
            "nav",
            "nav_new",
            "prior_time",
            "prior_survival",
            "reverse",
            "air_half",
            "team_half",
            "team",
        ):
            pred["tie_" + key] = combine(values[key], previous)
        tied = pred["tie_nav_half"]
        pred["level"] = project(pred["pass"], base)
        for name, p in candidate.items():
            pred[name] = adjust_plant(base, p, estimated)
            pred["tie_" + name] = adjust_plant(tied, p, estimated)
            if name == "launch":
                pred["hard"] = adjust_plant(tied, p, estimated, 1)
                pred["strong"] = project(tied, adjust_plant(tied, p, estimated, 1))
        output = [
            "team",
            "nav",
            "nav_half",
            "nav_new",
            "tie_nav_half",
            "tie_nav",
            "tie_nav_new",
            "tie_launch",
            "tie_blocked",
            "hard",
            "strong",
            "level",
            "launch",
        ]
        np.savez(OUT / f"umberflow-{s}-{policy}-local.npz", r=r, **{k: pred[k] for k in output})
        scores = {k: loss(v, target) for k, v in pred.items()}
        tests = [("team", k) for k in pred if k != "team"]
        tests.extend([("nav_half", k) for k in ("tie_nav_half", "pass", "level", "widen", "launch", "hard", "strong")])
        tests.extend(
            [
                (k, "nav_half")
                for k in (
                    "step2",
                    "prior_time",
                    "prior_survival",
                    "reverse",
                    "single",
                    "first",
                    "count",
                    "off",
                    "refit",
                    "safety",
                    "air_half",
                    "focus_half",
                    "nav",
                    "nav_new",
                    "team_half",
                )
            ]
        )
        tests.extend(
            [
                (k, "tie_nav_half")
                for k in (
                    "tie_team",
                    "tie_prior_time",
                    "tie_prior_survival",
                    "tie_reverse",
                    "tie_air_half",
                    "tie_team_half",
                    "tie_nav",
                    "tie_nav_new",
                )
            ]
        )
        tests.extend([("tie_nav_half", "tie_" + k) for k in candidate])
        tests.extend([("tie_" + k, "tie_launch") for k in ("peer", "prior")])
        compare(rows, s, policy, "all", frame, scores, tests, full)
        smaller = [("team", k) for k in ("nav_half", "tie_nav_half", "tie_launch", "level", "strong")]
        for tag, sel in dict(
            short=z["small"][ix],
            large=~z["small"][ix],
            idle=~z["busy"][ix],
            armed=z["arming"][ix],
            urgency=z["clock"][ix] <= 20,
        ).items():
            compare(rows, s, policy, tag, frame, scores, smaller, sel)
    print(s, flush=True)


def report():
    z = context()
    rows = []
    for s in SPLITS:
        run(z, s, rows)
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "umberflow.csv", index=False, float_format="%.10f")
    print(
        output.query(
            "scope=='all' and ref=='team' and model=='tie_nav_half' and task in ['win','resolution']"
        ).to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split or not args.score:
        z = context()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    report()


if __name__ == "__main__":
    main()
