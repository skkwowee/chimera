"""Monazite. Do changed casualty identities change round value beyond counts?

Primary at impact, strict development injured-side win Brier of Full vs
Count. Refit Bayberry as published and retain its exact conditional prices
on all feasible two-second casualty sets, including its C4 recovery rule.
Count changes the two casualty totals' joint distribution to Bastnasite
Learn but retains Viburnumstart's conditional law of membership given
those counts. Full replaces the entire 1024-set law. All forecasts at
the original qualifying injury, before observing any follow-up outcomes.

Rotate permutes the new death sets among living teammates at fixed counts.
DeltaRotate instead rotates only the conditional change vs Count, a signed
control, clipped if needed. Independent drops the link between a T dying
and remaining alive after recovery in the 21-way collector law. Report it
for cases of unheld C4 with known prior release. Actual collector, death
and round labels enter only legal training, scoring or verification. At
tied first impacts keep Bayberry's half blend; First_all takes one per
round by row order, First takes the earliest qualifying active pair per
round. The multiple subgroup requires two or more active unordered pairs.
Spectator, not agent, information. Fixed-prediction series intervals ignore
retraining and development selection. Team/map panels overlap.
"""

import time
from unittest.mock import patch

import bayberryvalue16 as bay
import numpy as np
import pandas as pd
from allanitenet16 import SETS, align, lines
from allanitescore16 import boot, groups
from bastnasitebay16 import INDEX, MATRIX, OUT, SPLIT, path
from bastnasitenet16 import path as learned
from scipy.special import expit


def fit(z, s, data, role, trans, weight, ok, events, reward, geom):
    # Also extract the unlinked 21-state C4 value from the very same
    # conditional logits as Bay. Check against the independent archive.
    prices = np.zeros((len(weight), 1024))
    free = np.zeros((ok.sum(), 1024))
    rank = np.cumsum(ok) - 1
    original = bay.collapse

    def capture(z, sel, law, chain, still, heads, grid, forced, took, drawn, mask_prices=None):
        out = original(z, sel, law, chain, still, heads, grid, forced, took, drawn, mask_prices)
        assert ok[sel].all()
        i, k = np.nonzero(law)
        p, q, a, b, c = [expit(base[i, k, None] + effect[i]) for base, effect in heads]
        fixed = forced[i, k, None]
        p = np.where(fixed & ~drawn[i, None], 0, p)
        value = p * a + (1 - p) * np.where(fixed, took[i, k, None], q * b + (1 - q) * c)
        bare = (value * chain[i]).sum(1)
        free[rank[sel][i], k] = bare
        np.testing.assert_allclose(np.bincount(i, law[i, k] * bare, minlength=len(law)), out["independent"], atol=1e-7)
        return out

    with patch.object(bay, "collapse", capture):
        bank = bay.panel(z, s, data, role, trans, weight, ok, events, reward, geom, prices)
    with np.load(OUT / f"bayberryvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(z["t"]["e"], f["e"])
        for k in ["bay", "independent"]:
            np.testing.assert_allclose(bank[k], f[k], atol=1e-7)
    base = bank["objective"]
    prices = base[:, None] + weight[:, None] * (prices - base[:, None])
    free = base[ok, None] + weight[ok, None] * (free - base[ok, None])
    return bank, prices, free


def law(z, s):
    with np.load(OUT / f"monazitegun-{s}-local.npz") as f:
        np.testing.assert_array_equal(z["t"]["e"], f["e"])
        p = f["law"].astype(float)
    np.testing.assert_allclose(p.sum(1), 1, atol=3e-6)
    p /= p.sum(1)[:, None]
    assert np.min(p) >= 0
    with np.load(learned(s, "learn")) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        np.testing.assert_allclose(p @ MATRIX, f["count"], atol=3e-6)
        np.testing.assert_allclose(p @ SETS, f["death"], atol=3e-6)
    return p


def estimate(z, s, args):
    t = z["t"]
    ok = args[4]
    p = law(z, s)
    old = bay.load(t, s, "joint")[0]
    assert not ((p > 0) & (old == 0)).any()
    bank, price, ind = fit(z, s, *args)
    count = p @ MATRIX
    denom = old @ MATRIX
    ref = old * (count / denom.clip(1e-80))[:, INDEX]
    np.testing.assert_allclose(ref @ MATRIX, count, atol=1.0e-8)

    def mix(a, b):
        return np.einsum("ij,ij->i", a, b)

    np.testing.assert_allclose(mix(old, price), bank["bay"], atol=1e-7)
    with np.load(path(s)) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        np.testing.assert_allclose(mix(ref, price), mix(count, f["cost"]), atol=1.0e-7)
    full = mix(p, price)
    base = mix(ref, price)
    rotated = np.empty(len(full))
    change = np.empty(len(full))
    # Rotate each set by a permutation of the live slots within both teams.
    for i in range(0, len(full), 512):
        m = slice(i, i + 512)
        code = (2 ** z["peer"][m]) @ SETS.T.astype(np.int64)
        np.testing.assert_array_equal(INDEX[code], np.broadcast_to(INDEX, code.shape))
        wrong = np.take_along_axis(price[m], code, axis=1)
        rotated[m] = mix(p[m], wrong)
        change[m] = base[m] + mix(p[m] - ref[m], wrong)
    ablate = full.copy()
    ablate[ok] = mix(p[ok], ind)
    independent = base.copy()
    independent[ok] = mix(ref[ok], ind)
    return dict(
        bay=bank["bay"],
        count=base,
        full=full,
        rotate=rotated,
        delta_rotate=change.clip(0, 1),
        independent_full=ablate,
        independent_count=independent,
    ), abs(p - ref).sum(1) / 2


def main():
    z = bay.setup()
    with np.load(bay.BANK) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["e"], z["t"]["e"])
    ok = b["active"] & ~b["held"]
    age, loc, _, _ = bay.features(z)
    events, reward = bay.recovery(z, b, ok)
    r = z["r"]
    t = z["t"]
    clk = t["clock"]
    first = np.full(len(z["d"]), np.inf)
    np.minimum.at(first, r, clk)
    weight = np.where(clk > first[r], 1.0, 0.5)
    np.testing.assert_array_equal(MATRIX.argmax(1), INDEX)
    args = (bay.inputs(z), *bay.roles(z), weight, ok, events, reward, np.c_[age, loc])
    z["mask"] = lines(align(t), "active").astype(bool)
    scope = groups(z)
    scope.update(free=np.flatnonzero(ok), held=np.flatnonzero(b["held"]), later=np.flatnonzero(weight == 1))
    stats = {k: boot(z, i) for k, i in scope.items()}
    rows = []
    for s in SPLIT:
        start = time.monotonic()
        pred, tv = estimate(z, s, args)
        y = z["y"]
        for name, i in scope.items():
            tests = [("count", "full"), ("bay", "count"), ("bay", "full"), ("rotate", "full"), ("delta_rotate", "full")]
            if name == "free":
                tests.extend([("independent_full", "full"), ("independent_count", "independent_full")])
            for ref, key in tests:
                if s != "strict" and name not in ("all", "first", "first_all", "free", "multiple", "later"):
                    continue
                a = pred[ref][i]
                p = pred[key][i]
                error = (p - y[i]) ** 2
                delta = (a - y[i]) ** 2 - error
                bucket = np.minimum((p * 10).astype(int), 9)
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=len(i),
                        rounds=np.unique(r[i]).size,
                        brier=error.mean(),
                        baseline=((a - y[i]) ** 2).mean(),
                        mean=p.mean(),
                        observed=y[i].mean(),
                        ece=abs(np.bincount(bucket, weights=p - y[i])).sum() / len(i),
                        tv=tv[i].mean(),
                        mean_abs=abs(p - a).mean(),
                        over_one=(abs(p - a) > 0.01).sum(),
                        **stats[name](delta),
                    )
                )
        print(s, time.monotonic() - start, rows[-len(scope) * 5 - 2] if s == "strict" else "", flush=True)
        if s == "strict":
            for key in ["all", "free"]:
                q = scope[key]
                k = q[np.argmax(abs(pred["full"][q] - pred["count"][q]))]
                print(
                    key,
                    k,
                    z["d"].iloc[r[k]][["series", "demo", "round"]],
                    clk[k],
                    t["i"][k],
                    t["j"][k],
                    t["dt"][k],
                    y[k],
                    {j: round(float(x[k]), 5) for j, x in pred.items()},
                    flush=True,
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "monazitevalue.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and model=='full' and ref=='count'").to_string(index=False))


if __name__ == "__main__":
    main()
