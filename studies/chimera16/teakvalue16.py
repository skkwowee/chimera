"""Teakvalue. Does an impending smoke-crossing duel change T round value?

Fixed before scoring. Primary is Sumacblend Average versus Current on
strict development pauses with at least one qualifying teakcue16 pair.
Each such clock is scored once, regardless of how many pairs it has.
Unchanged clocks remain in the all-pause score. Secondary comparisons
include first eligible per round, weights balanced over series then
round then pause, map/team refits and the extra development subset.

Each eligible pair has precisely one geometrically crossing smoke and
at least one unflashed direction within nominal view across a statically
clear line. Fade and Build are held forecasts of any gun HP exchange
between the pair in the next three seconds. Fade adds a ramp for smoke
age 15..18s. Multiply Fade minus Build by tanh((CT error - T error)/30)
using current 3D view errors in degrees from eye to estimated torso.
Average this product within each eligible clock. Add 0.10 times the
average times 4p(1-p) to p and clip within the original feasible bounds.
The .10 conversion is a fixed assumption, with no fitting on round wins.
Earlier uses poses one second ago but the same current pair. Wrong uses
the age of a different smoke in the same pause when available, zero ramp
otherwise. Invert reverses the advantage sign.

These are spectator estimates. Actual perception, smoke density, player
intent, and the causal impact on winning are unknown. No future exposure
or fight filters. Series bootstrap intervals condition on predictions,
exclude refit uncertainty and overlap other development experiments.
Positive gains indicate lower Brier. No independent confirmation.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from competition16 import degrees
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from sumacbuy16 import evaluate
from teakcue16 import design, predict, read


def check(z):
    """Align the cached strict panel and every refit with the win panel."""
    with np.load(OUT / "islegrid-local.npz") as a, np.load(OUT / "oakgrid-local.npz") as b:
        for name in ["r"] + [s + suffix for s in SPLITS for suffix in ("_train", "_test")]:
            np.testing.assert_array_equal(a[name], b[name])
        r = a["r"]
    np.testing.assert_array_equal(r[z["k"]], z["r"])
    d, h = development()[:2]
    with np.load(OUT / "teakcue-local.npz") as f:
        for key in ("r", "i", "j", "k", "age"):
            np.testing.assert_array_equal(z[key], f[key])
        np.testing.assert_array_equal(h[z["r"], -1], f["x"])
        strict = {k: f[k] for k in ("fade", "build", "wrong")}

    def advantage(x):
        err = degrees(x)
        a = np.arange(len(err))
        i, j = z["i"], z["j"]
        assert ((x[a, i, 5] > 0) & (x[a, j, 5] > 0)).all()
        return np.tanh((err[a, j, i] - err[a, i, j]) / 30.0)

    return r, d.iloc[r].reset_index(drop=True), strict, advantage(z["pose"]), advantage(h[z["r"], -3])


def report(rows, frame, s, policy, scope, bank, choose, counts, cohort):
    take = frame.iloc[choose]
    w = weights(take) if policy == "review" else np.ones(len(take))
    b = {k: v[choose] for k, v in bank.items()}
    tests = [("average", "current")]
    if scope == "affected":
        for name in ("earlier", "wrong", "invert"):
            tests += [("average", name), (name, "current")]
    before = len(rows)
    evaluate(rows, s, policy, scope, take, take.win.to_numpy(), b, tests, w)
    for entry in rows[before:]:
        shift = b[entry["model"]] - b[entry["ref"]]
        entry.update(
            pairs=counts[choose].sum(),
            eligible=(counts[choose] > 0).sum(),
            held_clocks=cohort,
            mean_abs=np.average(abs(shift), weights=w),
            largest_abs=np.abs(shift).max(),
        )


def main():
    z = read()
    r, frame, strict, now, earlier = check(z)
    matrices = {k: v for k, v in design(z).items() if k in strict}
    rows = []
    for s in SPLITS:
        tr, te = z["flags"][s]
        for fit, hold in zip(tr, te, strict=True):
            assert not np.intersect1d(frame.series[fit], frame.series[hold]).size
        held = te.any(0)
        test, bank, _ = predict(z, s, matrices)
        np.testing.assert_array_equal(test, held[z["k"]])
        if s == "strict":
            assert test.all()
            for key in strict:
                np.testing.assert_allclose(bank[key], strict[key], rtol=1.0e-7, atol=1.0e-9)
            bank = strict
        affected = z["k"][test]
        counts = np.bincount(affected, minlength=len(r))[held]

        def mean(v, affected=affected, held=held, counts=counts):
            return np.bincount(affected, weights=v, minlength=len(r))[held] / counts.clip(1)

        change = bank["fade"][test] - bank["build"][test]
        placebo = bank["wrong"][test] - bank["build"][test]
        delta = mean(now[test] * change)
        offsets = dict(
            current=delta, earlier=mean(earlier[test] * change), wrong=mean(now[test] * placebo), invert=-delta
        )
        view = frame.iloc[held].reset_index(drop=True)
        active = counts > 0
        group = view.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        idx = np.flatnonzero(active)
        order = idx[np.lexsort((view.seconds.to_numpy()[idx], group[idx]))]
        first = np.zeros(len(view), bool)
        first[order[np.unique(group[order], return_index=True)[1]]] = True
        assert first.sum() == np.unique(group[active]).size
        for policy in ("clock", "review"):
            p = load(f"sumacblend-{s}-{policy}", r[held], "average")[0]
            flow = load(f"yarnflow-{s}-{policy}", r[held], "relay_none")[0] @ LINK
            prices = dict(average=p)
            for name, a in offsets.items():
                clip = np.clip(p + 0.10 * 4 * p * (1 - p) * a, flow[:, 3], 1 - flow[:, 2])
                prices[name] = np.where(active, clip, p)
                assert np.isfinite(prices[name]).all()
            masks = dict(affected=active, first=first, all=np.ones(len(view), bool))
            for scope, choose in masks.items():
                report(rows, view, s, policy, scope, prices, choose, counts, len(view))
    pd.DataFrame(rows).to_csv(OUT / "teakvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
