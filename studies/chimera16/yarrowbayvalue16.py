"""Yarrowbay. Price injury forecasts via imminent objective states.

Fixed primary before scoring. Compare Half with Branch, the equal blend
of Objective and a 15-second transition forecast, on strict development
impacts. The transition forecast integrates conditional plant, end with
no plant yet, or still playing preplant, then injured-side win for each.
Integrate over frozen held probabilities of the next 128 ticks' casualty
counts. The casualty grid is evaluated in full. In particular, an end
before 128 ticks does not filter the sample. The two horizons overlap
and are not a causal sequence. All scoring uses information through the
impact. Future plant, end, deaths and round outcomes are labels only.

Pressure adds overlapping presence and relative access for both sites
to the matched direct fit. Count adds this geometry to Half's conditional
count pricing. Both average their new fit with Objective. Marginal uses
the same branch architecture without casualty scenarios. Plant and End
report marginal event Brier with and without scenarios. End excludes
rounds that plant in the interval. Distance to site is a radar route
proxy, not an intention or proof of sight. A dropped C4 has no location
estimate here. No in-fold training on external predicted probabilities.

Repeated events per round, paired intervals resampling series, no
retraining in intervals. Clean further excludes shared player demos.
Held teams and maps are overlapping development transfer diagnostics.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from ulmusvalue16 import objective
from willowfinvalue16 import (
    CACHE,
    LEFT,
    OUT,
    RIGHT,
    count_grid,
    counts,
    design,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    load,
    offset,
    setup,
    splits,
)


def inputs(z):
    t, r = z["t"], z["r"]
    ix = np.arange(len(r))[:, None]
    live = t["live"][ix, t["order"]]
    with np.load(CACHE) as f:
        fields = f["fields"]
    base, where = objective(live, z["dist"], z["clock"], fields)
    side = z["side"]
    gap = z["dist"]
    hand = fields[:, :, 0] & live
    held = hand.any(1)
    reach = np.exp(-gap / 600) * live[:, None]
    hp = t["pos"][ix, t["order"], 3, 5] / 100
    own = (reach[:, :, :5] * hp[:, None, :5]).sum(2)
    guard = (reach[:, :, 5:] * hp[:, None, 5:]).sum(2)
    approach = (reach * hand[:, None]).sum(2)
    front = own - guard
    both = np.minimum(own, guard)
    # Symmetric features invariant to swapping site labels.
    overlap = np.c_[
        own.min(1),
        guard.min(1),
        both.max(1),
        both.sum(1),
        front.max(1),
        front.min(1),
        (front * approach).sum(1),
        (approach * both).sum(1),
        (approach * guard).max(1),
        ((own > 0.25) & (guard < 0.1)).any(1),
        ((own < 0.1) & (guard > 0.25)).any(1),
    ]
    left = (115 - z["clock"]).clip(0)
    travel = (gap * hand[:, None]).sum(2).min(1)
    pace = np.c_[
        left < 15,
        (15 - left).clip(0),
        np.exp(-left / 10),
        held * expit((15 - 3.2 - travel / 210) / 2),
        held * expit((np.minimum(15, left) - 3.2 - travel / 210) / 2),
    ]
    pressure = np.c_[z["source"]["objective"], np.c_[overlap, pace] * side[:, None]]
    order = t["order"]
    hp_team = (hp * live).reshape(len(r), 2, 5).sum(2)
    size = live.reshape(len(r), 2, 5).sum(2)
    active = t["signal"][:, :, 2:4, :4].max(2)
    cues = (active[ix, order] * live[:, :, None]).reshape(len(r), 2, 5, 4).sum(2).reshape(len(r), -1)
    state = np.c_[base, where, overlap, pace, hp_team, size, size == 1, cues, side, z["clock"], z["fatal"]]
    with np.load(OUT / "refugegrid-local.npz") as f:
        e = t["e"]
        np.testing.assert_array_equal(t["clock"], f["tick"][e])
        np.testing.assert_array_equal(t["r"], f["r"][e])
        lag = f["plant"][e] - t["clock"]
        assert np.all(lag > 0)
        plant = lag <= 15 * 64
        end = (f["remaining"][e] <= 15 * 64) & ~plant
    return pressure, state, plant, end


def panel(z, s, pressure, state, plant, end):
    d, r, t, y = z["d"], z["r"], z["t"], z["y"]
    n = len(y)
    with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        pred = {k: f[k] for k in ["objective", "half"]}
    for name in ["pressure", "count", "marginal", "branch", "plant0", "plant", "end0", "end"]:
        pred[name] = np.full(n, np.nan)
    law = load(t, s, "joint")[0] @ np.eye(36)[(LEFT + 6 * RIGHT).astype(int)]
    np.testing.assert_allclose(law.sum(1), 1)
    loss = z["loss"]
    terms = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    hits = np.zeros(n)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r], te[r]
        np.testing.assert_array_equal(u, a[j])
        np.testing.assert_array_equal(v, b[j])
        hits[v] += 1
        prior = offset(z, tr, False)
        x = intercept(design(pressure, u))
        g = intercept(design(state, u))
        grid = count_grid(z["count"][v])
        allrows = np.ones(n, bool)
        for conditional in [False, True]:

            def head(label, mask, win, u=u, v=v, x=x, g=g, prior=prior, grid=grid, conditional=conditional):
                w = u & mask
                # For transitions, T and CT attrition must have consistent
                # signs across which side happened to receive this hit.
                matrix = x if win else g
                shift = prior if win else np.zeros(n)
                train_x = matrix[w]
                if conditional:
                    obs = terms[w]
                    if not win:
                        obs = np.c_[obs[:, :6] * z["side"][w, None], obs[:, 6:]]
                    train_x = np.c_[train_x, obs]
                beta = fit(train_x, label[w].astype(float), 300, shift[w])
                m = matrix.shape[1]
                score = (shift[v] + matrix[v] @ beta[:m])[:, None]
                if conditional:
                    tail = beta[m:]
                    if win:
                        score = score + grid @ tail
                    else:
                        score = score + (grid[:, :, :6] @ tail[:6]) * z["side"][v, None] + grid[:, :, 6:] @ tail[6:]
                return expit(score)

            def integrate(q, v=v):
                return (law[v] * q).sum(1)

            suffix = "" if conditional else "0"
            direct = head(y, allrows, True)
            p = head(plant, allrows, False)
            q = (1 - p) * head(end, ~plant, False)
            pred["plant" + suffix][v] = integrate(p)
            pred["end" + suffix][v] = integrate(q)
            path = p * head(y, plant, True) + q * head(y, end, True) + (1 - p - q) * head(y, ~(plant | end), True)
            pred["count" if conditional else "pressure"][v] = 0.5 * (pred["objective"][v] + integrate(direct))
            pred["branch" if conditional else "marginal"][v] = 0.5 * (pred["objective"][v] + integrate(path))
    np.testing.assert_array_equal(hits, 1)
    assert all(np.all((p >= 0) & (p <= 1)) for p in pred.values())
    return pred


def main():
    z = setup()
    data = inputs(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    k = np.arange(len(frame))
    scopes = dict(all=k, first=first(z["r"], z["t"]["clock"], -k), late=k[z["clock"] >= 90])
    rows = []
    for s in ["strict", "clean", "teams", "maps"]:
        bank = panel(z, s, *data)
        np.savez(OUT / f"yarrowbayvalue-{s}-local.npz", r=z["r"], e=z["t"]["e"], **bank)
        for key, idx in scopes.items():
            for task, target, tests in [
                (
                    "impact",
                    z["y"],
                    [
                        ("half", "branch"),
                        ("count", "branch"),
                        ("marginal", "branch"),
                        ("half", "count"),
                        ("objective", "pressure"),
                    ],
                ),
                ("plant15", data[2], [("plant0", "plant")]),
                ("end15", data[3], [("end0", "end")]),
            ]:
                evaluate(
                    rows,
                    s,
                    "impact",
                    key,
                    frame.iloc[idx].reset_index(drop=True),
                    target[idx].astype(float),
                    {k: v[idx] for k, v in bank.items()},
                    tests,
                    np.ones(len(idx)),
                    task="win" if task == "impact" else task,
                )
                for row in rows[-len(tests) :]:
                    if key == "all" or row["ref"] == "half":
                        print(
                            s,
                            key,
                            row["ref"],
                            row["model"],
                            *(round(row[a], 7) for a in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                            flush=True,
                        )
    pd.DataFrame(rows).to_csv(OUT / "yarrowbayvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
