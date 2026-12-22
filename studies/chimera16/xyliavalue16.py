"""Xylia. Can a held angle distinguish lasting from fleeting pressure?

Fixed primary before fitting. First qualifying fresh injury per round,
strict Brier of Hold versus Willowfin Half. All episodes also reported.
Use the same impact clock and legal outer training rows as Willowfin.
A previous development diagnostic motivated this early-pressure test.
No reserve use. No calibration fit on held data. Intervals resample
series with fixed forecasts and exclude selection and fitting effects.

Each ordered threat requires opposing survivors and a possible line
with estimated field of view, flash and smoke attenuation as in Salal.
Weight by aim and range; attenuate low ammo or reload. Link the same
pair at -32, -16 and impact by geometric mean. Pool over victims after
discounting whether the victim or a teammate has a counter angle.
Track the victim, shooter and pressure elsewhere separately. Give
first contacts their own interactions. First flags every impact on the
earliest eligible tick, using only absence of prior injuries in this
sample. For the First score break exact ties by eligible row order.
These spectator estimates do not establish perception or causality.

Fit a single Newton update to each original trained logistic head,
direct and conditional on +128 casualty counts. Adjust all old
coefficients under the original ridge penalty, plus a stronger penalty
on new columns. Integrate over held Viburnumstart count probabilities
then average direct and integrated forecasts equally. Instant repeats
the impact state at all three times. Wrong rotates the source slot in
both earlier samples within today's live team. Delay freezes the latest
line at -8 ticks. Pooled drops first interactions. Phase keeps just
early context interactions without angles. Gate is a fixed control
using frozen Objective on the first tick only. Training, priors, and
held casualty probabilities use matched exclusions. Clean removes all
training demos sharing players; teams and maps are overlapping panels.

Secondary fixed after observing Hold. Where all ten players were alive
eight ticks before impact, Shrink moves Half 15 percent toward the shared
roster prior evaluated at that earlier time, using the same fold-specific
regular-clock coefficients. After uses the same blend weight and gate
but takes the current roster prior. Neither estimates a counterfactual
result without the wound. Also decompose the score by whether the victim
died on that tick. All current and past telemetry stops at impact.
"""

import numpy as np
import pandas as pd
from inletrole16 import common
from scipy.special import expit
from willowfinvalue16 import (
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


def threats(z):
    t = z["t"]
    live = t["live"]
    n = len(live)
    row = np.arange(n)
    slots = np.arange(10)
    opp = slots[:, None] // 5 != slots // 5
    valid = live[:, :, None] & live[:, None, :] & opp
    p = t["pos"][:, :, :4]
    g = t["geom"][:, :4]
    loaded = (p[:, :, :, 8] > 0) & (p[:, :, :, 9] == 0)
    ready = (0.25 + 0.75 * loaded.transpose(0, 2, 1))[:, :, :, None]
    danger = ready * valid[:, None] * (0.15 * g[..., 3] + 0.20 * g[..., 7] + 0.65 * g[..., 6])
    current = danger[:, 3]
    shifted = danger[row[:, None, None], np.arange(2)[None, :, None], z["peer"][:, None, :]]
    assert shifted.shape == (n, 2, 10, 10)
    hold = np.cbrt(current * danger[:, 0] * danger[:, 1])
    wrong = np.cbrt(current * shifted[:, 0] * shifted[:, 1])
    delay = np.cbrt(danger[:, 2] * danger[:, 0] * danger[:, 1])
    clock = t["clock"]
    ix = first(z["r"], clock, -row)
    earliest = np.full(len(z["d"]), np.inf)
    earliest[z["r"][ix]] = clock[ix]
    early = clock == earliest[z["r"]]
    assert early[ix].all()
    z["early"] = early
    z["first"] = ix
    previous = t["pos"][row[:, None], t["order"], 2].astype(float)
    z["intact"] = (previous[:, :, 5] > 0).all(1)
    arena = pd.get_dummies(z["d"]["map"]).to_numpy(float)[z["r"]]
    raw, dim = common(previous, z["clock"] - 0.125, np.zeros((n, 2, 10)), np.zeros((n, 10), bool), arena)
    z["previous"] = raw[:, :dim]
    assert z["previous"].shape == z["exact"].shape
    # Only impact survivors count. A focal victim who died at impact
    # can no longer receive pressure; their allies still can.
    victim = t["hero"]
    shooter = t["threat"]
    tag = ~t["roles"][:, :, :2].any(2)

    def side(x):
        views = x.reshape(n, 2, 5)
        return views[:, 1].sum(1) - views[:, 0].sum(1)

    def reduce(q):
        # For i targeting j, sort j's team by counter pressure on i.
        reply = q.transpose(0, 2, 1)
        strongest = q.max(1)
        alt = np.partition(q, -2, axis=1)[:, -2]
        other = np.where(q == strongest[:, None, :], alt[:, None, :], strongest[:, None, :]).transpose(0, 2, 1)
        exposed = q * (1 - reply)
        unsupported = exposed * (1 - other)
        peak = q.max(1)
        multi = q.sum(1) - peak
        weak = unsupported.max(1)
        escape = exposed.max(1) - weak
        focal = np.c_[
            q[row, shooter, victim],
            q[row, victim, shooter],
            peak[row, victim],
            peak[row, shooter],
            weak[row, victim],
            weak[row, shooter],
        ]
        pooled = np.c_[side(peak), side(multi), side(weak), side(escape), side(tag * peak), side(tag * weak)]
        return np.c_[pooled, focal]

    # Phase effects: early side and economy gap, urgency, lost player,
    # health margin and pressure of the remaining live force.
    phase = (
        np.c_[
            np.ones(n),
            z["side"],
            z["fatal"],
            t["context"][:, 2],
            side(p[:, :, -1, 5] * live) / 100,
            side(p[:, :, -1, 7] * live) / 5000,
            np.exp(-(115 - z["clock"]).clip(0) / 20),
        ]
        * early[:, None]
    )
    blocks = dict(phase=phase)
    for name, q in dict(hold=hold, wrong=wrong, instant=current, delay=delay).items():
        v = reduce(q)
        blocks[name] = np.c_[phase, v, v * early[:, None]]
        if name == "hold":
            blocks["pooled"] = np.c_[phase, v]
    return blocks


def branch(x, pre, y, obs, a, b, extras, law, grid):
    # obs lives only on training rows. All held conditional prices use
    # hypothetical counts. No held labels or forecasts enter fit().
    u = np.c_[x[a], obs]
    beta = fit(u, y[a], 300, pre[a])
    probability = expit(pre[a] + u @ beta)
    weight = probability * (1 - probability)
    weighted = u.T * weight
    penalty = np.ones(len(beta)) * 300.0
    penalty[0] = 0.0
    old = weighted @ u + np.diag(penalty)
    gradient = u.T @ (y[a] - probability) - penalty * beta
    assert np.abs(gradient).max() < 1.0e-4

    def price(coef, addition):
        width = x.shape[1]
        logit = pre[b] + x[b] @ coef[:width] + addition
        if not obs.shape[1]:
            return expit(logit)
        held = expit(logit[:, None] + grid @ coef[width:])
        return (held * law[b]).sum(1)

    output = {"unchanged": price(beta, 0.0)}
    for k, v in extras.items():
        new = v[a]
        cross = weighted @ new
        projection = np.linalg.solve(old, cross)
        h = (new.T * weight) @ new - cross.T @ projection + np.eye(new.shape[1]) * 900.0
        step = np.linalg.solve(h, new.T @ (y[a] - probability))
        output[k] = price(beta - projection @ step, v[b] @ step)
    return output


def panel(z, blocks, s):
    d, r, t, n, y = z["d"], z["r"], z["t"], len(z["r"]), z["y"]
    with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["e"], t["e"])
        output = {k: f[k] for k in ("objective", "half", "pure", "roster")}
    for k in (*blocks, "action", "conditional", "shrink", "after"):
        output[k] = np.full(n, np.nan)
    output["gate"] = np.where(z["early"], output["objective"], output["half"])
    law = load(t, s, "joint")[0] @ np.eye(36)[(LEFT + 6 * RIGHT).astype(int)]
    checks = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    touched = np.zeros(n)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            codes = z["codes"]
            tr = tr & (z["overlap"][np.unique(codes[te])].max(0)[codes] == 0)
        a = tr[r]
        b = te[r]
        np.testing.assert_array_equal(a, checks[0][j])
        np.testing.assert_array_equal(b, checks[1][j])
        touched[b] += 1
        both = dict(z, exact=np.vstack([z["exact"], z["previous"]]), side=np.tile(z["side"], 2))
        pre, previous = np.split(offset(both, tr, False), 2)
        for key, p in (("shrink", previous), ("after", pre)):
            anchor = output["half"][b]
            output[key][b] = anchor + 0.15 * z["intact"][b] * (expit(p[b]) - anchor)
        x = intercept(design(z["source"]["objective"], a))
        extras = {k: design(v, a) for k, v in blocks.items()}
        deaths = z["loss"][a]
        ex = counts(z["count"][a], deaths[:, :5].sum(1), deaths[:, 5:].sum(1))
        grid = count_grid(z["count"][b])
        direct = branch(x, pre, y, ex[:, :0], a, b, extras, law, grid)
        predicted = branch(x, pre, y, ex, a, b, extras, law, grid)
        np.testing.assert_allclose(direct["unchanged"], output["objective"][b], atol=1.0e-8)
        np.testing.assert_allclose(predicted["unchanged"], output["pure"][b], atol=1.0e-7)
        for k in blocks:
            output[k][b] = 0.5 * (direct[k] + predicted[k])
        output["action"][b] = direct["hold"]
        output["conditional"][b] = predicted["hold"]
    np.testing.assert_array_equal(touched, np.ones(n))
    np.savez(OUT / f"xyliavalue-{s}-local.npz", r=r, e=t["e"], first=z["early"], **output)
    return output


def main():
    z = setup()
    blocks = threats(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    rows = []
    n = len(frame)
    scopes = dict(
        first=z["first"],
        all=np.arange(n),
        later=np.flatnonzero(~z["early"]),
        intact=np.flatnonzero(z["intact"]),
        intact_fatal=np.flatnonzero(z["intact"] & z["fatal"]),
        intact_live=np.flatnonzero(z["intact"] & ~z["fatal"]),
    )
    print("first tick", z["early"].sum(), "first ids", len(z["first"]), flush=True)
    for s in ("strict", "clean", "teams", "maps"):
        scores = panel(z, blocks, s)
        for name, ix in scopes.items():
            tests = [(k, "hold") for k in ("half", "objective", "phase", "pooled", "instant", "wrong", "delay", "gate")]
            tests += [("half", "gate"), ("half", "phase"), ("objective", "action"), ("pure", "conditional")]
            if name.startswith("intact"):
                tests = []
            tests += [("half", "shrink"), ("after", "shrink"), ("half", "after")]
            evaluate(
                rows,
                s,
                "impact",
                name,
                frame.iloc[ix].reset_index(drop=True),
                z["y"][ix],
                {k: v[ix] for k, v in scores.items()},
                tests,
                np.ones(len(ix)),
            )
            for rec in rows[-len(tests) :]:
                if name == "first" or (rec["ref"] == "half" and rec["model"] in ("hold", "shrink")):
                    print(
                        s,
                        name,
                        rec["ref"],
                        rec["model"],
                        *(round(rec[k], 8) for k in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "xyliavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
