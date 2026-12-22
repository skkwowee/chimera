"""Viburnum. Who survives to protect or contest the C4?

Primary fixed before scoring. Injury +16, strict development refit, equal
weight blend of Ulmus Objective and prices of all 1024 loss sets compared
with Ulmus Half. Price is the injured-side win chance, fit on realized
losses through injury +128 only in each legal training fold. At inference
integrate over held Ulmus Graph individual death probabilities with an
independence approximation. Prices condition on current Objective, nonlinear
manpower changes and loss of resources, carrier, escort and CT kit access.
No held forecast is fitted on. Keep Objective on already ended rows. Clean
also removes training demos sharing any player and scores open clocks only.

Bit j means losing live slot j of Salal (injured team first). Unavailable
states containing a prior casualty have zero weight. A double wipe can get
mass. The private price array is conditional probability, not logits. These
are conditional predictions, not interventions. First takes one earliest
injury per round. High requires a carried C4 and projected carrier death
chance at least .25. Deadline means at most 25 seconds left on round clock.
Intervals resample whole series, holding predictions fixed. These overlapping
development panels omit selection and refitting uncertainty.

Secondary. Pure omits the blend. Count drops all player terms. Body adds HP
and gear only. Rotated cycles predicted risks within surviving teammates,
preserving the complete pair of team casualty count distributions. Misprice
rotates only the player-specific objective prices while leaving actual risks
and resources unchanged. Joint replaces the implied casualty-balance marginal
by the Graph's net head, preserving relative weights within each balance.
All but Pure use equal-weight blends with Objective. Estimated routes use
static geometry. Unknown ground positions stay unknown.

After the primary test, diagnose whether knowing the right assignment
matters for win odds. Oracle rows are retrospective only. Fix actual
casualty counts on BOTH sides; Ambiguous requires at least two possible
legal victim sets, Carrier_ambiguous requires that the carrier might
live or die. Compare undiluted prices under uniformly assigned victims
(Even), Graph risk weights conditional on observed counts (Risk), and
true loss identities (Actual). Oracle_drop scores the chance the current
carrier dies conditional on those counts, not a recorded C4 drop. The
separate Carrier_loss rows use only pre-forecast inputs for all current
carriers and compare against the mean same-team risk and rotated risk.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from cedarview16 import first
from gapfresh16 import rotate
from grovegrid16 import routes
from history16 import OUT
from inletrole16 import fit, intercept
from scipy.special import expit
from sumacbuy16 import evaluate
from tupelovalue16 import setup
from ulmusscore16 import PRIOR, clean, laws, read
from ulmusvalue16 import CACHE, inputs, offset

BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
LEFT = BITS[:, :5].sum(1)
RIGHT = BITS[:, 5:].sum(1)
NET = (5 + RIGHT - LEFT).astype(int)
NETMAT = np.eye(11)[NET]


def players(z):
    t = z["t"]
    n = len(z["r"])
    ix = np.arange(n)
    live = t["alive"][:, :, 2]
    row = ix[:, None]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["tick"], t["clock"] + 16)
        fields = f["fields"][row, t["order"]]
    carrier = fields[:, :, 0] & live
    kit = fields[:, :, 3] & live
    pos = t["pos"][:, :, 5].astype(float)
    path = routes(z["d"], z["r"], pos[:, None])[:, 0]
    selected = (path * carrier[:, :, None]).sum(1).argmin(1)
    route = path[ix, :, selected]
    near = np.exp(-route / 700) * live * carrier.any(1)[:, None]
    gap = (route * carrier).sum(1)
    clock = t["context"][:, 1] * 90 + 0.25
    urgent = expit((3.2 + gap / 220.0 + 7 - (115 - clock)) / 4.0)
    target = (pos[:, :, :3] * carrier[:, :, None]).sum(1)
    close = np.exp(-np.linalg.norm(pos[:, :, :3] - target[:, None], axis=2) / 550.0)
    escort = close * (~carrier) * live * (t["order"] < 5) * carrier.any(1)[:, None]
    isolated = 1.0 - escort.max(1)
    alive = live.reshape(n, 2, 5).sum(2)
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)

    def center(value):
        raw = live * value
        mean = raw.reshape(n, 2, 5).sum(2) / alive.clip(1)
        return (value - np.repeat(mean, 5, axis=1)) * live * sign

    # Loss features relative to a random same-team casualty at fixed count.
    terms = [
        3 * center(pos[:, :, 5] / 100),
        3 * center(pos[:, :, 7] / 5000),
        3 * center(carrier),
        4 * center(carrier * urgent[:, None]),
        3 * center(carrier * isolated[:, None]),
        3 * center(escort),
        3 * center(near),
        3 * center(kit),
        3 * center(kit * near),
    ]
    z["terms"] = np.stack(terms, 2)
    z["carrier"] = carrier
    z["risk"] = live
    z["peer"] = np.where(live, rotate(live), np.arange(10))
    assert np.all(np.sort(z["peer"], axis=1) == np.arange(10))
    z["loss"] = live & (t["dt"] <= 128)


def counts(count, left, right):
    a, b = count.T
    balance = right - left
    gap = b - a
    return np.stack(
        [
            4 * balance,
            2 * np.sign(balance),
            4 * balance / (1 + np.minimum(a, b)),
            gap * abs(balance),
            3 * (right / b.clip(1) - left / a.clip(1)),
            4 * ((right == b).astype(float) - (left == a)),
            2 * (left + right),
            3 * ((right > 0) & (left > 0)),
        ],
        axis=-1,
    )


def count_grid(n):
    # Evaluate only 36 pairs then gather columns for all loss masks.
    v = np.arange(36)
    size = np.repeat(n, 36, 0)
    a = np.tile(v % 6, len(n))
    b = np.tile(v // 6, len(n))
    return counts(size, a, b).reshape(len(n), 36, -1)


def mass(prob):
    w = np.ones((len(prob), 1))
    for p in prob.T:
        w = np.c_[w * (1.0 - p[:, None]), w * p[:, None]]
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-8)
    return w


def original(z, s):
    t = z["t"]
    raw = read(t, s, "graph")
    q = laws(t, raw)
    source = "strict" if s == "clean" else s
    prefix = "clean_" if s == "clean" else ""
    with np.load(OUT / f"ulmusvalue-{source}-local.npz") as f:
        for key in ("r", "e"):
            np.testing.assert_array_equal(f[key], t[key])
        anchor = f[prefix + "objective"]
        context = f[prefix + "context"]
    with np.load(clean.CLEAN if s == "clean" else PRIOR) as f:
        if s == "clean":
            te = f["te"]
            price = f["prior"]
        else:
            te = folds(z["d"], z["r"], s)[1]
            price = f[s]
    old = expit(price[te][np.argsort(np.where(te)[1]), 2:].astype(float))
    value = (q["independent"] * old).sum(1)
    half = (anchor + 0.5 * (value - context) * z["ready"]).clip(0, 1)
    return anchor, half, q["death"], q["net"]


def fit_panel(z, s):
    d, r, t, active, y = [z[k] for k in ("d", "r", "t", "ready", "y")]
    obj, half, prob, net = original(z, s)
    assert np.all(prob[~z["risk"]] == 0.0)
    variants = ["pure", "count", "body", "joint", "rotated", "misprice"]
    scores = {k: obj.copy() for k in variants}
    prices = np.repeat(obj[:, None], 1024, axis=1).astype("f")
    touched = np.zeros(len(r), int)
    raw = np.c_[z["info"], z["role"]["objective"] * z["side"][:, None]]
    loss = z["loss"].astype(float)
    ex = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    wages = (loss[:, :, None] * z["terms"]).sum(1)
    for tr, te in zip(*folds(d, np.arange(len(d)), "strict" if s == "clean" else s), strict=True):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        a = tr[r] & active
        b = np.flatnonzero(te[r] & active)
        if not len(b):
            continue
        touched[b] += 1
        prior = offset(z, tr, False)
        x = intercept(design(raw, a))
        grid = count_grid(z["count"][b])
        w = mass(prob[b])
        old = w @ NETMAT
        new = net[b]
        np.testing.assert_allclose(new.sum(1), 1.0, atol=1.0e-6)
        assert np.max(np.where(old == 0, new, 0.0)) < 1e-6
        for model, k in (("count", 0), ("body", 2), ("pure", 9)):
            beta = fit(np.c_[x[a], ex[a], wages[a, :k]], y[a], 300, prior[a])
            width = x.shape[1]
            here = prior[b] + x[b] @ beta[:width]
            amounts = grid @ beta[width : width + 8]
            base = here[:, None] + amounts[:, (LEFT + 6 * RIGHT).astype(int)]
            unit = z["terms"][b, :, :k] @ beta[width + 8 :]
            chances = expit(base + unit @ BITS.T)
            scores[model][b] = (w * chances).sum(1)
            if model != "pure":
                continue
            prices[b] = chances
            # Preserve relative probabilities among sets of equal balance.
            adjusted = np.divide(new, old, out=np.zeros_like(new), where=old > 0)
            scores["joint"][b] = (((w * chances) @ NETMAT) * adjusted).sum(1)
            alt = mass(prob[b[:, None], z["peer"][b]])
            np.testing.assert_allclose(old, alt @ NETMAT, atol=1e-7)
            scores["rotated"][b] = (chances * alt).sum(1)
            altunit = z["terms"][b].copy()
            altunit[:, :, 2:] = z["terms"][b[:, None], z["peer"][b], 2:]
            wrong = expit(base + (altunit @ beta[width + 8 :]) @ BITS.T)
            scores["misprice"][b] = (wrong * w).sum(1)
    np.testing.assert_array_equal(touched, active)
    for k in variants:
        if k != "pure":
            scores[k] = 0.5 * (scores[k] + obj)
    scores.update(objective=obj, half=half, blend=0.5 * (obj + scores["pure"]))
    path = OUT / f"viburnumvalue-{s}-local.npz"
    fields = dict(r=r, e=t["e"], ready=active, price=prices, **scores)
    if path.exists():
        with np.load(path) as archive:
            for k, val in fields.items():
                np.testing.assert_array_equal(archive[k], val)
    else:
        np.savez(path, **fields)
    return scores, (prob * z["carrier"]).sum(1)


def audit(z, s, frame, rows):
    # Conditional race diagnostics only. Caller completes all forecasts
    # before obtaining death count labels here.
    t = z["t"]
    q = laws(t, read(t, s, "graph"))["death"]
    live = z["risk"]
    hand = z["carrier"]
    observed = z["loss"]
    with np.load(OUT / f"viburnumvalue-{s}-local.npz") as f:
        prices = f["price"].astype(float)
        np.testing.assert_array_equal(f["e"], t["e"])
    code = observed @ (1 << np.arange(10))
    row = np.arange(len(t["r"]))
    actual = prices[row, code]
    risk = np.zeros(len(row))
    even = np.zeros(len(row))
    carrier = np.zeros(len(row))
    ambiguous = np.zeros(len(row), bool)
    share = np.zeros(len(row))
    eligible = np.zeros(len(row), bool)
    # Deliberately restrict the same 1024 prices to the realized number
    # of casualties on EACH side; compare a uniform legal assignment,
    # a risk-weighted assignment, and the observed assignment itself.
    for b in np.array_split(row, 64):
        possible = (~live[b]).astype(float) @ BITS.T == 0
        match = (LEFT[code[b], None] == LEFT) & (RIGHT[code[b], None] == RIGHT) & possible
        assert match[np.arange(len(b)), code[b]].all()
        eligible[b] = match.sum(1) > 1
        base = match / match.sum(1, keepdims=True)
        post = mass(q[b]) * match
        den = post.sum(1, keepdims=True)
        assert np.all(den > 0)
        post /= den
        drop = hand[b].astype(float) @ BITS.T
        carrier[b] = (drop * post).sum(1)
        share[b] = (drop * base).sum(1)
        ambiguous[b] = (share[b] > 1e-6) & (share[b] < 1.0 - 1e-6)
        risk[b] = (prices[b] * post).sum(1)
        even[b] = (prices[b] * base).sum(1)

    def emit(scope, task, mask, target, book, tests):
        a = row[mask]
        evaluate(
            rows,
            s,
            "injury",
            scope,
            frame.iloc[a].reset_index(drop=True),
            target[a],
            {k: v[a] for k, v in book.items()},
            tests,
            np.ones(len(a)),
            task=task,
        )
        for rec in rows[-len(tests) :]:
            print(
                s,
                task,
                scope,
                len(a),
                rec["ref"],
                rec["model"],
                *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high")),
                flush=True,
            )

    for name, mask in (("ambiguous", eligible), ("carrier_ambiguous", ambiguous)):
        emit(
            name,
            "oracle_win",
            mask,
            z["y"],
            dict(even=even, risk=risk, actual=actual),
            [("even", "risk"), ("even", "actual"), ("risk", "actual")],
        )
    outcome = (hand & observed).any(1).astype(float)
    emit("carrier_ambiguous", "oracle_drop", ambiguous, outcome, dict(even=share, risk=carrier), [("even", "risk")])
    # This held-carrier comparison has no oracle inputs.
    forecast = (q * hand).sum(1)
    swapped = (q[row[:, None], z["peer"]] * hand).sum(1)
    empirical = np.repeat(q.reshape(len(row), 2, 5).sum(2) / z["count"].clip(1), 5, axis=1)
    team = (empirical * hand).sum(1)
    emit(
        "held",
        "carrier_loss",
        hand.any(1),
        outcome,
        dict(team=team, rotated=swapped, assigned=forecast),
        [("team", "assigned"), ("rotated", "assigned")],
    )


def main():
    z = setup()
    inputs(z)
    players(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    row = np.arange(len(frame))
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        scores, cr = fit_panel(z, s)
        ids = row[z["ready"]] if s == "clean" else row
        scopes = dict(
            all=ids,
            first=first(z["r"], z["t"]["clock"], -row),
            held=row[z["carried"]],
            high=row[cr >= 0.25],
            deadline=row[z["late"] & z["ready"]],
        )
        for k, a in scopes.items():
            if s == "clean":
                a = a[z["ready"][a]]
            tests = [("half", "blend"), ("body", "blend"), ("misprice", "blend"), ("rotated", "blend")]
            if k == "all":
                tests.extend(
                    [
                        ("count", "blend"),
                        ("objective", "blend"),
                        ("blend", "joint"),
                        ("half", "joint"),
                        ("half", "pure"),
                    ]
                )
            evaluate(
                rows,
                s,
                "injury",
                k,
                frame.iloc[a].reset_index(drop=True),
                z["y"][a],
                {key: v[a] for key, v in scores.items()},
                tests,
                np.ones(len(a)),
            )
            for x in rows[-len(tests) :]:
                if k == "all" or x["ref"] == "half":
                    print(
                        s,
                        k,
                        len(a),
                        x["ref"],
                        x["model"],
                        *(round(x[key], 8) for key in ("base", "score", "gain", "low", "high")),
                        flush=True,
                    )
        audit(z, s, frame, rows)
    pd.DataFrame(rows).to_csv(OUT / "viburnumvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
