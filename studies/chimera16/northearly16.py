"""Project hypothetical opener timing, replies and survival to 15 seconds.

Fit four conditional logistic regressions on training histories only.
Each possible branch may change plant probability, no-plant end probability,
the winner of a no-plant end, and value within continuation or plant.
All 29 are priced at the cutoff. No observed deaths enter held forecasts.
The no-opener bin includes unassigned ties, following the forecast target.
Timing reversal exchanges early and late bins without changing shooter side,
follow-up or survival. Rotation reassigns the first pair among living players
on each team while preserving opening time and side.

Use regular training clocks. Report scores with uniform clocks and equal
series, round and pause weight. For transfers, tilt the previous six-way law
by a new/old likelihood ratio clipped to [0.1,10] on common support.
The primary comparison 'lift_branch' uses the 29-state law divided by
the matched six-count law, both integrated with the blended probabilities.
'times' applies a half-log ratio to the same law with reversed timing.
The direct benchmarks use Passage flow and the unweighted win regression.
Development only. Split panels overlap and exploratory choices do not constitute confirmation.

Run each --split then --score, or all in one process with no arguments.
"""

import argparse
import time

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import CASES, inputs, normalize, outcome, solve
from keelnet16 import DIED, REPLY
from keelpay16 import sample
from larchearly16 import COL, LINK, WIN
from order16 import weights
from passagegrid16 import read
from scipy.special import expit
from tidetail16 import intervals

ID = np.arange(29)
OPEN = ID > 0
TEAM = ((ID - 1) // 7) % 2
# Use 'other' as the shared reference for no assigned kill.
# Case and the 29-way indicator separate that state from any reply.
RESP = np.r_[3, np.tile(REPLY, 4)]
DEAD = np.r_[0, np.tile(DIED, 4)]
CASE = np.where(OPEN, np.where(RESP == 0, 2 - TEAM, np.where(RESP == 1, 5 - 2 * TEAM, 4)), 0)
EARLY = (ID <= 14) & OPEN
FLIP = np.r_[0, np.arange(15, 29), np.arange(1, 15)]
COUNTS = np.eye(6)[CASE]


def path(split):
    return OUT / f"northearly-{split}-local.npz"


def data():
    d = development()[0]
    g, code, _ = sample(d)
    z = inputs()
    np.testing.assert_array_equal(z["r"], g["r"])
    # Fourteen mismatches between the two labelling pipelines include
    # eleven unassigned openers. Refit both on identical labels.
    assert np.count_nonzero(CASE[code] != z["case"]) == 14
    z["case"] = CASE[code]
    z["wipe"] = (z["count"] <= CASES[z["case"]]).any(1)
    assert not (z["wipe"] & ~(z["plant"] | z["end"])).any()
    z["series"] = d.iloc[z["r"]].series.to_numpy()
    z["code"] = code
    return z


def branches():
    # Signed shooter survival distinguishes, for instance, a revenge
    # kill on the opening shooter from a kill elsewhere. A dead opener
    # can include additional deaths beyond the first two gun kills.
    side = OPEN * (1.0 - 2 * TEAM)
    fell = side * DEAD
    return np.c_[
        3 * EARLY,
        2 * EARLY * side,
        2 * side,
        2 * DEAD,
        3 * fell,
        2 * OPEN * (RESP == 2),
        2 * EARLY * (RESP > 0),
        np.eye(4)[RESP] * 1.5,
        np.eye(29) * 1.25,
    ].astype("f")


def extend(z, x, a, b):
    info = z["shift"]
    change = branches()
    code = z["code"]
    plant = z["plant"]
    end = z["end"]
    remain = z["count"][b, None] <= CASES[CASE]
    wiped = remain.any(2)

    def prob(features, target, mask, ridge, link=False):
        ix = np.flatnonzero(a & mask)
        observed = np.c_[features[ix], info[ix, z["case"][ix]], change[code[ix]]]
        if link:
            observed = np.c_[observed, 3 * plant[ix]]
        v = solve(observed, target[ix], np.ones(len(ix)), ridge)
        k = features.shape[1]
        m = k + info.shape[2]
        base = (features[b] @ v[:k] + v[-1])[:, None]
        eta = base + (info[b] @ v[k:m])[:, CASE] + change @ v[m : m + change.shape[1]]
        if link:
            return expit(eta), expit(eta + 3 * v[-2])
        return expit(eta)

    take = prob(x["plant_x"], plant, a, 100)
    close = prob(x["end_x"], end, ~plant & ~z["expire"] & ~z["wipe"], 80)
    side = prob(x["end_x"], z["y"], end & ~z["wipe"], 85)
    close[z["expire"][b]] = 1
    close[wiped] = 1
    side[wiped] = remain[:, :, 1][wiped]
    no, yes = prob(z["value"], z["y"], ~end, 25, True)
    done = close * (1 - take)
    cont = (1 - close) * (1 - take)
    return np.stack([cont * (1 - no), cont * no, take * (1 - yes), take * yes, done * (1 - side), done * side], 2)


def fit(z, split):
    begin = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    r = z["r"][use]
    fitted = np.empty((len(r), 29, 6))
    clipped = np.empty((len(r), 6, 6))
    for j, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(z["series"][a]) & set(z["series"][b])
        x = {k: normalize(z[k], a) for k in ["plant_x", "end_x"]}
        rows = b[use]
        fitted[rows] = extend(z, x, a, b)
        flow, price = outcome(z, x, a, b, np.ones(len(a)))
        part = flow * price
        clipped[rows] = np.stack(
            [
                flow[:, :, 0] - part[:, :, 0],
                part[:, :, 0],
                flow[:, :, 1] - part[:, :, 1],
                part[:, :, 1],
                flow[:, :, 2],
                flow[:, :, 3],
            ],
            2,
        )
        if j % 20 == 0:
            print(split, j, round(time.perf_counter() - begin, 1), flush=True)
    for pred in (fitted, clipped):
        np.testing.assert_allclose(pred.sum(2), 1)
        assert pred.min() >= -1e-8
    np.savez(path(split), r=r, branch=fitted, count=clipped)
    print(split, round(time.perf_counter() - begin, 1), flush=True)


def integrate(q, g):
    return np.einsum("ij,ijk->ik", q, g)


def shift(p, a, b, rate=1):
    ratio = np.divide(a, b, out=np.ones_like(a), where=b > 1e-9)
    factor = np.clip(ratio, 0.1, 10) ** rate
    if factor.shape[1] == 4:
        factor = factor[:, COL]
    tilted = p * factor
    return tilted / tilted.sum(1, keepdims=True)


def laws(split, t):
    with np.load(path(split)) as f:
        r = f["r"]
        ix = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][ix], r)
        g = f["branch"]
        count = f["count"]
    with np.load(OUT / f"northprior-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        p = f["blend"]
        old = f["old"]
        smooth = f["smooth"]
        wrong = f["rotate"]
    with np.load(OUT / f"keelearly-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        direct = f["state"]
    with np.load(OUT / f"passageflow-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        raw = f["direct"]
    np.testing.assert_allclose(p[:, FLIP] @ COUNTS, p @ COUNTS)
    np.testing.assert_allclose(wrong[:, 0], p[:, 0], atol=3e-7)
    bank = {
        "count": integrate(p @ COUNTS, count),
        "count_old": integrate(old @ COUNTS, count),
        "branch": integrate(p, g),
        "old": integrate(old, g),
        "rotate": integrate(wrong, g),
        "reverse": integrate(p[:, FLIP], g),
        "smooth": integrate(smooth, g),
        "flip_old": integrate(old[:, FLIP], g),
    }
    return r, ix, bank, direct, raw


def candidates(split, policy, r, values):
    with np.load(OUT / f"marshearly-{split}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prior = f["combo"]
    raw = values["branch"]
    standard = values["count"]
    v = dict(values, combo=prior)
    for k in ("branch", "reverse", "old", "rotate", "smooth"):
        v["lift_" + k] = shift(prior, values[k], standard)
        v["flow_" + k] = shift(prior, values[k] @ LINK, standard @ LINK)
    v["half"] = shift(prior, raw, standard, 0.5)
    v["transfer"] = shift(prior, raw, values["count_old"])
    v["transfer_flow"] = shift(prior, raw @ LINK, values["count_old"] @ LINK)
    v["pool"] = (prior + raw) * 0.5
    v["timed_original"] = shift(prior, values["old"], values["flip_old"], 0.5)
    v["pooled_timing"] = shift(prior, raw, 0.5 * (raw + values["reverse"]))
    v["direction"] = shift(prior, raw, values["rotate"], 0.5)
    v["assign"] = shift(prior, raw, values["old"])
    v["lift_original"] = shift(prior, values["old"], values["count_old"])
    v["times"] = shift(prior, raw, values["reverse"], 0.5)
    # Explored after seeing the early development results. Preserve
    # the prior's joint plant masses, transfer the no-plant resolution
    # split, and use only the timing contrast for value on continuation.
    # 'hold_old' deliberately uses old role assignments in the numerator
    # versus blend count probabilities below, so it is not a pure ablation.
    for name, src in [("hold_branch", "lift_branch"), ("hold_old", "lift_old")]:
        event = v[src]
        candidate = v["times"].copy()
        candidate[:, 4:] = event[:, 4:]
        candidate[:, :2] *= event[:, :2].sum(1, keepdims=True) / candidate[:, :2].sum(1, keepdims=True).clip(1e-10)
        candidate *= ((1 - prior[:, 2:4].sum(1)) / (1 - event[:, 2:4].sum(1)).clip(1e-10))[:, None]
        candidate[:, 2:4] = prior[:, 2:4]
        v[name] = candidate
    for law in v.values():
        np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
        assert law.min() >= -1e-9
    return v


def report():
    t = read()
    d = development()[0]
    rows = []
    for split in SPLITS:
        r, ix, bank, direct, raw = laws(split, t)
        frame = d.iloc[r].reset_index(drop=True)
        mark = t["y15"][ix]
        target = mark - (mark >= 2)
        won = frame.win.to_numpy(int)
        truth = np.eye(6)[np.where(target < 2, 2 * target + won, 2 + target)]
        np.testing.assert_array_equal(truth @ WIN, won)
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        for policy in ["clock", "review"]:
            v = candidates(split, policy, r, bank)
            pairs = [
                ("count", "branch"),
                ("old", "branch"),
                ("reverse", "branch"),
                ("rotate", "branch"),
                ("count_old", "old"),
                ("flip_old", "old"),
                ("lift_reverse", "lift_branch"),
                ("lift_rotate", "lift_branch"),
            ]
            pairs.extend(("combo", k) for k in v if k not in bank)
            pairs = [a for a in pairs if a[0] != a[1]]
            q = {k: u @ LINK for k, u in v.items()}
            scores = {
                "joint": (v, truth),
                "resolution": (dict(q, direct=raw), truth @ LINK),
                "win": (dict({k: u @ WIN for k, u in v.items()}, direct=direct), won),
                "plant": ({k: u[:, 1] for k, u in q.items()}, target == 1),
                "end": ({k: u[:, 2:].sum(1) for k, u in q.items()}, target > 1),
                "resolved": ({k: 1 - u[:, 0] for k, u in q.items()}, target > 0),
            }
            np.savez(
                OUT / f"northearly-{split}-{policy}-local.npz",
                r=r,
                **{
                    k: v[k]
                    for k in (
                        "combo",
                        "lift_branch",
                        "times",
                        "transfer",
                        "branch",
                        "count",
                        "lift_original",
                        "hold_branch",
                        "hold_old",
                    )
                },
            )
            for scope, sel in [("all", r >= 0), ("first", first), ("prefix30", frame.seconds.to_numpy() <= 30)]:
                sub = frame.iloc[sel]
                mode = "clock" if policy == "clock" and scope == "all" else "round"
                w = np.ones(len(sub)) / len(sub) if mode == "clock" else weights(sub)
                for task, (law, y) in scores.items():
                    if scope != "all" and task not in ("resolution", "win"):
                        continue
                    p = pairs
                    if "direct" in law:
                        p = p + [("direct", "count"), ("direct", "branch"), ("direct", "combo")]
                    losses = {k: np.square(a[sel] - y[sel]).reshape(len(w), -1).sum(1) for k, a in law.items()}
                    base = np.column_stack([losses[a] for a, b in p])
                    new = np.column_stack([losses[b] for a, b in p])
                    stats = intervals(sub, w, base - new)
                    stats.update(base=w @ base, score=w @ new, gain=w @ (base - new))
                    if scope == "all" and task in ["resolution", "win"]:
                        e = intervals(sub.assign(series=sub.event), w, base - new)
                        stats.update(event_low=e["series_low"], event_high=e["series_high"])
                    for j, (a, b) in enumerate(p):
                        cal = {}
                        if y.ndim == 1:
                            cal = dict(before=w @ law[a][sel], after=w @ law[b][sel], observed=w @ y[sel])
                        rows.append(
                            dict(
                                split=split,
                                policy=policy,
                                scope=scope,
                                weighting=mode,
                                task=task,
                                ref=a,
                                model=b,
                                n=len(w),
                                **{k: data[j] for k, data in stats.items()},
                                **cal,
                            )
                        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "northearly.csv", index=False, float_format="%.10f")
    print(
        result.query("split=='strict' and scope=='all' and model=='lift_branch' and ref=='combo'").to_string(
            index=False
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.split or not args.score:
        z = data()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    report()


if __name__ == "__main__":
    main()
