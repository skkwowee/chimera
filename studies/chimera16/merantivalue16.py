"""Meranti. Is the carrier likely to arrive with local support?

Primary fixed before scoring: strict equal-pause win Brier, Race vs
Simple, the regular Iroko development sample before the plant. Simple
is Jarrah's 51-field roster and resource head. All other win and
15-second plant heads use the identical base and training-only design,
each with logistic ridge penalty 100 and an unpenalized intercept.
Fit all clocks in training series without any fitted forecasts as inputs.
Strict excludes teams, event and map. Teams allows map overlap. Maps
can share a series across maps. These exploratory development folds
overlap previous studies. No confirmation or causal interpretation.

Use both Wakeroute distances from prior and current poses. Extrapolate
one second along the preceding second of route change capped at 220.
Treat the C4 holder's route as the path to the objective. If dropped,
proxy C4 distance with the shortest living T travel to the last known
release plus travel from there to each site. A release origin need
not be the resting position. Recovery race uses closest T vs CT travel.
Leave drop paths unchanged during projection. Unknown paths are masked.

Estimate each site's plant slack at 220 units per second and a 3.2s
plant. Compare living teammates' route access within 600 units and
defenders within 850, after projection and at the carrier's arrival plus
a two-second allowance. Compare local numbers as fractions of remaining
strength to avoid duplicating current manpower. Softly weight both
sites by relative C4 route and T presence. Defender access need not
mean visibility, intent or an actual response. Progress after a drop
is on the same team path, without a pickup forecast.

Static uses current positions. Lag replaces movement by the preceding
second, Rotate cycles it over live teammates, Wrong assigns C4 to the
next live T, and Opposite exchanges defenders' sites only. Clock uses
just C4 travel, recovery and deadline fields. Transfer adds the held
Race minus Simple logit difference to frozen Rowan Credit. No fitting
on Credit. The plant target includes all competitive endings as misses
unless a plant occurs within 15s. Review balances series then rounds
then pauses. Secondary first50 takes the first forecast >=.50 in
a round, including calls already inside a site. Zone is first observed
holder inside either zone. Hits need a plant in (0,15] seconds. Misses
include later plants. Hit5 requires five seconds or more of warning.
Outside means the current carrier lacks a zone flag or there is no
known carrier. Precision resamples whole series. Recall divides by
all observed planted rounds with at least one eligible pause.
Gains are Brier reductions. Fixed-prediction bootstrap
intervals resample series. Controls and other targets are secondary.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from gapfresh16 import rotate
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import logistic, odds
from order16 import weights
from scipy.special import expit, softmax
from sumacbuy16 import evaluate
from sumaccal16 import stream


def prepare(d):
    with np.load(BANK) as f:
        r = f["r"]
        live = f["live"]
        simple = f["roster"].astype(float)
        win = f["won"].astype(float)
    assert len(np.unique(r)) == len(r) == 24968 and simple.shape == (len(r), 51)
    frame = d.iloc[r].reset_index(drop=True)
    np.testing.assert_array_equal(win, frame.win.to_numpy())
    g = stream(frame, live)
    with np.load(OUT / "oakgrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["live"], live)
        c = f["carrier"]
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["live"], live)
        np.testing.assert_array_equal(f["lags"], [128, 96, 64, 32, 0])
        path = f["dist"].astype(float)
    with np.load(OUT / "leanclock-local.npz") as f:
        np.testing.assert_array_equal(np.flatnonzero(f["pre"]), r)
        known = f["known"][r]
        drop_dist = f["travel"][r]
        race = f["race"][r]
        left = f["left"][r]
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["left"], left)
        plant = np.isin(f["y15"], [1, 2])
        np.testing.assert_array_equal(f["delay"] <= 15, plant)
    np.testing.assert_array_equal(115 - frame.seconds.to_numpy(), left)
    held = c.any(1)
    assert (c.sum(1) <= 1).all() and not (c & ~live).any() and not c[:, 5:].any()
    assert known[held].all()
    assert (path.transpose(0, 3, 1, 2)[live] > 0).all()
    dropped = known & ~held
    assert np.all(race[~dropped] == 0)
    print(
        "Clocks, carried, drop, unknown, plants",
        len(r),
        held.sum(),
        dropped.sum(),
        (~known).sum(),
        plant.sum(),
        flush=True,
    )
    return dict(
        r=r,
        simple=simple,
        live=live,
        c=c,
        path=path,
        known=known,
        drop_dist=drop_dist,
        race=race,
        left=left,
        frame=frame,
        g=g,
        targets=dict(win=win, plant15=plant.astype(float)),
        held=held,
        dropped=dropped,
    )


def predictors(z):
    live = z["live"]
    c = z["c"]
    known = z["known"]
    n = len(c)
    peer = rotate(live)
    held = z["held"]
    wrong = c[np.arange(n)[:, None], peer] & live
    np.testing.assert_array_equal(wrong.sum(1), held)
    count = live.reshape(n, 2, 5).sum(2)
    assert (count > 0).all()
    left = z["left"]
    path = z["path"]
    now = path[:, :, -1]
    advance = (path[:, :, -3] - now).clip(-220, 220)
    old = (path[:, :, 0] - path[:, :, -3]).clip(-220, 220)
    swap = np.take_along_axis(advance, peer[:, None], axis=2)
    for j in (0, 5):
        sl = slice(j, j + 5)
        np.testing.assert_allclose((live[:, None, sl] * (advance[:, :, sl] - swap[:, :, sl])).sum(2), 0, atol=1e-5)

    def block(motion, holder=c, opposite=False):
        dist = np.maximum(0.0, now - motion)
        projected = (holder[:, None] * dist).sum(2)
        c4 = np.where(held[:, None], projected, z["drop_dist"])
        c4 = np.where(known[:, None], c4, 0.0)
        minimum = c4.min(1)
        late = np.exp(-left.clip(0) / 25)
        slack = left[:, None] - 3.2 - c4 / 220
        access = expit(slack / 2)
        clock = np.c_[
            ~held,
            z["dropped"],
            z["race"],
            np.exp(-minimum / 800) * known,
            (1 - access.max(1)) * known,
            (access.max(1) - access.min(1)) * known,
            late * z["race"],
            late * known * minimum.clip(0, 5000) / 1800,
        ]
        t = dist[:, :, :5]
        ct = dist[:, :, 5:]
        if opposite:
            ct = ct[:, ::-1]

        def presence(v, idx):
            m = slice(idx * 5, (idx + 1) * 5)
            return (v * live[:, None, m]).sum(2) / count[:, idx, None]

        front = presence(expit((600 - t) / 160), 0)
        behind = presence(expit((850 - ct) / 160), 1)
        # Clamp extrapolated arrival horizons to keep only local support.
        window = ((c4 - 350).clip(0) / 220 + 2).clip(2, 5)
        help_t = presence(expit((600 + 220 * window[:, :, None] - t) / 160), 0)
        help_ct = presence(expit((850 + 220 * window[:, :, None] - ct) / 160), 1)
        choice = softmax(-c4 / 500 + 2 * front, axis=1)

        def weight(v):
            return (choice * v).sum(1) * known

        concentration = weight(front - behind)
        support = weight(help_t - help_ct)
        near = weight(np.exp(-c4 / 800) * (help_t - help_ct))
        race = np.c_[
            clock,
            concentration,
            support,
            near,
            weight(front),
            weight(help_t * (1 - help_ct)),
            late * concentration,
            late * support,
            weight(access * (help_t - help_ct)),
            weight(front) - np.max(front, axis=1) * known,
        ]
        return clock, race

    clock, race = block(advance)
    return dict(
        simple=clock[:, :0],
        race=race,
        clock=clock,
        static=block(0.0)[1],
        lag=block(old)[1],
        rotate=block(swap)[1],
        wrong=block(advance, wrong)[1],
        opposite=block(advance, opposite=True)[1],
    )


def alerts(rows, z, s, predictions):
    r = z["r"]
    f = z["frame"]
    with np.load(OUT / "passagegrid-local.npz") as arc:
        delay = arc["delay"]
    assert (delay > 0).all()
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1].astype(bool)
    current = (zone & z["c"]).any(1)
    g = z["g"]
    # Freeze thresholds before examining call counts.
    group = g["group"]
    first = g["first"]
    n = len(first)
    planted = np.isfinite(delay[first])
    np.testing.assert_array_equal(np.isfinite(delay), planted[group])
    num = int(planted.sum())
    series = pd.factorize(f.series)[0]
    m = series.max() + 1
    reps = np.random.default_rng(16612).multinomial(m, np.full(m, 1.0 / m), size=5000)

    def calls(ok):
        good = np.flatnonzero(ok)
        ix = good[np.unique(group[good], return_index=True)[1]]
        return ix

    plant = predictions["plant15"]
    out = {}
    for name, v in {**plant, "zone": current.astype(float)}.items():
        ix = calls(v >= 0.50)
        hit = delay[ix] <= 15
        wait = delay[ix[hit]]
        count = np.bincount(series[ix], minlength=m)
        success = np.bincount(series[ix], weights=hit, minlength=m)
        total = reps @ count
        boots = (reps @ success)[total > 0] / total[total > 0]
        outside = ~current[ix]
        rows.append(
            dict(
                split=s,
                policy="first50",
                scope="all",
                task="alert",
                model=name,
                n=len(ix),
                rounds=n,
                series=(count > 0).sum(),
                plants=num,
                hits=hit.sum(),
                misses=(~hit).sum(),
                missed_late=((~hit) & np.isfinite(delay[ix])).sum(),
                hit5=(wait >= 5).sum(),
                outside=outside.sum(),
                outside_hit=(outside & hit).sum(),
                outside_hit5=(outside & hit & (delay[ix] >= 5)).sum(),
                recall=hit.sum() / num,
                lead=np.median(wait) if len(wait) else np.nan,
                obs=hit.mean() if len(ix) else np.nan,
                mean=v[ix].mean() if name != "zone" and len(ix) else np.nan,
                precision_lo=np.quantile(boots, 0.025) if len(boots) else np.nan,
                precision_hi=np.quantile(boots, 0.975) if len(boots) else np.nan,
            )
        )
        if name == "race":
            out["call"] = np.isin(np.arange(len(r)), ix)
            print(s, "alert counts", num, len(ix), hit.sum(), (wait >= 5).sum(), flush=True)
    np.savez(
        OUT / f"merantivalue-{s}-local.npz",
        r=r,
        win=predictions["win"]["race"],
        plant15=plant["race"],
        static=plant["static"],
        zone=current,
        delay=delay,
        hit=delay <= 15,
        **out,
    )


def evaluate_split(d, z, x, s, rows):
    tr, te = folds(d, z["r"], s)
    models = list(x) if s == "strict" else ["simple", "race", "static"]
    predictions = {name: {k: np.full(len(z["r"]), np.nan) for k in models} for name in z["targets"]}
    for train, test in zip(tr, te, strict=True):
        base = design(z["simple"], train)
        for key in models:
            u = base if key == "simple" else np.c_[base, design(x[key], train)]
            a = u[train]
            b = u[test]
            for name, y in z["targets"].items():
                coefs = logistic(a, a[:, :0], y[train])
                predictions[name][key][test] = expit(b @ coefs[1:] + coefs[0])
    np.testing.assert_allclose(
        predictions["win"]["simple"], load(f"jarrahvalue-{s}", z["r"], "simple_direct")[0], atol=1e-6
    )
    alerts(rows, z, s, predictions)
    for name, y in z["targets"].items():
        for policy in ("clock", "review"):
            pred = predictions[name].copy()
            checks = [(k, "race") for k in models if k != "race"]
            if s == "strict" and name == "win":
                credit = load(f"rowanblend-{s}-{policy}", z["r"], "credit")[0]
                pred["credit"] = credit
                pred["transfer"] = expit(odds(credit) + odds(pred["race"]) - odds(pred["simple"]))
                checks.append(("credit", "transfer"))
            assert all(np.isfinite(p).all() for p in pred.values())
            scopes = dict(all=np.arange(len(y)))
            if s == "strict" and policy == "clock":
                scopes.update(
                    first=z["g"]["first"],
                    late=np.flatnonzero(z["left"] <= 25),
                    full=np.flatnonzero(z["live"].all(1)),
                    dropped=np.flatnonzero(z["dropped"]),
                    held=np.flatnonzero(z["held"]),
                )
            for scope, ix in scopes.items():
                f = z["frame"].iloc[ix].reset_index(drop=True)
                w = weights(f) if policy == "review" else np.ones(len(f))
                evaluate(rows, s, policy, scope, f, y[ix], {k: v[ix] for k, v in pred.items()}, checks, w, task=name)
                for rec in rows[-len(checks) :]:
                    delta = pred[rec["model"]][ix] - pred[rec["ref"]][ix]
                    rec["rms"] = np.sqrt(np.average(delta**2, weights=w))
                    if policy == "clock" and (scope == "all" or rec["ref"] == "simple"):
                        print(
                            s,
                            name,
                            scope,
                            rec["ref"],
                            rec["model"],
                            *(round(rec[k], 6) for k in ("base", "score", "gain", "low", "high")),
                            flush=True,
                        )


def main():
    d = development()[0]
    z = prepare(d)
    x = predictors(z)
    rows = []
    for s in SPLITS:
        evaluate_split(d, z, x, s, rows)
    table = pd.DataFrame(rows)
    for col in (
        "n",
        "rounds",
        "demos",
        "series",
        "changed",
        "changed_rounds",
        "up",
        "demo_up",
        "plants",
        "hits",
        "misses",
        "missed_late",
        "hit5",
        "outside",
        "outside_hit",
        "outside_hit5",
    ):
        table[col] = table[col].astype("Int64")
    table.to_csv(OUT / "merantivalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
