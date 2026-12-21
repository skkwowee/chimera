"""Pair individual action histories with updates after a roster change.

Spectator development forecasts. Add combines changes to Alder Both
independently. Stream evaluates Wide on the new forecasts, with the
same original Beech Simple anchor. Hold instead retains the difference
Alder Both minus Simple for the extra quarter weight. Each clock uses
only forecasts already available in that same round. No held labels
or estimates of later forecasts in any feature. Decompose the Brier
score retrospectively into the error in each round's mean probability
and the variance of the forecasts inside each round. Measure how each
adjustment changes the immediate response to a single casualty. A
smaller change on average may mask real tactical information. Paired
intervals hold predictions fixed and exclude selection uncertainty.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from shoalscore16 import checks
from sumaccal16 import shifts, stream
from yarncheck16 import metrics


def run(rows, d, h, s, policy):
    def name(k):
        return OUT / f"{k}-{s}-{policy}-local.npz"

    with np.load(name("alderblend")) as f:
        r = f["r"]
        p = f["both"]
        prior = f["simple"]
    f = d.iloc[r].reset_index(drop=True)
    live = h[r, -1, :, 5] > 0
    z = stream(f, live)
    y = f.win.to_numpy()
    rd = f["round"].to_numpy()
    with np.load(name("yarnflow")) as f0:
        np.testing.assert_array_equal(f0["r"], r)
        flow = f0["relay_none"] @ LINK

    def clip(v):
        return v.clip(flow[:, 3], 1 - flow[:, 2])

    def adjust(v, delta):
        return clip(v + 4 * v * (1 - v) * delta)

    with np.load(name("sumacbuy")) as a, np.load(name("sumaccal")) as b:
        for table in (a, b):
            np.testing.assert_array_equal(table["r"], r)
            np.testing.assert_allclose(p, table["both"])
        q = a["clean2_broad"]
        v = b["wide"]
        np.testing.assert_allclose(v, adjust(p, shifts(z, p, prior)["wide"]))
        assert np.allclose(q, a["net_broad_control"])

        def combine(u):
            return adjust(u, shifts(z, u, prior)["wide"])

        now = shifts(z, q, prior)
        bank = dict(
            both=p,
            history=q,
            wide=v,
            add=clip(q + v - p),
            stream=combine(q),
            hold=adjust(q, now["authority"] + 0.25 * (p - prior)),
            regular=adjust(q, now["authority"]),
            calm=adjust(q, now["paced"]),
            light=combine(0.5 * (q + p)),
            start=adjust(q, now["start"]),
            simple=prior,
        )
        for alt in ("no_first", "no_entry", "no_reset", "lag", "current", "reverse", "before", "no_step"):
            bank[alt] = adjust(q, now[alt] + 0.25 * (q - prior))
        for alt in (
            "broad_swap1",
            "broad_lag",
            "broad_old",
            "broad_role",
            "broad_time",
            "broad_reply",
            "broad_direct",
            "broad_other",
            "broad_clock",
            "broad_gun",
            "move_swap1",
            "late_swap1",
            "adaptive",
            "quick",
            "joint",
        ):
            bank["reset_" + alt] = combine(a["net_" + alt + "_control"])
        for alt in (
            "clean_half",
            "clean_high",
            "clean_cap",
            "center2_broad",
            "broad_double",
            "fit_broad",
            "available",
            "steady",
        ):
            bank[alt] = combine(a[alt])
        # Older histories overlap by design. Test whether omitting
        # last round or averaging two clocks improves transfer.
        stale = a["net_broad_lag_control"]
        mean = 0.5 * (stale + q)
        bank["lag_mean"] = combine(mean)
        bank["lag_history"] = stale
        bank["keep"] = adjust(q, now["rescue"])
        bank["average"] = adjust(mean, shifts(z, mean, prior)["rescue"])
        bank["steady_average"] = combine(0.5 * (a["steady"] + stale))
    # Assess the value of the current update around casualties. Previous
    # refers to the last available pause and may precede a kill by seconds.
    diff = live[z["prior"]].astype(int) - live.astype(int)
    one = diff.sum(1) == 1
    direction = diff[:, 5:].sum(1) - diff[:, :5].sum(1)
    bank["base_sharp"] = adjust(p, 0.12 * (p - 0.5))
    bank["temper"] = adjust(bank["stream"], 0.08 * (0.5 - bank["stream"]))
    bank["sharper"] = adjust(bank["stream"], 0.08 * (bank["stream"] - 0.5))
    bank["fixed"] = clip(p + np.clip(bank["stream"] - p, -0.1, 0.1))
    w = weights(f) if policy == "review" else np.full(len(r), 1 / len(r))
    groups = z["group"]
    mass = np.bincount(groups, w)
    bk = {k: metrics(y, a) for k, a in bank.items()}
    for k, a in bank.items():
        flip = (a >= 0.5) != (p >= 0.5)
        update = a - a[z["prior"]]
        mean = (np.bincount(groups, w * a) / mass)[groups]
        bias = w @ ((mean - y) ** 2)
        spread = w @ ((a - mean) ** 2)
        np.testing.assert_allclose(w @ bk[k]["brier"], bias + spread)
        bins = {f"ece{n}": abs(np.bincount((n * a).astype(int).clip(0, n - 1), w * (y - a))).sum() for n in (5, 10, 20)}
        rows.append(
            dict(
                split=s,
                policy=policy,
                model=k,
                scope="calibration",
                task="diagnostics",
                n=len(r),
                **bins,
                mean=w @ a,
                observed=w @ y,
                flips=flip.sum(),
                correct=((a[flip] >= 0.5) == y[flip]).sum(),
                accuracy=w @ ((a >= 0.5) == y),
                round_error=bias,
                variance=spread,
                casualty=np.average(update[one] * direction[one], weights=w[one]),
                stable=np.average(abs(update[~z["changed"]]), weights=w[~z["changed"]]),
            )
        )
    masks = dict(
        all=r >= 0,
        early=rd <= 12,
        second=(rd >= 13) & (rd <= 24),
        late=(rd >= 19) & (rd <= 24),
        close=abs(p - 0.5) < 0.1,
        opening=z["lo"] == np.arange(len(r)),
        changed=z["changed"],
        single=one,
        twin=diff.sum(1) >= 2,
        after=z["sec"] >= 55,
    )
    masks["stable"] = (z["lo"] != np.arange(len(r))) & ~z["changed"]
    if s == "strict":
        for key in f["map"].unique():
            masks[key] = f["map"].to_numpy() == key
            masks["omit_" + key] = ~masks[key]
    main = [
        ("both", "stream"),
        ("both", "history"),
        ("history", "stream"),
        ("wide", "stream"),
        ("both", "add"),
        ("both", "lag_mean"),
        ("both", "keep"),
    ]
    for scope, mask in masks.items():
        if f.series[mask].nunique() < 2:
            continue
        tests = main
        if scope == "all":
            tests = (
                main
                + [(k, "stream") for k in bank if k not in ("both", "history", "wide", "stream")]
                + [
                    ("both", k)
                    for k in (
                        "wide",
                        "light",
                        "fixed",
                        "hold",
                        "regular",
                        "average",
                        "steady_average",
                        "temper",
                        "sharper",
                        "clean_high",
                        "clean_half",
                    )
                ]
            )
        checks(rows, s, f, scope, bk, tests, mask, policy)
    np.savez(name("sumacblend"), r=r, **bank)
    print(s, policy, flush=True)


if __name__ == "__main__":
    rows = []
    d, h = development()[:2]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, h, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "sumacblend.csv", index=False, float_format="%.10f")
