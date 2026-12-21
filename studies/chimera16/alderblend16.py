"""Do context from previous fights and current routes complement one another?

Alderbuy Protect uses same-player damage history on top of Beech Simple.
Route candidates use Alderway. Sum the two adjustments and project onto
the existing preplant resolution bounds. Price controls and calibration
sensitivities use fixed changes only. Compare pointwise with exploratory
series intervals and refits in overlapping development panels only.
"""

import numpy as np
import pandas as pd
from beechnet16 import SPLITS
from history16 import OUT, development
from larchearly16 import LINK
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s, policy):
    def name(k):
        return OUT / f"{k}-{s}-{policy}-local.npz"

    with np.load(name("beechblend")) as f:
        r = f["r"]
        p = f["simple"]
    with np.load(name("yarnflow")) as f:
        np.testing.assert_array_equal(r, f["r"])
        flow = f["relay_none"] @ LINK

    def clip(v):
        return v.clip(flow[:, 3], 1 - flow[:, 2])

    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    rd = frame["round"].to_numpy()
    with np.load(name("alderbuy")) as b, np.load(name("alderway")) as u:
        for h in (b, u):
            np.testing.assert_array_equal(h["r"], r)
            np.testing.assert_allclose(h["simple"], p)

        def both(buy="inclusive_protect", route="all_three"):
            return clip(b[buy] + (u[route] - p))

        q = both()
        bank = dict(
            simple=p,
            history=b["inclusive_protect"],
            routes=u["all_three"],
            both=q,
            positive=both("positive_protect"),
            gun=both("gun_protect"),
            straight=both(route="direct"),
            raw=both("scaled_out_incl"),
            general=both("protect_fit_full"),
        )
        for k in (
            "arrival",
            "compact",
            "lead",
            "no_move",
            "back_all",
            "wrong_all",
            "prior_all",
            "balanced",
            "centered",
            "opposite",
            "quiet",
        ):
            bank[k] = both(route=k)
        for key in (
            "wide_swap1",
            "wide_out1",
            "wide_lag",
            "wide_no_single",
            "wide_role",
            "wide_deal",
            "wide_history",
            "wide_death",
        ):
            bank[key] = both("protect_" + key)
        for k in ("fit_second", "reduced", "half", "capped"):
            bank[k] = both("protect_" + k)
    # Fixed sensitivities. No coefficient search fitted to evaluation labels.
    bank["route_half"] = 0.5 * (bank["both"] + bank["history"])
    bank["simple_sharp"] = clip(p + 0.12 * (p - 0.5) * 4 * p * (1 - p))
    bank["soft"] = clip(q + 0.12 * (0.5 - q) * 4 * q * (1 - q))
    bank["sharp"] = clip(q - 0.12 * (0.5 - q) * 4 * q * (1 - q))
    bank["lower"] = clip(q - 0.01 * 4 * q * (1 - q))
    bank["upper"] = clip(q + 0.01 * 4 * q * (1 - q))
    bank["shrink"] = clip(p + 0.75 * (q - p))
    bank["less"] = clip(p + (q - p).clip(-0.05, 0.05))
    bank["split"] = clip(p + 4 * p * (1 - p) * (q - p))
    bk = {k: metrics(y, v) for k, v in bank.items()}
    w = weights(frame) if policy == "review" else np.full(len(r), 1 / len(r))
    for k, v in bank.items():
        flip = (v >= 0.5) != (p >= 0.5)
        residual = w * (v - y)
        bins = {f"ece{n}": abs(np.bincount((n * v).astype(int).clip(0, n - 1), residual)).sum() for n in (5, 10, 20)}
        rows.append(
            dict(
                split=s,
                policy=policy,
                model=k,
                scope="calibration",
                task="diagnostics",
                n=len(r),
                **bins,
                mean=w @ v,
                observed=w @ y,
                flips=flip.sum(),
                correct=((v[flip] >= 0.5) == y[flip]).sum(),
                accuracy=w @ ((v >= 0.5) == y),
            )
        )
    active = abs(bank["history"] - p) > 1e-6
    groups = dict(
        all=r >= 0,
        early=rd <= 12,
        second=(rd >= 13) & (rd <= 24),
        late=(rd >= 19) & (rd <= 24),
        close=abs(p - 0.5) < 0.1,
        opening=frame.seconds.to_numpy() == 10,
        changed=active,
        after=frame.seconds.to_numpy() >= 55,
    )
    if s == "strict":
        for level in frame["map"].unique():
            groups[level] = frame["map"].to_numpy() == level
            groups["omit_" + level] = ~groups[level]
    main = [
        ("simple_sharp", "sharp"),
        ("simple", "both"),
        ("history", "both"),
        ("simple", "history"),
        ("routes", "both"),
        ("simple", "straight"),
    ]
    for scope, mask in groups.items():
        if frame.series[mask].nunique() < 2:
            continue
        tests = main
        if scope == "all":
            tests = (
                main
                + [("simple", k) for k in bank if k not in ("history", "simple", "straight", "both")]
                + [(k, "both") for k in bank if k not in ("simple", "both", "history", "routes")]
            )
        checks(rows, s, frame, scope, bk, tests, mask, policy)
    np.savez(name("alderblend"), r=r, **bank)
    print(s, policy, flush=True)


if __name__ == "__main__":
    d = development()[0]
    rows = []
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "alderblend.csv", index=False, float_format="%.10f")
