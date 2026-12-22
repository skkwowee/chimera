"""Redbud. Predictable movement in sequential T-win forecasts.

Strict development. Test a predeclared time-series correction to frozen
Sumac Average. Each completed round yields the cross product of the latest
probability change with the next change, and its uncentered second moment.
At its final preplant clock the next change is to the revealed outcome.
At each new round use the sums from previously completed rounds of this
demo. Shrink the slope by .5 probability squared, clip to +/-.5. Estimate
separate coefficients at roster changes and stable clocks. Apply to the
latest movement with a .06 cap and keep the Yarn bounds. Never consume
a price or outcome from a later clock in producing this prediction.
This is an online diagnostic, not a guarantee of improved calibration.

Compare pooled slope, fixed 20% damping, sign reversal, and a step back
in the updates. Tactical variant adds the signed forecast change in quiet
survivor advantage as a second covariate. It is the sum over players of
probability of dealing first and living minus taking first and dying,
signed T minus CT. This does not price distinct fights independently.
Series intervals hold forecasts fixed. No validation inputs.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from larchearly16 import LINK
from redbudnet16 import path
from redbudscore16 import enrich
from rotateroute16 import bootstrap
from sumaccal16 import stream


def correction(z, demo, p, y, power, mode):
    ix = z["first"]
    prior = z["prior"]
    g = z["group"]
    stop = np.r_[g[1:] != g[:-1], True]
    target = np.where(stop, y, np.roll(p, -1)) - p
    delta = p - p[prior]
    x = delta[:, None]
    if mode == "damped":
        return -0.2 * delta
    if mode == "tactical":
        x = np.c_[delta, 0.25 * (power - power[prior])]
    if mode != "pooled":
        a = z["changed"][:, None]
        x = np.c_[x * a, x * ~a]

    def earlier(v):
        sums = np.add.reduceat(v, ix, axis=0)
        start = np.maximum.accumulate(np.arange(len(ix)) * np.r_[True, demo[1:] != demo[:-1]])
        cumulative = np.concatenate([np.zeros_like(sums[:1]), sums.cumsum(0)])
        end = np.maximum(start, np.arange(len(ix)) - (mode == "lag"))
        return cumulative[end] - cumulative[start]

    cov = earlier(x[:, :, None] * x[:, None])
    slope = np.linalg.solve(cov + 0.5 * np.eye(x.shape[1]), earlier(x * target[:, None])[..., None])[..., 0]
    shift = (slope[g].clip(-0.5, 0.5) * x).sum(1)
    assert not shift[ix].any()
    return -shift if mode == "reverse" else shift


def main():
    d = development()[0]
    with np.load(BANK) as f:
        r, live, y = [f[k] for k in ("r", "live", "won")]
    p = load("sumacblend-strict-clock", r, "average")[0]
    flow = load("yarnflow-strict-clock", r, "relay_none")[0] @ LINK
    frame = d.iloc[r].reset_index(drop=True)
    z = stream(frame, live)
    demo = frame.iloc[z["first"]].groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    with np.load(path("strict", "full")) as f:
        np.testing.assert_array_equal(f["r"], r)
        law = enrich(f["pred"], live, 68)
    power = (law["held"] - law["lost"]) @ np.where(np.arange(10) < 5, 1.0, -1.0)
    rows = []
    for tag in ("online", "pooled", "lag", "damped", "reverse", "tactical"):
        shift = correction(z, demo, p, y, power, tag)
        cutoff = len(p) // 2
        future = z["group"] >= z["group"][cutoff]
        audit = correction(z, demo, p, np.where(future, 1 - y, y), power, tag)
        np.testing.assert_allclose(audit[: cutoff + 1], shift[: cutoff + 1], atol=1.0e-10)
        q = (p + shift.clip(-0.06, 0.06)).clip(flow[:, 3], 1 - flow[:, 2])
        for name, mask in dict(all=r >= 0, change=z["changed"], stable=~z["changed"]).items():
            a = ((p - y) ** 2)[mask]
            b = ((q - y) ** 2)[mask]
            rows.append(
                dict(model=tag, scope=name, n=len(a), base=a.mean(), score=b.mean(), **bootstrap(d, r[mask])(a - b))
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "redbudpolicy.csv", index=False, float_format="%.9f")
    print(df.query("scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
