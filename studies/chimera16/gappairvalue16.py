"""Do held-out pair forecasts move round odds in the right direction?

Estimate the expected difference in the number of distinct T-first and
CT-first damaging pairs in three seconds. Linearity of expectation needs no
independence between pairs. Fixed 0.1 probability scale from gapadvantage16
applied to the change in expected count, clipped to valid round probabilities.
These screens do not estimate a causal effect or learn on held outcomes.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights


def shifts(split):
    z = np.load(OUT / f"gaplanes-{split}-local.npz")
    u = np.load(OUT / f"gappairside-{split}-local.npz")
    ready = np.load(OUT / f"gapreadyfirst-{split}-local.npz")
    for key in ("r", "i", "j"):
        np.testing.assert_array_equal(z[key], ready[key])
        np.testing.assert_array_equal(z[key], u[key])
    r = z["r"]
    base, p, rev = z["base"], z["forward"], z["reverse"]
    aim, see, step, forward, reverse = [2 * u[k] - 1 for k in ("geometry", "sight_fire", "steps", "forward", "reverse")]
    delta = dict(
        pair_rate=(p - base) * aim,
        sight_fire=p * (see - aim),
        steps=p * (step - see),
        lane_direction=p * (forward - step),
        full=p * forward - base * aim,
        reversal=rev * reverse - base * aim,
        rates_only_reverse=(rev - base) * aim,
        wrong_listener=p * 2 * (u["wrong_listener"] - u["sight_fire"]),
        full_no_steps=p * (2 * u["lanes_no_steps"] - 1) - base * aim,
        project_only=p * forward - base * step,
        ready_now=2 * p * (ready["now"] - u["forward"]),
        ready_history=2 * p * (ready["history"] - u["forward"]),
        ready_peer=2 * p * (ready["peer"] - u["forward"]),
        combined=p * (2 * ready["history"] - 1) - base * aim,
    )
    parts = ["pair_rate", "sight_fire", "steps", "lane_direction"]
    np.testing.assert_allclose(sum(delta[k] for k in parts), delta["full"], atol=1e-12)
    np.testing.assert_allclose(delta["full"] + delta["ready_history"], delta["combined"], atol=1e-12)
    q = z["quiet_forward"]
    for scope, mask in [("all", r >= 0), ("projected", q), ("other", ~q)]:
        yield scope, {k: np.bincount(r[mask], v[mask], minlength=r.max() + 1) for k, v in delta.items()}


def main():
    dev = load_forecasts()[0]
    w = weights(dev)
    y = dev.win.to_numpy()
    g = pd.factorize(dev.series)[0]
    rows = []
    for split in ("teams", "maps"):
        refs = references(split, y, w)
        for scope, signals in shifts(split):
            for ref, p in refs.items():
                changes = {}
                for k, v in signals.items():
                    new = np.clip(p + 0.1 * v, 0, 1)
                    changes[k] = (p - y) ** 2 - (new - y) ** 2
                for k, v in signals.items():
                    change = changes[k]
                    comparator = dict(
                        full="reversal",
                        pair_rate="rates_only_reverse",
                        steps="wrong_listener",
                        ready_history="ready_peer",
                    ).get(k)
                    versus = interval(dev, w, change - changes[comparator]) if comparator else {}
                    values = np.bincount(g, w * change)
                    keep = ~np.isin(g, np.argsort(values)[-2:])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            reference=ref,
                            model=k,
                            windows=(v != 0).sum(),
                            abs_shift=w @ np.abs(0.1 * v),
                            brier=w @ ((p - y) ** 2) - w @ change,
                            **interval(dev, w, change),
                            omit_best_two=w[keep] @ change[keep] / w[keep].sum(),
                            control_gain=versus.get("gain"),
                            control_low=versus.get("lower"),
                            control_high=versus.get("upper"),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gappairvalue.csv", index=False)
    print(out.query("reference=='candidate' and scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
