"""Hold the chance of an untraded kill and the three scenario values fixed.
Swap only the estimate of which side would benefit, including estimates of
which side deals firearm damage first. Also vary only the event rate.
Results cover all scored replay times, with one vote per pair at each
opening. No future labels enter either mixture or selection of pairs.
"""

import numpy as np
import pandas as pd
from gapconvalue16 import index
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def setup(split):
    with np.load(OUT / f"gapconsequence-{split}-local.npz") as f:
        keys = index(f)
        idx, rev, counts = np.unique(f["r"], return_inverse=True, return_counts=True)
        risks = {k: f[k][:, 1:].sum(1) for k in f.files if k.startswith(("net_", "kill_"))}
        sides = {k: f[k][:, 1] / v for k, v in risks.items()}
    with np.load(OUT / f"gapconscenarios-{split}-local.npz") as f:
        np.testing.assert_array_equal(keys, index(f))
        values = f["net"]
    assert np.isfinite(values).all()
    for profile, prefix, fields in [
        (
            "gappairside",
            "first_",
            ["geometry", "sight_fire", "steps", "wrong_listener", "forward", "reverse", "lanes_no_steps"],
        ),
        ("gapreadyfirst", "weapon_", ["now", "history", "peer"]),
    ]:
        with np.load(OUT / f"{profile}-{split}-local.npz") as f:
            full = index(f)
            a = np.searchsorted(full, keys)
            np.testing.assert_array_equal(full[a], keys)
            for k in fields:
                sides[prefix + k] = f[k][a]

    def pool(x):
        return np.bincount(rev, weights=x) / counts

    def odds(rate, side):
        assert ((side >= 0) & (side <= 1)).all() and ((rate >= 0) & (rate <= 1)).all()
        neutral = (1 - rate) * values[:, 0] + rate * values[:, 1:].mean(1)
        pred = neutral + rate * (side - 0.5) * (values[:, 1] - values[:, 2])
        return logit(pool(pred)) - logit(pool(neutral))

    anchor = "net_angles"
    rate = risks[anchor]
    side = sides[anchor]
    sides["reverse_side"] = 1 - side
    sides["balanced"] = np.full_like(side, 0.5)
    shifts = {k: odds(rate, v) for k, v in sides.items()}
    for k in ["net_geometry", "net_personal", "net_near", "net_team", "net_chain"]:
        shifts["rate_" + k] = odds(risks[k], side)
    shifts["constant_rate"] = odds(np.full_like(side, 0.2), side)
    with np.load(OUT / f"gapconmix-{split}-all-local.npz") as f:
        np.testing.assert_array_equal(idx, f["r"])
        np.testing.assert_allclose(
            shifts[anchor], logit(f["net_angles"]) - logit(f["net_balanced"]), atol=1e-12, rtol=0
        )
    return idx, shifts


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    rows = []
    for split in ["teams", "maps"]:
        idx, shifts = setup(split)
        for name, ref in references(split, y, w).items():
            loss = {}
            for k, s in shifts.items():
                q = ref.copy()
                q[idx] = expit(logit(ref[idx]) + s)
                loss[k] = (q - y) ** 2
            np.testing.assert_allclose(loss["balanced"], (ref - y) ** 2, atol=1e-14)
            for k, err in loss.items():
                row = dict(split=split, base=name, model=k, brier=w @ err, **interval(d, w, loss["balanced"] - err))
                for label, ctrl in [
                    ("anchor", "net_angles"),
                    ("geometry", "net_geometry"),
                    ("first", "weapon_history"),
                ]:
                    vs = interval(d, w, loss[ctrl] - err)
                    row.update({label + "_" + a: b for a, b in vs.items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconsource.csv", index=False)
    print(
        out.query("base=='candidate'")
        .pivot(index="model", columns="split", values=["gain", "anchor_gain", "anchor_lower", "anchor_upper"])
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    main()
