"""Epidote. Exploratory public survivor prices plus the fixed tactical
update after inspecting pistol-round errors. Use the inferred buy price
alone on pistol rounds. Compare separate first and later observations.
"""

import numpy as np
import pandas as pd
from epidoteprice16 import OUT, SPLITS, development, evaluate, first, load
from epidotevalue16 import features, forecast, outcomes, target
from scipy.special import expit, logit


def main():
    z = load()
    d = development()[0]
    r, j, _, x = features(d, z)
    y = outcomes(z, r, j)
    labels = target(z)
    frame = d.iloc[z["r"]].reset_index(drop=True)
    clock = z["r"] * 2 + z["side"]
    start = first(clock, z["tick"], np.zeros(len(frame)), np.ones(len(frame), bool))
    rows = []
    for s in SPLITS:
        p, _ = forecast(z, s, r, x, y, labels)
        with np.load(OUT / f"epidoteprice-{s}-next-local.npz") as a:
            for k in ("r", "tick", "side"):
                np.testing.assert_array_equal(a[k], z[k])
            np.testing.assert_allclose(a["inferred"], p["inferred"], atol=1e-8)
            v = {k: p[k] for k in ("inferred", "joint", "blend")}
            v["neutral"] = np.where(np.isin(frame["round"], [1, 13]), p["inferred"], p["joint"])
            v["shift"] = a["shift"]
            v["ledger"] = a["ledger"]
            for k in ("shift", "combined", "no_fate", "no_role", "no_clock", "motion", "blind", "parallel"):
                v["tactical" if k == "shift" else k] = expit(logit(v["neutral"]) + logit(a[k]) - logit(v["inferred"]))
            v["both"] = expit(logit(v["blend"]) + logit(a["shift"]) - logit(v["inferred"]))
        np.savez(OUT / f"epidoteblend-{s}-local.npz", r=z["r"], tick=z["tick"], side=z["side"], **v)
        tests = [(k, "tactical") for k in v if k != "tactical"] + [("blend", "both"), ("inferred", "both")]
        for key, ix in dict(
            all=np.arange(len(frame)), first=start, later=np.setdiff1d(np.arange(len(frame)), start)
        ).items():
            evaluate(
                rows,
                s,
                "friendly",
                key,
                frame.iloc[ix].reset_index(drop=True),
                z["win"][ix].astype(float),
                {k: a[ix] for k, a in v.items()},
                tests if key == "all" else tests[:6],
                np.ones(len(ix)),
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "epidoteblend.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='inferred' and model=='tactical'").to_string(index=False))


if __name__ == "__main__":
    main()
