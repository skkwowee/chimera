"""Hold the direction mixture and log-odds shift fixed when comparing training schedules."""

import numpy as np
import pandas as pd
from adapt15 import MODES
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import offset, summary
from sixscene15 import predictions, update
from swing15 import DEST, load_forecasts


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    lead = update(construct(ref)["both"], predictions())
    mass = lead[:, [0, 2]].sum(1)
    valid = np.isin(y, [0, 2])
    baseline = ref["direction"][:, 1].astype(float)
    original = np.load(DEST / "refit.npz")["side"]
    np.testing.assert_allclose(
        np.load(DEST / "adapt-marginal.npy"), np.load(DEST / "refitscene-marginal.npy"), rtol=0, atol=1e-6
    )
    models = {}
    rows = []
    with np.load(DEST / "adapt.npz") as z:
        assert set(z.files) == set(MODES)
        print("Scratch max difference", np.abs(z["scratch"] - original).max())
        np.testing.assert_allclose(z["scratch"], original, rtol=0, atol=1e-5)
        for key in MODES:
            a = z[key]
            assert a.shape == (6, len(d)) and np.all((a >= 0) & (a <= 1))
            raw = a.mean(0)
            prob = offset(0.75 * baseline + 0.25 * raw, 0.15)
            models[key] = raw[valid]
            models[key + "_blend"] = prob[valid]
            out = lead.copy()
            out[:, 0] = mass * (1 - prob)
            out[:, 2] = mass * prob
            if key == "scratch":
                np.testing.assert_allclose(out, lead, atol=1e-6)
            else:
                rows.append(summary(d, y, {**ref, "endpoint": lead}, out).assign(recipe=key))
    tables = []
    for suffix in ["", "_blend"]:
        test = {key: models[key + suffix] for key in MODES}
        tables.append(contrasts(d[valid], (y[valid] == 2).astype(int), test, "scratch").assign(blended=bool(suffix)))
    table = pd.concat(tables, ignore_index=True)
    endpoints = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "adapt_direction.csv", index=False)
    endpoints.to_csv(DEST / "adapt_endpoint.csv", index=False)
    print(
        table[["recipe", "blended", "brier", "gain", "lower", "upper", "improved", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )
    print(endpoints[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
