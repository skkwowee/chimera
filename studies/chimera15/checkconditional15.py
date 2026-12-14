"""Compare direction losses against the matched and leading models."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from conditional15 import MODES
from integrate15 import summary
from sceneblend15 import main as blend
from sixscene15 import predictions, update
from swing15 import DEST, load_forecasts


def main():
    blend("conditional")
    d, y, m = load_forecasts()
    ref = m["candidate"]
    lead = update(construct(ref)["both"], predictions())
    use = np.isin(y, [0, 2])
    mass = lead[:, [0, 2]].sum(1)
    control = lead[:, 2] / mass
    side = {"leading": control}
    rows = []
    for key in ("marginal", *MODES):
        prefix = "scene" if key == "marginal" else "conditional"
        q = np.load(DEST / f"{prefix}-{key}.npy").mean(0)
        side[key] = q[:, 2] / (q[:, 0] + q[:, 2])
        prob = 0.75 * control + 0.25 * side[key]
        side[key + "_quarter"] = prob
        out = lead.copy()
        out[:, 0] = mass * (1 - prob)
        out[:, 2] = mass * prob
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(out[:, 0] + out[:, 2], mass)
        rows.append(summary(d, y, {**ref, "endpoint": lead}, out).assign(recipe=key))
    models = {key: p[use] for key, p in side.items()}
    table = pd.concat(
        [contrasts(d[use], (y[use] == 2).astype(int), models, k).assign(reference=k) for k in ["leading", "marginal"]],
        ignore_index=True,
    )
    result = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "conditional_direction.csv", index=False)
    result.to_csv(DEST / "conditional_direction_endpoint.csv", index=False)
    print(
        table.query("reference=='leading'")[["recipe", "brier", "gain", "lower", "upper", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )
    print(result[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
