"""First defuse within eight seconds, separated by attacker survival at the tap."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtaprisk16 import OUT, attempt, data, objective, store, test


def outcome(which, a, i, r):
    _, y = attempt(512, a, i, r)
    with np.load(OUT / "fuseclock-local.npz") as z:
        live = z["contact"][np.searchsorted(z["r"], r)].astype(bool)
    parts = dict(live=y * live, eliminated=y * ~live)
    np.testing.assert_array_equal(parts["live"] + parts["eliminated"], y)
    print(which, parts[which].sum(), flush=True)
    return which, parts[which]


def features(meta, a, i, pose, alive, base):
    z = objective(a, i, pose, alive, base)
    full = z["coverage"]
    assert full.shape[1] == 16
    z["move"] = full[:, :12]
    z["sight"] = np.c_[z["distance"], full[:, 12:]]
    z["wrong_sight"] = np.c_[z["fake_distance"], z["shuffle"][:, 12:]]
    z["wrong_move"] = z["shuffle"][:, :12]
    del z["clock"], z["control"]
    return z, [
        ("distance", "tuned"),
        ("distance", "fake_distance"),
        ("coverage", "distance"),
        ("coverage", "shuffle"),
        ("move", "distance"),
        ("move", "wrong_move"),
        ("sight", "distance"),
        ("sight", "wrong_sight"),
        ("coverage", "move"),
    ]


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows, stats = [], []
    with np.load(store("land")) as a:
        for which in ("live", "eliminated"):
            part, info = [], []
            for lag in (0, 16):
                test(
                    a, b, d, src, n, lag, part, info, custom=features, outcome=partial(outcome, which), smoothing=0.002
                )
            rows.extend(dict(target=which, **row) for row in part)
            stats.extend(dict(target=which, **row) for row in info)
    for name, values in [("tapsplit", rows), ("tapsplitstats", stats)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
