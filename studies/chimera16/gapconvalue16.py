"""Can forecasts of untraded losses improve full-round probabilities?

Sum changes in expected T-minus-CT kill count over projected pairs. As in
gappairvalue16, add 0.1 per expected net kill to a fixed forecast. No
refitting or labels in the correction. Compare against the same formula
using the previously fitted three-second pair damage models. Development
only. Intervals resample series with the held predictions fixed.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights


def index(z):
    key = 25 * z["r"] + 5 * z["i"] + z["j"] - 5
    assert (np.diff(key) > 0).all()
    return key


def forecasts(split):
    z = np.load(OUT / f"gapconsequence-{split}-local.npz")
    key = index(z)
    with np.load(OUT / f"gaplanes-{split}-local.npz") as lanes:
        all_keys = index(lanes)
        ix = np.searchsorted(all_keys, key)
        np.testing.assert_array_equal(all_keys[ix], key)
        np.testing.assert_array_equal(lanes["quiet_forward"][ix], z["quiet"])
        probability = lanes["forward"][ix]
    with np.load(OUT / f"gapreadyfirst-{split}-local.npz") as ready:
        np.testing.assert_array_equal(index(ready)[ix], key)
        damage = probability * (2 * ready["history"][ix] - 1)
    signals = {}
    for k in z.files:
        if k.startswith(("kill_", "net_")):
            p = z[k]
            np.testing.assert_allclose(p.sum(1), 1)
            signals[k] = p[:, 1] - p[:, 2]
    return z["r"], z["quiet"], dict(damage=damage, **signals)


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    g = pd.factorize(d.series)[0]
    comparisons = [
        ("kill_team", "damage"),
        ("net_team", "damage"),
        ("net_chain", "damage"),
        ("net_chain", "kill_team"),
        ("net_chain", "net_count"),
        ("net_team", "net_personal"),
        ("net_near", "net_personal"),
        ("net_angles", "net_near"),
        ("net_team", "net_wrong"),
        ("net_team", "net_reverse"),
        ("net_team", "net_geometry"),
        ("net_chain", "net_geometry"),
        ("net_chain", "net_team"),
        ("kill_team", "kill_personal"),
        ("net_near", "net_counts"),
    ]
    rows = []
    for split in ("teams", "maps"):
        r, q, signals = forecasts(split)
        refs = references(split, y, w)
        for scope, keep in dict(projected=r >= 0, quiet=q).items():
            pooled = {k: np.bincount(r[keep], v[keep], minlength=len(d)) for k, v in signals.items()}
            used = np.bincount(r[keep], minlength=len(d)) > 0
            for key, ctrl in comparisons:
                shift = 0.1 * (pooled[key] - pooled[ctrl])
                assert not shift[~used].any()
                for name, p in refs.items():
                    new = (p + shift).clip(0, 1)
                    change = (p - y) ** 2 - (new - y) ** 2
                    value = np.bincount(g, w * change)
                    mask = ~np.isin(g, np.argsort(value)[-2:])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            base=name,
                            model=key,
                            control=ctrl,
                            affected=used.sum(),
                            mean_abs=w @ abs(new - p),
                            brier=w @ ((new - y) ** 2),
                            **interval(d, w, change),
                            omit_best_two=w[mask] @ change[mask] / w[mask].sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconvalue.csv", index=False)
    print(out.query("base=='candidate' and scope=='projected' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
