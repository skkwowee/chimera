"""Half of each fitted full minus ablated probability on fixed references.

The ablations remove control-weighted emitter activity. These are not
listener reactions. References can already contain correlated event features.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, score, weights


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    check = pd.read_csv(OUT / "prefixdrop.csv")
    rows = []
    for split in ("teams", "maps"):
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        freeze = np.load(OUT / f"freezescore-{split}-local.npz")
        raw = np.load(OUT / f"prefixdrop-{split}-local.npz")
        refs = dict(
            incumbent=np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"],
            clock=patch["clock"],
            freeze_combined=np.clip(patch["combined"] + 0.5 * (freeze["freeze_weapons"] - freeze["both"]), 0, 1),
        )
        for variant in ("no_events", "no_steps", "no_shots"):
            delta = 0.5 * (raw["full"] - raw[variant])
            raw_gain = (raw[variant] - y) ** 2 - (raw["full"] - y) ** 2
            for name, ref in refs.items():
                preds = np.clip(ref + delta, 0, 1)
                loss = (y - preds) ** 2
                for i, fit in enumerate(("window", "flat", "decay")):
                    expected = check.query(
                        "split==@split and mode=='raw' and fit==@fit and variant==@variant"
                    ).gain.iloc[0]
                    np.testing.assert_allclose(w @ raw_gain[i], -expected, rtol=0, atol=1e-10)
                    p = preds[i]
                    gain = (ref - y) ** 2 - loss[i]
                    ll = np.log(np.where(y, p, 1 - p).clip(min=1e-7)) - np.log(np.where(y, ref, 1 - ref).clip(min=1e-7))
                    sensitivity = {}
                    for key in ("map", "series"):
                        g = d[key].to_numpy()
                        by = pd.Series(w * gain).groupby(g).sum()
                        kept = ~np.isin(g, by.nlargest(2).index)
                        sensitivity["omit_two_" + key] = np.average(gain[kept], weights=w[kept])
                    for j, label in enumerate(("window", "flat")):
                        for k, v in interval(d, w, loss[j] - loss[i]).items():
                            sensitivity[f"{label}_{k}"] = v
                    rows.append(
                        dict(
                            split=split,
                            reference=name,
                            ablation=variant,
                            fit=fit,
                            raw_gain=w @ raw_gain[i],
                            brier=w @ loss[i],
                            ece=score(p, y, w)["ece"],
                            logloss_gain=w @ ll,
                            mean_abs_shift=w @ abs(p - ref),
                            **interval(d, w, gain),
                            **sensitivity,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "eventmix.csv", index=False)


if __name__ == "__main__":
    main()
