"""Check whether prefix reweighting adds to exploratory clock/gear forecasts."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, score, weights


def main():
    d = load_forecasts()[0]
    w = weights(d)
    y = d.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        raw = np.load(OUT / f"freezescore-{split}-local.npz")
        prefix = np.load(OUT / f"prefixfit-{split}-local.npz")
        base = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        for name in ("clock", "combined"):
            for freeze in (False, True):
                ref = patch[name]
                if freeze:
                    ref = np.clip(ref + 0.5 * (raw["freeze_weapons"] - raw["both"]), 0, 1)
                for fit in ("first8", "decay", "flat"):
                    p = np.clip(ref + 0.5 * (prefix[fit] - base), 0, 1)
                    loss = (p - y) ** 2
                    gain = (ref - y) ** 2 - loss

                    def omit(key, gain=gain):
                        by = pd.Series(w * gain).groupby(d[key].to_numpy()).sum()
                        keep = ~d[key].isin(by.nlargest(2).index).to_numpy()
                        return np.average(gain[keep], weights=w[keep])

                    rows.append(
                        dict(
                            split=split,
                            reference=name,
                            freeze=freeze,
                            fit=fit,
                            brier=w @ loss,
                            ece=score(p, y, w)["ece"],
                            omit_maps=omit("map"),
                            omit_series=omit("series"),
                            **interval(d, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    check = pd.read_csv(OUT / "prefixfit.csv")
    for _s in ("teams", "maps"):
        for _fit in ("first8", "decay", "flat"):
            np.testing.assert_allclose(
                out.query("split==@_s and reference=='clock' and not freeze and fit==@_fit").brier,
                check.query("split==@_s and reference=='window' and fit==@_fit").brier,
                atol=1e-10,
                rtol=0,
            )
    out.to_csv(OUT / "prefixmix.csv", index=False)
    print(out[out.freeze & (out.reference == "combined")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
