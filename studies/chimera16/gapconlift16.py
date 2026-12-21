"""Apply the learned round-odds difference from gapconmix to each
held full replay. Update only at a projected opening. No coefficient
fit on the evaluated series. Compare with keeping the event rate but removing
its direction and with a smaller direct round-feature update.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    series = pd.factorize(d.series)[0]
    rows = []
    for split in ("teams", "maps"):
        refs = references(split, y, w)
        for scope in ("all", "quiet"):
            with np.load(OUT / f"gapconmix-{split}-{scope}-local.npz") as a:
                r = a["r"]
                odds = {k: logit(a[k]) for k in a.files if k != "r"}
            assert np.diff(r).min() > 0 and (r < len(d)).all()
            assert all(np.isfinite(v).all() for v in odds.values())
            # Hold the scenario model and predicted event mass fixed.
            # Transfer only the change from resolving the two sides.
            odds["direction_only"] = odds["state"] + odds["net_angles"] - odds["net_balanced"]
            for name, ref in refs.items():
                losses = {}
                for key, v in odds.items():
                    q = ref.copy()
                    q[r] = expit(logit(ref[r]) + (v - odds["state"]))
                    losses[key] = (q - y) ** 2
                np.testing.assert_allclose(losses["state"], (ref - y) ** 2, atol=1e-14)
                for key, loss in losses.items():
                    gain = losses["state"] - loss
                    values = np.bincount(series, w * gain)
                    keep = ~np.isin(series, np.argsort(values)[-2:])
                    vs = interval(d, w, losses["net_balanced"] - loss)
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            base=name,
                            model=key,
                            updates=len(r),
                            brier=w @ loss,
                            **interval(d, w, gain),
                            omit_best_two=w[keep] @ gain[keep] / w[keep].sum(),
                            vs_balanced=vs["gain"],
                            low=vs["lower"],
                            high=vs["upper"],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconlift.csv", index=False)
    print(
        out.query("scope=='all' and base=='candidate' and model in ['net_angles','net_balanced','small_direct']")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
