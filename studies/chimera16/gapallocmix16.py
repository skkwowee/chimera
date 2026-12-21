"""Combine involvement-weighted movement with the projected kill forecast.
Use fixed shifts. Test whether both are useful on the same clock or only
on disjoint clocks. No estimated blending parameters. Development only.
"""

import numpy as np
import pandas as pd
from finalaudit16 import losses, metrics
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    sid = pd.factorize(d.series)[0]
    out = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gapconmix-{split}-all-local.npz") as a:
            r = a["r"]
            opening = np.zeros(len(d))
            opening[r] = logit(a["net_angles"]) - logit(a["net_balanced"])
        on = np.isin(np.arange(len(y)), r)
        with np.load(OUT / f"gapallocparts-{split}-uniform-local.npz") as a:
            motion = 0.08 * a["position"]
            full = 0.08 * a["all"]
            sensed = 0.08 * a["cues"]
        np.testing.assert_array_equal(opening[~on], 0)
        updates = dict(
            baseline=np.zeros_like(motion),
            opening=opening,
            position=motion,
            add=opening + motion,
            disjoint=opening + motion * (~on),
            only_overlap=opening + motion * on,
            all_add=opening + full,
            position_and_cues=opening + motion + sensed,
            disjoint_cues=opening + (motion + sensed) * (~on),
        )
        with np.load(OUT / f"gapallocparts-{split}-alternatives-local.npz") as a:
            updates.update({k: opening + 0.08 * a[k] for k in a.files})
        for name, p in references(split, y, w).items():
            costs = {k: losses(expit(logit(p) + signal), y) for k, signal in updates.items()}
            np.testing.assert_allclose(costs["baseline"], losses(p, y), atol=1e-12)
            np.testing.assert_allclose(
                costs["disjoint"] + costs["only_overlap"], costs["add"] + costs["opening"], atol=1e-12
            )
            for model, after in costs.items():
                brier, ll, ece, bias = metrics(w @ after)
                delta = costs["baseline"][:, 0] - after[:, 0]
                paired = interval(d, w, costs["opening"][:, 0] - after[:, 0])
                vs = interval(d, w, after[:, 0] - costs["position_and_cues"][:, 0])
                keep = ~np.isin(sid, np.argsort(np.bincount(sid, w * delta))[-2:])
                out.append(
                    dict(
                        split=split,
                        base=name,
                        model=model,
                        brier=brier,
                        logloss=ll,
                        ece=ece,
                        bias=bias,
                        **interval(d, w, delta),
                        omit_best_two=w[keep] @ delta[keep] / w[keep].sum(),
                        vs_opening=paired["gain"],
                        low=paired["lower"],
                        high=paired["upper"],
                        matched_gain=vs["gain"],
                        matched_low=vs["lower"],
                        matched_high=vs["upper"],
                    )
                )
    table = pd.DataFrame(out)
    table.to_csv(OUT / "gapallocmix.csv", index=False)
    print(table.query("base=='candidate'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
