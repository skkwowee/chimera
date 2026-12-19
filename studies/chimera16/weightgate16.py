"""Post-hoc localization of series weighting versus a simple T-side offset. Development only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from scipy.special import expit, logit
from weightbuy16 import gear


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n]
    op = gear(f[:, 0, :, 0], f[:, 0, :, 2])[0]
    current = gear(h[:, :, 5], h[:, :, 7])[0]
    pre = h[:, 0, 13] == 0
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        fits = np.load(OUT / f"weightmix-{split}-local.npz")
        for name, gate in dict(
            opening=op >= 1000, current=current >= 1000, control=op <= -1000, small=op >= 500
        ).items():
            mask = pre & gate
            for model in ["series", "map_within", "joint_within", "joint_shuffle", "offset"]:
                if model == "offset":
                    p = np.where(mask, expit(logit(ref.clip(1e-7, 1 - 1e-7)) + 0.025), ref)
                else:
                    p = np.where(mask, np.clip(ref + 0.5 * (fits[model] - old), 0, 1), ref)
                loss = (y - p) ** 2
                gain = (y - ref) ** 2 - loss

                def omit(col, gain=gain):
                    by = pd.Series(w * gain).groupby(dev[col].to_numpy()).sum()
                    keep = ~dev[col].isin(by.nlargest(2).index).to_numpy()
                    return np.average(gain[keep], weights=w[keep])

                rows.append(
                    dict(
                        split=split,
                        gate=name,
                        model=model,
                        windows=mask.sum(),
                        brier=w @ loss,
                        ece=score(p, y, w)["ece"],
                        shift=np.average(p[mask] - ref[mask], weights=w[mask]),
                        omit_series=omit("series"),
                        omit_maps=omit("map"),
                        **interval(dev, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "weightgate.csv", index=False)


if __name__ == "__main__":
    main()
