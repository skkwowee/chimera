"""Paired sensitivity of the exploratory opening equipment rule."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit
from weightbuy16 import gear


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    h = development()[1][:n, -1]
    pre = h[:, 0, 13] == 0
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n]
    w = weights(dev)
    op = gear(f[:, 0, :, 0], f[:, 0, :, 2])[0] >= 1000
    later = gear(f[:, 1, :, 0], f[:, 1, :, 2])[0] >= 1000
    now = gear(h[:, :, 5], h[:, :, 7])[0] >= 1000
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        mix = np.load(OUT / f"weightmix-{split}-local.npz")
        raw = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        series = np.clip(q + 0.5 * (mix["series"] - raw), 0, 1)
        candidate = np.where(pre & op, series, q)
        for name, control in dict(
            current=np.where(now, series, q),
            later=np.where(later, series, q),
            shuffle=np.where(op, np.clip(q + 0.5 * (mix["joint_shuffle"] - raw), 0, 1), q),
            offset=np.where(op, expit(logit(q.clip(1e-7, 1 - 1e-7)) + 0.025), q),
            clock=q,
        ).items():
            control = np.where(pre, control, q)
            gain = (control - y) ** 2 - (candidate - y) ** 2
            mask = abs(control - candidate) > 1e-12
            rows.append(
                dict(
                    split=split,
                    control=name,
                    windows=mask.sum(),
                    rounds=len(dev[mask].drop_duplicates(["series", "demo", "round"])),
                    **interval(dev, w, gain),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "gatecompare.csv", index=False)


if __name__ == "__main__":
    main()
