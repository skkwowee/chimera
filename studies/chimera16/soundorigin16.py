"""Separate observed health transitions from co-occurring nonstep demo events."""

import numpy as np
import pandas as pd
from contactorder16 import evaluate
from history16 import OUT, load_forecasts
from noiseorder16 import main, make, past


def builder(h, state, full):
    gun, cues = make(h)
    base = np.c_[past(h, state, full)["history"], gun, cues["range"], cues["response"]]
    ev = np.load(OUT / "demosound-local.npz")["events"]
    dev = load_forecasts()[0]
    n = len(dev)
    x = h[:, -9:]
    hit = np.diff(x[..., 5], axis=1) < 0
    died = hit & (x[:, 1:, :, 5] <= 0)
    takeoff = (x[:, 1:, :, 12] > 0) & (x[:, :-1, :, 12] == 0)
    other = ev[..., 0, 0] > 0
    step = ev[..., 1, 0] > 0
    radii = ev[..., 0, 2]
    rows = []
    for radius in np.unique(radii[:n][other[:n]]):
        a, b, c = np.where(other[:n] & (radii[:n] == radius))
        rows.append(
            dict(
                radius=radius,
                bins=len(a),
                series=dev.series.iloc[a].nunique(),
                hp_loss=hit[a, b, c].sum(),
                death=died[a, b, c].sum(),
                jump=takeoff[a, b, c].sum(),
                step=step[a, b, c].sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "soundoriginbins.csv", index=False)

    def count(flag):
        return flag[:, -4:].reshape(len(h), 4, 2, 5).mean((1, 3))

    control = np.c_[base, count(hit), count(died), count(takeoff)]
    clean = other & ~(hit | takeoff)
    return dict(
        control=control,
        step=np.c_[control, count(step)],
        nonstep=np.c_[control, count(other)],
        clean=np.c_[control, count(clean)],
        combined=np.c_[control, count(clean), count(step)],
    )


if __name__ == "__main__":
    main(builder, "soundorigin")
    for split in ("teams", "maps"):
        path = OUT / f"soundorigin-{split}-local.npz"
        p = dict(np.load(path))
        p["gun"] = np.load(OUT / f"noiseorder-{split}-local.npz")["response"]
        np.savez(path, **p)
    evaluate(
        "soundorigin",
        [
            ("gun", "control"),
            ("control", "step"),
            ("control", "nonstep"),
            ("control", "clean"),
            ("clean", "combined"),
            ("counts", "combined"),
        ],
    )
