"""Exploratory formation adjustment. Thresholds informed by development residuals."""

import numpy as np
import pandas as pd
from formrange16 import features
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    cache = np.load(OUT / "focuswall-local.npz")
    r, j = cache["r"], cache["j"]
    x = features(h, r, j)

    def sides(v):
        return np.bincount(r * 2 + j // 5, weights=v, minlength=len(d) * 2).reshape(-1, 2)[:n]

    counts = sides(np.ones(len(r)))
    pre = h[:n, -1, 0, 13] == 0
    active = pre & (counts.sum(1) > 0)
    dead = ((h[:n, -5, :, 5] > 0) & (h[:n, -1, :, 5] <= 0)).any(1)
    loss = (h[:n, -2, :, 5] > h[:n, -1, :, 5]).any(1)
    only = active & (counts.sum(1) == 1)

    def contrast(z):
        return (z[:, 0] - z[:, 1]) * pre

    signals = {"presence": contrast((counts > 0).astype(float))}
    for name in ("ray1000", "ray1500", "ray2000", "ray3000", "isotropic", "opposite", "nearest"):
        avg = sides(x[name]) / counts.clip(min=1)
        signals[name] = contrast((counts > 0) * (2 * (avg >= 0.5) - 1))
        if name == "ray2000":
            signals["smooth"] = contrast((counts > 0) * (2 * avg - 1))
    rows = []
    for split in ("teams", "maps"):
        for ref in ("incumbent", "pressure_mean"):
            p = np.load(OUT / f"territorymix-{split}-local.npz")[ref].astype(float)
            for key, s in signals.items():
                for size in (0.01, 0.025, 0.05):
                    q = np.clip(p + size * s, 0, 1)
                    gain = (p - y) ** 2 - (q - y) ** 2
                    assert not gain[~active].any()
                    rows.append(
                        dict(
                            split=split,
                            reference=ref,
                            signal=key,
                            size=size,
                            changed=(q != p).sum(),
                            brier=w @ (q - y) ** 2,
                            ece=score(q, y, w)["ece"],
                            logloss=-w @ np.log(np.where(y, q, 1 - q).clip(1e-7)),
                            only=w @ (gain * only),
                            multiple=w @ (gain * ~only),
                            recent_death=w @ (gain * dead),
                            no_death=w @ (gain * ~dead),
                            no_damage=w @ (gain * ~loss),
                            **interval(dev, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formrule.csv", index=False)
    print(out.query("reference=='incumbent' and size==.025").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
