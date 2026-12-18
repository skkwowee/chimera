"""Split winner corrections into first-event frequency and conditional direction."""

import numpy as np
import pandas as pd
from angleloss16 import OUT, interval, load_forecasts, score, side, weights


def main():
    dev = load_forecasts()[0]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("maps", "teams"):
        z = np.load(OUT / f"angleloss-{split}-local.npz")
        value = np.load(OUT / f"replyduel-{split}-local.npz")["value"]
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for control in ("state", "duel"):
            old = side(z[control])
            new = side(z["separate"])

            def mix(freq, odds):
                mass = freq[:, 1:].sum(1)
                direction = odds[:, 1:] / odds[:, 1:].sum(1, keepdims=True).clip(min=1e-25)
                return np.c_[freq[:, 0], mass[:, None] * direction]

            freq = mix(new, old)
            direction = mix(old, new)
            frequency = 0.5 * (freq - old + new - direction)
            change = 0.5 * (direction - old + new - freq)
            np.testing.assert_allclose(frequency + change, new - old, atol=1e-9)
            for name, diff in dict(frequency=frequency, direction=change, total=new - old).items():
                p = (ref + 0.5 * (diff * value).sum(1)).clip(0, 1)
                loss = (ref - y) ** 2
                newloss = (p - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        control=control,
                        component=name,
                        baseline=w @ loss,
                        brier=w @ newloss,
                        ece=score(p, y, w)["ece"],
                        mean_abs=w @ abs(p - ref),
                        **interval(dev, w, loss - newloss),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "anglepart.csv", index=False)


if __name__ == "__main__":
    main()
