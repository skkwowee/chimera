"""Landmark calibration includes coverage for opposing losses and repeated fire."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import BASE, LAW, OUT, PATH, SPLITS, bank, load, targets


def order(b):
    lag = np.where(b["alive"], b["lag"], 129)
    i = np.argsort(lag, axis=1, kind="stable")
    j = np.arange(len(i))[:, None]
    times = lag[j, i]
    gun = 5 * (1 - i // 5) + b["y"][j, i].argmax(2)
    valid = (times[:, 1] <= 128) & (times[:, 0] < times[:, 1]) & (times[:, 1] < times[:, 2])
    tie = (times[:, 1] <= 128) & ~valid
    return i, gun, times, valid, tie


def main():
    rows = []
    b, z, d, plan = load()
    _, _, count, both, reply = targets(b)
    i, gun, times, valid, tie = order(b)
    print(valid.sum(), tie.sum(), flush=True)
    with np.load(PATH) as a, np.load(LAW) as f, np.load(BASE) as c:
        for split in SPLITS:
            key = split + "_"
            pp = bank(a, f, c, key)
            for k, x in pp.items():
                for name, p, y in [
                    ("none", x[:, 21], count[:, 0]),
                    ("one", x[:, 22], count[:, 1]),
                    ("multi", x[:, 23], count[:, 2]),
                    ("both", x[:, 24], both),
                    ("reply", x[:, 28], reply[:, 3]),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            mode=k,
                            endpoint=name,
                            n=len(x),
                            forecast=p.mean(),
                            observed=y.mean(),
                            hits=y.sum(),
                        )
                    )
                if key + k in a:
                    for name, col, y in [("trade", 31, i[:, 1] == gun[:, 0]), ("streak", 32, gun[:, 1] == gun[:, 0])]:
                        obs = (valid & y)[~tie]
                        p = a[key + k][~tie, col]
                        rows.append(
                            dict(
                                split=split,
                                mode=k,
                                endpoint=name,
                                n=len(obs),
                                forecast=p.mean(),
                                observed=obs.mean(),
                                hits=obs.sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigocal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
