"""Match prospective victims by health, bidirectional sight and pre-aim. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldkillinfluence16 import OUT, main, prepare, select, setup, trigger
from worldkillpermute16 import permute


def wrap(d, mid, log, old, new, delay, r, q, tick, *args, past, records):
    series = d.iloc[r].series.to_numpy()
    return prepare(
        d, mid, log, old, new, delay, r, q, tick, *args, past=past, extension=partial(attach, series, records, delay)
    )


def attach(series, records, delay, features, context, new, killer, shots, u, i, j):
    geom = features["reaction"][:, 17:20]
    hp = new[u, j, 5]
    assert ((hp >= 1) & (hp <= 100) & (hp == hp.astype(int))).all()
    vis = (geom[:, 0] > 0).astype(int) + 2 * (geom[:, 1] > 0)
    band = ((hp - 1) // 25).astype(int)
    aim = np.digitize(geom[:, 2], np.exp(-np.array([30, 10]) / 16))
    codes = dict(
        free=np.zeros_like(vis),
        sight=vis,
        hp=band,
        both=4 * band + vis,
        exact=4 * hp.astype(int) + vis,
        aim=3 * (4 * band + vis) + aim,
    )

    def audit(*args):
        for scope, code in codes.items():
            permute(records, delay, *args, match=(scope, code, series))

    return setup(series, [], features, context, new, killer, shots, u, i, j, audit=audit)


if __name__ == "__main__":
    records = []
    for delay in [8, 16]:
        main(
            partial(
                trigger,
                landmark=partial(
                    select, delay=delay, extension=partial(wrap, records=records), with_middle=True, with_past=True
                ),
                output=f"worldkillmatchswap{delay}",
            ),
            edges=True,
        )
    pd.DataFrame(records).to_csv(OUT / "worldkillmatchswap16_matched.csv", index=False, float_format="%.10f")
