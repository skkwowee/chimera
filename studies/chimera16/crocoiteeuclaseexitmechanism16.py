"""Outcome audit only. Did a killer actually get away from a surviving observer?"""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoiteeuclaseexitnet16 import GRID
from crocoitephenakiteroll16 import RAW, RAY


def main():
    rows = []
    with np.load(GRID) as a, np.load(RAY) as c, np.load(RAW) as b:
        q, j, u, v, y = a["q"], a["j"], a["u"], a["v"], a["y"]
        np.testing.assert_array_equal(a["s"], c["s"])
        seen = c["seen"]
        start = seen[q, 4 * j, :, u]
        watch = np.take_along_axis(start, v, axis=1)
        np.testing.assert_array_equal(watch, a["x"][:, :, 59] > 0)
        end = 4 * j + 8
        live = b["x"][q, end, :, 5] > 0
        survive = np.take_along_axis(live, v, axis=1)
        access = np.take_along_axis(c["line"][q, end, :, u], v, axis=1)
        killed = a["pair"][:, :, 6] > 0
        assert not np.any(survive & killed)
        frag = y[:, 0] > 0
        exit = y[:, 8] > 0
        extra = (watch & ~killed).any(1)
        left = (watch & survive).any(1)
        ray = (watch & survive & access).any(1)
        kinds = dict(
            unseen=~watch.any(1),
            only_victim=watch.any(1) & ~extra,
            others_dead=extra & ~left,
            dead_actor=left & (y[:, 10] > 0),
            blocked=left & ~ray & (y[:, 10] == 0),
            clear=ray,
        )
        assert np.all(sum(kinds.values()) == 1)
        for name, mask in dict(
            all=frag,
            overlap=a["overlap"] >= 2,
            other=a["overlap"] < 2,
            exposed=watch.any(1),
            early=a["kill"] <= 32,
            late=a["kill"] > 32,
            **kinds,
        ).items():
            m = frag & mask
            rows.append(
                dict(
                    group=name,
                    reads=m.sum(),
                    rounds=len(np.unique(q[m])),
                    exit=exit[m].sum(),
                    held=y[m, 9].sum(),
                    dead=y[m, 10].sum(),
                    hurt=y[m, 11].sum(),
                    trade=y[m, 6].sum(),
                    loss=y[m, 2].mean(),
                    exit_from_live=(exit & m & left).sum(),
                    exit_blocked=(exit & m & left & ~ray).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitmechanism.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
