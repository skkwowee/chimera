"""How often is upcoming enemy fire damage near an already active burn origin?"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts


def main():
    n = len(load_forecasts()[0])
    _, h, _, _ = development()
    state = np.load(OUT / "burnstate-local.npy")[:n]
    types = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:n, I, J]
    live = h[:n, -1, J, 5] > 0
    active = state[:, I, 2] > 0
    distance = np.linalg.norm(h[:n, -1, J, :3] - state[:, I, 3:], axis=2)
    rows = []
    for kind in [1, 2]:
        lag = types[:, :, kind]
        age = state[:, I, kind - 1]
        groups = dict(all=live, recent=age > 0, within_second=(age > 0) & (age <= 64), older=age > 64)
        if kind == 2:
            groups.update(
                active=active,
                near=active & (distance < 175),
                middle=active & (distance >= 175) & (distance < 350),
                far=active & (distance >= 350),
            )
        for key, flag in groups.items():
            m = flag & live
            for t in [32, 128]:
                y = (lag > 0) & (lag <= t)
                assert not (y & ~live).any()
                rows.append(
                    dict(
                        kind=kind,
                        group=key,
                        ticks=t,
                        links=m.sum(),
                        damage=(m & y).sum(),
                        rate=y[m].mean(),
                        share=m[y].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "burnrange.csv", index=False)


if __name__ == "__main__":
    main()
