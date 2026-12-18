"""Project torso exposure with 125 ms displacement instead of 500 ms displacement."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from projectray16 import project


def fast(d, h, z):
    # project() consumes a pair of frames. Supply a half-second-equivalent velocity.
    x = h[:, -2:].copy()
    ok = (z[:, -2:, :, 5] > 0).all(1)
    step = (z[:, -1, :, :2] - z[:, -2, :, :2]) * 4
    x[:, 0, :, :2] = np.where(ok[..., None], x[:, 1, :, :2] - step, x[:, 0, :, :2])
    return project(d, x)


def main():
    d, h, _, _ = development()
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    np.save(OUT / "fineray-local.npy", fast(d, h, z))
    n = len(load_forecasts()[0])
    d = d.iloc[:n]
    x = h[:n, -3:-1]
    old = project(d, x)
    new = fast(d, x, z[:n, :-4])
    side = np.arange(10) // 5
    live = h[:n, -1, :, 5] > 0
    use = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, :, :, :, 0]
    target = sight[:, -1]
    rows = []
    for name, m in dict(all=use, blocked=use & ~sight[:, -2], open=use & sight[:, -2]).items():
        for key, v in dict(
            still=sight[:, -2], half=old[..., 0, 1], eighth=new[..., 0, 1], reverse=new[..., 1, 1]
        ).items():
            rows.append(
                dict(
                    scope=name,
                    model=key,
                    n=m.sum(),
                    positive=(target & m).sum(),
                    correct_open=(target & v & m).sum(),
                    false_open=(~target & v & m).sum(),
                    errors=((target != v) & m).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "fineray.csv", index=False)


if __name__ == "__main__":
    main()
