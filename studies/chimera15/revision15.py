"""Measure whether five-second probability changes improve the forecast of the same round outcome."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from quietgate15 import gate
from swing15 import DEST, load_forecasts, weights


def windows(dev, h):
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    prev = dev.set_index(keys).index.get_indexer(dev.assign(seconds=dev.seconds - 5).set_index(keys).index)
    known = prev >= 0
    np.testing.assert_array_equal(h[prev[known], -1], h[:n][known, 6])
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(y[known], y[prev[known]])
    stable = ((h[:n, -1, :, 5] > 0) == (h[:n, 6, :, 5] > 0)).all(1) & known
    full = (h[:n, -1, :, 5] > 0).all(1) & known
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n]) & known
    assert not (quiet & ~full).any()
    return prev, dict(
        linked=known, changed=known & ~stable, stable=stable, ten=full, quiet=quiet, other=stable & ~quiet
    )


def main(transfer):
    from features14 import development

    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    prev, groups = windows(dev, h)
    suffix = "maps" if transfer else ""
    y = dev.win.to_numpy()
    models = {"candidate": m["candidate"]["win"][:, 1]}
    for name in ("paired", "snapshot", "unpaired"):
        models[name] = np.load(DEST / f"crossround{suffix}-{name}.npy").mean(0)
    rows = []
    for group, mask in groups.items():
        frame = dev[mask]
        wt = weights(frame)
        for name, p in models.items():
            old = p[prev[mask]]
            new = p[mask]
            truth = y[mask]
            change = new - old
            before = (old - truth) ** 2
            after = (new - truth) ** 2
            energy = wt @ (change**2)
            alignment = wt @ ((truth - old) * change)
            np.testing.assert_allclose(wt @ (before - after), 2 * alignment - energy)
            for label, value in [("current", new), ("half", old + 0.5 * change)]:
                loss = (truth - value) ** 2
                rows.append(
                    dict(
                        group=group,
                        windows=mask.sum(),
                        model=name,
                        recipe=label,
                        old=wt @ before,
                        current=wt @ after,
                        brier=wt @ loss,
                        energy=energy,
                        alignment=alignment,
                        **interval(frame, wt, before - loss),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[(table.recipe == "current")].round(6).to_string(index=False))
    table.to_csv(DEST / f"revision{suffix}.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
