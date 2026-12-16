"""Measure whether the next five seconds of quiet play add information about the winner."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, m = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    a = d.iloc[:n]
    idx = a.set_index(keys).index.get_indexer(a.assign(seconds=a.seconds + 5).set_index(keys).index)
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    np.testing.assert_array_equal(h[i, -1], h[j, 6])
    np.testing.assert_array_equal(a.fold.to_numpy()[i], a.fold.to_numpy()[j])
    np.testing.assert_array_equal(a.win.to_numpy()[i], a.win.to_numpy()[j])
    hp = h[j, 6:, :, 5]
    stable = ((hp > 0) == (hp[:, :1] > 0)).all((1, 2))
    unchanged = (hp == hp[:, :1]).all((1, 2))
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")[j, 6:, :, 0]
    quiet = unchanged & ~flags.any((1, 2)) & (h[j, 6:, 0, 13] == h[j, 6:7, 0, 13]).all(1)
    live = hp[:, -1] > 0
    dist = np.linalg.norm(h[j, -1, :, :3] - h[j, 6, :, :3], axis=-1)
    mobile = ((dist >= 500) & live).reshape(-1, 2, 5).sum(2)
    held = ((dist <= 100) & live).reshape(-1, 2, 5).sum(2)
    mixed = ((mobile >= 2) & (held >= 1)).any(1)
    p = m["candidate"]["win"][:, 1]
    truth = a.win.to_numpy()[j]
    assert p.shape == (n,) and np.isfinite(p).all()
    rows = []
    for label, mask in (
        ("linked", np.ones(len(i), bool)),
        ("stable", stable),
        ("same_hp", unchanged),
        ("same_hp_unflagged", unchanged & ~flags.any((1, 2))),
        ("objective_changed", unchanged & ~flags.any((1, 2)) & ~quiet),
        ("quiet", quiet),
        ("quiet_ten", quiet & live.all(1)),
        ("quiet_mixed", quiet & mixed),
        ("quiet_other", quiet & ~mixed),
    ):
        frame = dev.iloc[j[mask]]
        w = weights(frame)
        before = p[i[mask]]
        after = p[j[mask]]
        y = truth[mask]
        ref = (before - y) ** 2
        for key, pred in (("new", after), ("half", (before + after) / 2)):
            loss = (pred - y) ** 2
            by = pd.Series(w * (ref - loss)).groupby(frame["map"].to_numpy()).sum()
            rows.append(
                dict(
                    group=label,
                    recipe=key,
                    n=len(frame),
                    maps=(by > 0).sum(),
                    before=w @ ref,
                    brier=w @ loss,
                    mean_abs_shift=w @ abs(pred - before),
                    **interval(frame, w, ref - loss),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "quietvalue.csv", index=False)


if __name__ == "__main__":
    main()
