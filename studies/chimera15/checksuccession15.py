"""Verify the auxiliary forecast, teammate assignment and shared team forecast."""

import sys

import numpy as np
import pandas as pd
from checkduration15 import main as score
from checksubstitute15 import interval
from quietgate15 import gate
from succession15 import MODES, targets
from swing15 import DEST, load_forecasts, weights
from transitions15 import shuffled
from transitions15 import targets as link


def main(prefix, target_fn=targets, modes=MODES, expected=(3174, 1392)):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    _, idx = link(d, h, r)
    lab = target_fn(h, idx)
    active = h[:, -1, :, 5] > 0
    np.testing.assert_array_equal(lab[..., 0] >= 0, active & (idx[:, None] >= 0))
    np.testing.assert_array_equal(shuffled(lab).reshape(-1, 5, 2).sum(1), lab.reshape(-1, 5, 2).sum(1))
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    eligible = quiet & (idx[:n] >= 0)
    if expected is not None:
        np.testing.assert_array_equal(lab[:n][eligible].sum((0, 1)), expected)
    a, b = np.triu_indices(10, 1)
    same = a // 5 == b // 5
    a, b = a[same], b[same]
    step = np.linalg.norm(h[:n, -1, :, :3] - h[:n, -3, :, :3], axis=2)
    route = r[:n, -1, :, 2] * 1500
    matched = (abs(step[:, a] - step[:, b]) <= 50) & (abs(route[:, a] - route[:, b]) <= 150)
    if "--test" in sys.argv:
        print("Linked outcomes, active masks and within-team shuffle passed")
        return
    rows = []
    for k, key in enumerate(modes[::2]):
        y = lab[:n, :, k]
        valid = y >= 0
        p = []
        for mode in (key + "peer", key):
            z = np.load(DEST / f"{prefix}-aux-{mode}.npy")
            assert z.shape == (6, n, 10) and z.min() >= 0 and z.max() <= 1
            p.append(z.mean(0))
        for group, mask in (("all", valid.any(1)), ("quiet", eligible)):
            subset = dev[mask]
            w = weights(subset)
            ref, new = [(((v[mask] - y[mask]) ** 2) * valid[mask]).sum(1) / valid[mask].sum(1) for v in p]
            rows.append(
                dict(
                    target=key,
                    group=group,
                    metric="brier",
                    windows=mask.sum(),
                    count=valid[mask].sum(),
                    reference=w @ ref,
                    score=w @ new,
                    **interval(subset, w, ref - new),
                )
            )
        diff = (y[:, a] != y[:, b]) & valid[:, a] & valid[:, b]
        for group, keep in (("all", diff), ("matched", diff & matched)):
            mask = keep.any(1)
            subset = dev[mask]
            w = weights(subset)
            hits = []
            for v in p:
                sign = np.sign((v[:, a] - v[:, b]) * (y[:, a] - y[:, b]))
                hits.append((((sign + 1) / 2) * keep).sum(1)[mask] / keep.sum(1)[mask])
            ref, new = hits
            rows.append(
                dict(
                    target=key,
                    group=group,
                    metric="assignment",
                    windows=mask.sum(),
                    count=keep.sum(),
                    reference=w @ ref,
                    score=w @ new,
                    **interval(subset, w, new - ref),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_player.csv", index=False)
    score(prefix, modes, list(zip(modes[1::2], modes[::2], strict=True)))


if __name__ == "__main__":
    main("successionmaps" if "--maps" in sys.argv else "succession")
