"""Compare incremental first damage forecasts and conditional round changes."""

import numpy as np
import pandas as pd
from convert16 import I, J, interval, score, weights
from firstrike16 import labels
from history16 import OUT, development, load_forecasts


def main(profile="allybearing", name="bearingscore", comparisons=None):
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    target = labels(valid, 320)[:n]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"{profile}-{split}-local.npz"))
        q["memory"] = np.load(OUT / f"sightmemory-{split}-local.npz")["memory"]
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        z = np.load(OUT / f"reaction-{split}-local.npz")["conditional"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        value = (z[..., 1] + z[..., 3]) * effect[:, J] + z[..., 2] * effect[:, I]
        for p in q.values():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~valid[:n]].max() < 1e-8
        for ref, key in comparisons or [
            ("memory", "cue"),
            ("cue", "after"),
            ("before", "after"),
            ("swap", "after"),
            ("memory", "after"),
        ]:
            a, b = q[ref], q[key]
            pred = np.clip(inc + ((b[:, :50] - a[:, :50]) * value).sum(1), 0, 1)
            for task, l, r in [
                ("damage", ((a - target) ** 2).sum(1), ((b - target) ** 2).sum(1)),
                ("winner", (inc - y) ** 2, (pred - y) ** 2),
            ]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        model=key,
                        reference=w @ l,
                        brier=w @ r,
                        ece=score(pred, y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, l - r),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{name}.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
