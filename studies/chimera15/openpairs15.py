"""Can the correction separate rounds at the same time in the same replay half?"""

import numpy as np
import pandas as pd
from densemarks15 import views
from markshift15 import update
from openingaudit15 import variants
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from sixscene15 import change
from stackmark15 import inputs
from swing15 import DEST


def pairs(dev, keep):
    left, right = [], []
    for ix in dev.groupby(["series", "demo", "seconds", (dev["round"] - 1) // 12]).indices.values():
        rows = ix[keep[ix]]
        i, j = np.triu_indices(len(rows), 1)
        left.extend(rows[i])
        right.extend(rows[j])
    a, b = np.array(left), np.array(right)
    assert (dev["round"].to_numpy()[a] != dev["round"].to_numpy()[b]).all()
    return a, b


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, z = variants(d, h)
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    target = np.where(y < 3, y != 1, -1)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    a, b = pairs(dev, (count[:n] > 0) & (target[:n] >= 0))
    actual = target[a] - target[b]
    rows = []
    for split in ("teams", "maps"):
        delta = predict(d, state, {"mean": z["mean"][:, :4]}, count > 0, target, n, split, strength=np.sqrt(12) / 4)[
            "mean"
        ]
        for block, q in ref.items():
            before = change(q)
            after = change(update(q, delta, "change"))
            close = np.abs(before[a] - before[b]) <= 0.05
            for group, mask in (
                ("all", np.ones(len(a), bool)),
                ("close", close),
                ("quiet", quiet[a] & quiet[b]),
                ("quiet_close", quiet[a] & quiet[b] & close),
            ):
                keep = mask & (actual != 0)

                def hits(p, keep=keep):
                    return 0.5 + 0.5 * np.sign((p[a[keep]] - p[b[keep]]) * actual[keep])

                table = pd.DataFrame(
                    dict(
                        series=dev.series.to_numpy()[a[keep]], base=hits(before), updated=hits(after), shift=hits(delta)
                    )
                )
                grouped = table.groupby("series").mean()
                diff = (grouped.updated - grouped.base).to_numpy()
                boot = np.random.default_rng(15).choice(diff, (20000, len(diff))).mean(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        group=group,
                        total=mask.sum(),
                        discordant=keep.sum(),
                        series=len(grouped),
                        base=grouped.base.mean(),
                        updated=grouped.updated.mean(),
                        shift=grouped["shift"].mean(),
                        gain=diff.mean(),
                        lower=lo,
                        upper=hi,
                        improved=(diff > 0).sum(),
                    )
                )
    result = pd.DataFrame(rows)
    assert np.isfinite(result.select_dtypes("number")).all().all()
    print(result.round(6).to_string(index=False))
    result.to_csv(DEST / "openpairs.csv", index=False)


if __name__ == "__main__":
    main()
