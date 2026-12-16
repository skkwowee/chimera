"""Compare projections with relative facing when players turn or remain stationary."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from pairfuture15 import labels
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    n = len(dev)
    lab = labels(h, prev)[:n]
    i, a, b = np.nonzero(lab >= 0)
    t = lab[i, a, b]
    v = h[i, -1, b, :2] - h[i, -3, b, :2]
    angle = np.deg2rad(h[i, -1, b, 3])
    speed = np.linalg.norm(v, axis=1)
    along = (v[:, 0] * np.cos(angle) + v[:, 1] * np.sin(angle)) / speed.clip(min=1)
    categories = dict(
        all=np.ones(len(i), bool),
        slow=speed < 40,
        aligned=(speed >= 40) & (along >= 0.7),
        across=(speed >= 40) & (along < 0.7),
    )
    assert np.all(sum(list(categories.values())[1:]) == 1)
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:

        def report(task, side, subset, count, old, new, split=split):
            for group, mask in [("all", count > 0), ("quiet", (count > 0) & groups["quiet"][:n])]:
                frame = dev[mask]
                wt = weights(frame)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        side=side,
                        subset=subset,
                        group=group,
                        windows=len(frame),
                        observations=count[mask].sum(),
                        reference=wt @ old[mask],
                        brier=wt @ new[mask],
                        **interval(frame, wt, old[mask] - new[mask]),
                    )
                )

        prefixes = ["pairproject" + suffix, "pairlook" + suffix]
        win = [np.load(DEST / f"{p}-moving.npy").mean(0) for p in prefixes]
        report("winner", "both", "all", np.ones(n, int), *[(v - dev.win.to_numpy()) ** 2 for v in win])
        prob = [np.load(DEST / f"{p}-local-moving.npy")[i, a, b].astype(float) for p in prefixes]
        for task, m in [("four", 4), ("active", 3)]:
            loss = [((v[:, :m] / v[:, :m].sum(1, keepdims=True) - np.eye(4)[t, :m]) ** 2).sum(1) for v in prob]
            for side, keep in [("team", a // 5 == b // 5), ("opponents", a // 5 != b // 5)]:
                for subset, flag in categories.items():
                    valid = keep & flag & (t < m)
                    ix = i[valid]
                    count = np.bincount(ix, minlength=n)
                    report(
                        task,
                        side,
                        subset,
                        count,
                        *[np.bincount(ix, weights=z[valid], minlength=n) / count.clip(min=1) for z in loss],
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "pairturn.csv", index=False)
    print(
        table.query("task=='winner' or (group=='quiet' and task=='active' and side=='team')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
