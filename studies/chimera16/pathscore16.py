"""Separate early and later hit risk and score on top of the support adjustment."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid, 192)
    early = labels(valid, 64)[:n]
    total = labels(valid, 192)[:n]
    w = weights(dev)
    y = dev.win.to_numpy()
    records = []
    for split in ("teams", "maps"):
        incumbent = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        base = np.clip(incumbent + np.load(OUT / f"covervalue-{split}-support-local.npz")["change"].sum(1), 0, 1)
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][:, :100].reshape(n, 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - incumbent[:, None]
        data = []
        for stage in ("early", "late"):
            z = dict(np.load(OUT / f"projecthit-{stage}-{split}-local.npz"))
            z.update(dict(np.load(OUT / f"pathhit-{stage}-{split}-local.npz")))
            data.append(z)
        start, late = data
        for stage in ("early", "late", "both"):
            forecasts = {}
            damage = {}
            for mode in ("speed", "forward", "straight", "grid", "reverse"):
                a = start["forward" if stage == "late" else mode]
                b = late["speed" if stage == "early" else mode]
                p = a[:, :50] + a[:, -1, None] * b[:, :50]
                np.testing.assert_allclose(p.sum(1) + a[:, -1] * b[:, -1], 1, atol=1e-6)
                ref = start["speed"][:, :50] + start["speed"][:, -1, None] * late["speed"][:, :50]
                forecasts[mode] = np.clip(base + ((p - ref) * effect).sum(1), 0, 1)
                if stage == "early":
                    damage[mode] = ((a - early) ** 2).sum(1)
                elif stage == "late":
                    damage[mode] = ((b - total) ** 2).sum(1)
                else:
                    damage[mode] = ((np.column_stack([p, 1 - p.sum(1)]) - total) ** 2).sum(1)
            if stage == "early":
                old = pd.read_csv(OUT / "projectmix.csv")
                goal = old[(old.split == split) & (old["mode"] == "forward") & (old.control == "all")].brier.item()
                np.testing.assert_allclose(w @ ((forecasts["forward"] - y) ** 2), goal, atol=1e-9, rtol=0)
            forecasts["incumbent"] = incumbent
            for task in ("damage", "round"):
                use = (early[:, -1] == 1) if stage == "late" and task == "damage" else np.ones(n, bool)
                frame = dev[use]
                wt = weights(frame)
                for control in ("speed", "straight", "forward", "reverse", "incumbent"):
                    if task == "damage" and control == "incumbent":
                        continue
                    loss = damage if task == "damage" else {k: (p - y) ** 2 for k, p in forecasts.items()}
                    a, b = loss["grid"][use], loss[control][use]
                    records.append(
                        dict(
                            split=split,
                            stage=stage,
                            task=task,
                            control=control,
                            brier=wt @ a,
                            reference=wt @ b,
                            ece=score(forecasts["grid"], y, w)["ece"] if task == "round" else np.nan,
                            **interval(frame, wt, b - a),
                        )
                    )
    table = pd.DataFrame(records)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "pathscore.csv", index=False)


if __name__ == "__main__":
    main()
