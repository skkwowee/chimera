"""Paired support contrasts, including windows without recent firing or damage."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, load_forecasts
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].any(1)
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -1].any((1, 2))
    quiet = ~fire & ~damage
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    side = np.arange(10) // 5
    common = ((view & (side[:, None] != side)).sum(1) >= 2).any(1)
    rows = []
    table = pd.read_csv(OUT / "sharedsight.csv")
    old = pd.read_csv(OUT / "coverroles.csv")
    for split in ("teams", "maps"):
        p = {}
        base = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        for item in table[(table.split == split) & (table.pair == "actual")].itertuples():
            shift = np.load(OUT / f"sharedsight-{split}-{item.mode}-local.npz")["change"]
            p[item.mode] = np.clip(base + shift.sum(1), 0, 1)
            np.testing.assert_allclose(w @ ((p[item.mode] - y) ** 2), item.brier, atol=1e-12, rtol=0)
            if item.mode in ("support", "omit"):
                name = "support" if item.mode == "support" else "drop_ally_sees_victim"
                ref = old[(old.split == split) & (old.pair == "actual") & (old["mode"] == name)].brier.item()
                np.testing.assert_allclose(ref, item.brier, atol=1e-12, rtol=0)
        for a, b in (
            ("support", "omit"),
            ("common", "omit"),
            ("alone", "omit"),
            ("support", "matched"),
            ("support", "rotate"),
            ("separate", "support"),
            ("acquisition", "support"),
            ("persistence", "support"),
            ("persistence", "shift_persistence"),
        ):
            delta = (p[b] - y) ** 2 - (p[a] - y) ** 2
            rank = np.argsort(-abs(p[b] - p[a]))
            rows.append(
                dict(
                    split=split,
                    model=a,
                    control=b,
                    quiet_windows=quiet.sum(),
                    quiet_contribution=w[quiet] @ delta[quiet],
                    shared_windows=common.sum(),
                    shared_contribution=w[common] @ delta[common],
                    outside_top10=w[rank[10:]] @ delta[rank[10:]],
                    **interval(dev, w, delta),
                )
            )
    t = pd.DataFrame(rows)
    print(t[t.split == "maps"].to_string(index=False))
    t.to_csv(OUT / "sharedcontrast.csv", index=False)


if __name__ == "__main__":
    main()
