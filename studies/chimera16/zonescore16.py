"""Evaluate paired neural changes on the incumbent, including stable rosters and carriers."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    exact = "--exact" in sys.argv
    profile = "zoneexact" if exact else "zoneactor"
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -5:]
    valid = np.load(OUT / "priorzone-local.npz")["source"][:n] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -5:, :, 0]
    live = h[..., 5] > 0
    stable = valid & (inv == inv[:, -1:]).all((1, 2)) & (live == live[:, -1:]).all((1, 2))
    rows = []
    for split in ("maps", "teams"):
        raw = np.load(OUT / f"{profile}-{split}-parts.npz")
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        p = {}
        for key in raw.files:
            x = (parts["now"] + parts["early"] + parts["tree"] + raw[key].mean(0, dtype=float)) / 4
            p[key] = x**0.9 / (x**0.9 + (1 - x) ** 0.9)
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        for name, mask in [("all", np.ones(n, bool)), ("active", valid), ("stable", stable)]:
            frame = dev[mask]
            w = weights(frame)
            y = frame.win.to_numpy()
            for key in raw.files:
                if key == "person":
                    continue
                b = inc[mask]
                q = np.clip(b + (p["person"] - p[key])[mask], 0, 1)
                rows.append(
                    dict(
                        split=split,
                        sample=name,
                        control=key,
                        windows=len(frame),
                        brier=w @ ((q - y) ** 2),
                        reference=w @ ((b - y) ** 2),
                        ece=score(q, y, w)["ece"],
                        **interval(frame, w, (b - y) ** 2 - (q - y) ** 2),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table["sample"] != "active"].to_string(index=False))
    table.to_csv(OUT / f"{profile}score.csv", index=False)


if __name__ == "__main__":
    main()
