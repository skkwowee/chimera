"""Compare defenders at the same cutoff, matching current distance and kit possession."""

import numpy as np
import pandas as pd
from allocate16 import design
from history16 import DEST, OUT, development, load_forecasts
from retakerisk16 import features, labels


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    keep, live, kits, state, raw = design(h)
    y = labels(d, h, keep)
    x = features(h, live, kits, raw)
    clock = np.load(DEST / "clock_local.npy")
    dist = np.linalg.norm(h[:, -1, 5:, :3] - clock[:, None, 1:], axis=-1)
    progress = x["own"][..., -3] * 400
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -5:]
    seen = sight[:, :, 5:, :5].any((1, 3))
    exposed = sight[:, :, :5, 5:].any((1, 2))
    route = x["full"][..., -4] > 0
    paired = live[:, :, None] & live[:, None, :] & keep[:, None, None]
    paired[len(dev) :] = False
    paired &= clock[:, 0, None, None] >= 2
    r, i, j = np.where(paired)
    rows = []
    for key, signal, gap in [
        ("progress", progress, 150),
        ("saw", seen.astype(int), 1),
        ("exposed", exposed.astype(int), 1),
        ("route", route.astype(int), 1),
    ]:
        select = signal[r, i] - signal[r, j] >= gap
        for match in ("all", "distance", "kit", "motion"):
            if match == "distance":
                select &= np.abs(dist[r, i] - dist[r, j]) <= 300
            if match == "kit":
                select &= kits[r, i] == kits[r, j]
            if match == "motion":
                if key == "progress":
                    break
                select &= np.abs(progress[r, i] - progress[r, j]) <= 100
            a, b = y[r[select], i[select]], y[r[select], j[select]]
            row = dict(
                signal=key,
                match=match,
                pairs=len(a),
                windows=np.unique(r[select]).size,
                series=dev.series.iloc[r[select]].nunique(),
            )
            for k, name in enumerate(["advance", "withdraw", "other", "dead", "missing"]):
                row[name] = int((a == k).sum())
                row["peer_" + name] = int((b == k).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "retakepairs.csv", index=False)


if __name__ == "__main__":
    main()
