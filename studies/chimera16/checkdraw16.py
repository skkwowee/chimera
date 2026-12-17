"""Score first damage, previously unlinked pairs and winner adjustments."""

import numpy as np
import pandas as pd
from convert16 import product
from firstrike16 import I, J, labels
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    y = labels(live[:, I] & live[:, J])[:n].astype(float)
    s = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -1]
    free = ~(s[:, I, J] | s[:, J, I])
    r, e = np.where(y[:, :-1] == 1)
    print(
        "Unique hits, no link, victim spotted another",
        len(r),
        free[r, e].sum(),
        (s[r, J[e]].sum(1) > s[r, J[e], I[e]]).sum(),
    )
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"draw-{split}-local.npz"))
        parts = dict(np.load(OUT / f"drawparts-{split}-local.npz"))
        data.update(parts)
        data["direct"] = np.load(OUT / f"firstrike-{split}-local.npz")["direct"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        z = np.load(OUT / f"conversion-{split}-local.npz")["social"]
        value = z[..., 1] * effect[:, J] + z[..., 2] * effect[:, I]
        old = np.load(OUT / f"convert-{split}-local.npz")
        errors = {}
        for key, p in data.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            q = p[:, :-1]
            forecast = np.clip(old["timing"] + ((q - product(q)) * value).sum(1), 0, 1)
            if key == "direct":
                np.testing.assert_allclose(forecast, old["social_only"], atol=1e-12)
            diff = (q - y[:, :-1]) * free
            errors[key] = dict(
                pair=((p - y) ** 2).sum(1), unlinked=(diff**2).sum(1) + diff.sum(1) ** 2, winner=(forecast - win) ** 2
            )
            if key == "motion":
                ece = score(forecast, win, w)["ece"]
        for ref in parts:
            for task, b in errors["state"].items():
                a = errors[ref][task]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe="state",
                        control=ref,
                        brier=w @ b,
                        reference=w @ a,
                        **interval(dev, w, a - b),
                    )
                )
        for ref in ("state", "rotated", "reverse", "direct", "inc"):
            for task, b in errors["motion"].items():
                if ref == "inc" and task != "winner":
                    continue
                a = (old["inc"] - win) ** 2 if ref == "inc" else errors[ref][task]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe="motion",
                        control=ref,
                        brier=w @ b,
                        reference=w @ a,
                        ece=ece if task == "winner" else None,
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t.split == "maps"].round(8).to_string(index=False))
    t.to_csv(OUT / "draw.csv", index=False)


if __name__ == "__main__":
    main()
