"""Ablate individual ensemble members and retest fixed probability corrections."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    f = h[: len(dev), 6:]
    same = g["stable"] & (f[:, :, :, 5] == f[:, 0:1, :, 5]).all((1, 2)) & (f[:, :, 0, 13] == f[:, 0:1, 0, 13]).all(1)
    active = (f[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    tie = (active[:, 0] == active[:, 1]) & (active[:, 0] < 5) & (f[:, -1, 0, 13] == 0)
    order = np.argsort(dev.seconds.to_numpy())

    def smooth(base):
        v = base.copy()
        for i in order:
            if same[i]:
                assert prev[i] >= 0 and dev.seconds.iat[prev[i]] < dev.seconds.iat[i]
                v[i] = (v[i] + v[prev[i]]) / 2
        np.testing.assert_array_equal(v[~same], base[~same])
        return v

    def calibrated(raw):
        return raw**0.9 / (raw**0.9 + (1 - raw) ** 0.9)

    rows = []
    for split in ["teams", "maps"]:
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        names = ["now", "early", "pool", "tree"]
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        np.testing.assert_allclose(base, calibrated(np.mean([parts[k] for k in names], 0)), atol=1e-10)
        p = {"base": base}
        for k in names:
            p["omit_" + k] = calibrated(np.mean([parts[j] for j in names if j != k], 0))
        p["pool_only"] = calibrated(parts["pool"])
        p["ties"] = np.where(tie, 0.25 + 0.5 * base, base)
        p["smooth"] = smooth(base)
        p["both"] = smooth(p["ties"])
        pairs = [("base", k) for k in p]
        np.savez(OUT / f"ablate-{split}-local.npz", **p)
        for sample, fdata in dict(all=dev, stable=dev[g["stable"]], changed=dev[g["changed"]]).items():
            ix = fdata.index.to_numpy()
            w = weights(fdata)
            y = fdata.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(fdata, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 54 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "ablate.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
