"""Player-level directional choices conditional on strong lateral
gunfire proxies. No restriction on whether a future turn occurs."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseshot16 import FILE, data, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    calibration = []
    with np.load(FILE) as a:
        s = a["s"]
        q = a["q"]
        b, make = data(z)
        np.testing.assert_array_equal(q, b["q"])
        proxy = make("shot")[:, 0, -5::2]
        idx = np.arange(len(q))
        strongest = proxy[idx, np.argmax(abs(proxy), 1)]
        loud = abs(strongest) > 0.25
        hidden = ~a["covered"]
        y = a["y"][:, :, 3]
        j = (strongest < 0).astype(int)
        masks = dict(lateral=loud, hidden=loud & hidden, seen=loud & ~hidden, quiet=~loud)
        groups = units(dict(r=z["r"][s]), q, masks)
        for split in ("strict", "teams", "maps"):
            pp = {
                k: a[split + "_" + k][:, :, 3].astype(float)
                for k in ("shot", "mute", "wrong", "unsigned", "opener", "exclude", "hidden", "seen", "stale")
            }
            for name, mask in masks.items():
                for mode, p in pp.items():
                    calibration.append(
                        dict(
                            split=split,
                            scope=name,
                            mode=mode,
                            n=mask.sum(),
                            toward=y[idx, j][mask].mean(),
                            away=y[idx, 1 - j][mask].mean(),
                            predicted=p[idx, j][mask].mean(),
                            opposite=p[idx, 1 - j][mask].mean(),
                        )
                    )

            def loss(p, y=y, j=j, idx=idx):
                e = p - y
                return np.c_[e[idx, j] ** 2, e[idx, 1 - j] ** 2, (e[:, 0] - e[:, 1]) ** 2, 1 - y[idx, p.argmax(1)]]

            score(
                rows,
                d,
                groups,
                split,
                "turn",
                {k: loss(p) for k, p in pp.items()},
                ["toward", "away", "direction", "miss"],
                "shot",
            )
    for k, table in (("focus", rows), ("frequency", calibration)):
        pd.DataFrame(table).to_csv(OUT / f"crocoiteeuclase{k}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
