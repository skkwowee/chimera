"""Evaluate a fixed 115-second clock constraint on scored preplant events."""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts
from order16 import interval, weights


def main():
    d = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(d)] > 0)
    f = d.iloc[ix].reset_index(drop=True)
    stop = round_limits(f) / 64
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    w = weights(f)
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"planthorizon-{split}-local.npz")
        for s in (5, 10, 20, 40):
            fixed = f.seconds.to_numpy() + s >= 115
            lab = np.select([delay <= s, stop <= s], [1, 2], default=0)
            assert (lab[fixed] != 0).all()
            p, e = data[f"p{s}"], data[f"e{s}"]
            raw = np.c_[1 - p - e, p, e]
            adj = raw.copy()
            adj[fixed, 0] = 0
            adj /= adj.sum(1, keepdims=True)
            for key, cols in dict(all=[0, 1, 2], plant=[1], end=[2]).items():
                target = np.eye(3)[lab][:, cols]
                before = ((raw[:, cols] - target) ** 2).sum(1)
                after = ((adj[:, cols] - target) ** 2).sum(1)
                rows.append(
                    dict(
                        split=split,
                        seconds=s,
                        task=key,
                        affected=fixed.sum(),
                        before=w @ before,
                        after=w @ after,
                        **interval(f, w, before - after),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "horizonlimit.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
