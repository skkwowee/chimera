"""Identify the victim conditional on a known first-loss side, for diagnosis only."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    when = np.load(OUT / "outcomes-local.npz")["when"][:n]
    t = np.where(when > 0, when, 999)
    ix = np.flatnonzero((t == t.min(1, keepdims=True)).sum(1) == 1)
    who = t[ix].argmin(1)
    side = who // 5
    y = np.eye(5)[who % 5]
    frame = dev.iloc[ix]
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        for profile in ("duelreact", "duelinjury"):
            data = np.load(OUT / f"{profile}-{split}-local.npz")
            loss = {}
            for k, x in data.items():
                pairs = x[ix, 1 - side].reshape(-1, 5, 5)
                p = np.where(side[:, None] == 0, pairs.sum(2), pairs.sum(1))
                p /= p.sum(1, keepdims=True)
                assert np.isfinite(p).all()
                loss[k] = ((p - y) ** 2).sum(1)
            for k, a in loss.items():
                if k == "actual":
                    continue
                b = loss["actual"]
                rows.append(
                    dict(
                        profile=profile,
                        split=split,
                        windows=len(ix),
                        control=k,
                        reference=w @ a,
                        brier=w @ b,
                        **interval(frame, w, a - b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "duelvictim.csv", index=False)


if __name__ == "__main__":
    main()
