"""Offline spectator calls on routine strict development pauses.

First qualifying clock per round and list. Late forecasts count every
early first kill as a miss. The first kill must have a unique ordered
firearm pair. Delayed trade additionally needs a subsequent trade on
the opener inside 128 ticks and before the five-second cutoff. All
lead times end at the opening kill. Lists can overlap. No player advice.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, I, J
from leanwarn16 import bounds
from oaknet16 import read
from reednet16 import FIGHT, RESPONSE
from tarnwave16 import path as nav
from umberpeek16 import path


def main():
    z = read()
    use = z["strict_test"].any(0)
    r = z["r"][use]
    d = development()[0].iloc[r].reset_index(drop=True)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        slot = f["pos"][use, 0]
        tick = f["delay"][use, 0]
    early = (slot < 50) & (tick < 64)
    late = (slot < 50) & ~early
    rows = []

    def add(model, task, score, good, cuts):
        for cut in cuts:
            ids = np.flatnonzero(score >= cut)
            if len(ids) < 1:
                continue
            order = ids[np.argsort(r[ids], kind="stable")]
            k = order[np.unique(seq[order], return_index=True)[1]]
            assert np.unique(seq[k]).size == len(k)
            wins = k[good[k]]
            lo, hi = bounds(good[k], d.series.to_numpy()[k])
            rows.append(
                dict(
                    model=model,
                    task=task,
                    cut=cut,
                    eligible=len(np.unique(seq)),
                    n=len(k),
                    hits=len(wins),
                    false=len(k) - len(wins),
                    forecast=score[k].mean(),
                    observed=good[k].mean(),
                    low=lo,
                    high=hi,
                    median=np.median(tick[wins]) / 64 if wins.size else np.nan,
                    two=(tick[wins] >= 128).sum(),
                    early=early[k].sum(),
                )
            )

    for k, file in [
        ("nav", nav("strict", "nav")),
        ("drive", path("strict", "drive")),
        ("blend", OUT / "umbereval-strict-local.npz"),
    ]:
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            p = f["first" if k == "blend" else "p260"].astype(float)
        add(k, "any", p.sum((1, 2)), slot < 50, [0.4, 0.5, 0.6])
        q = p[:, 2:].sum(1)
        add(k, "late", q.sum(1), late, [0.3, 0.4, 0.5])
        for who, actor in [("victim", J), ("shooter", I)]:
            v = q @ np.eye(10)[actor]
            add(k, who, v.max(1), late & (v.argmax(1) == actor[slot.clip(max=49)]), [0.10, 0.15, 0.20])
        add(k, "pair", q.max(1), late & (q.argmax(1) == slot), [0.05, 0.10, 0.15])
        with np.load(OUT / "umbereval-strict-local.npz") as f:
            law = f[k]
        code = z["code"][use]
        for name, mask in [("trade", RESPONSE == 2), ("fall", FIGHT >= 3)]:
            select = (np.arange(29) >= 15) & mask
            np.testing.assert_array_equal(select[code], late & mask[code])
            add(k, name, law @ select, select[code], [0.03, 0.05, 0.075])
    pd.DataFrame(rows).to_csv(OUT / "umbercall.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
