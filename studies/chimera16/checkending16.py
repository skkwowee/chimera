"""Audit predicted five-second round endings separately from missing future visits."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, target = development()
    n = len(dev)
    nxt, _ = outcomes(d, h, first=True)
    linked = nxt[:n] >= 0
    ended = target[:n] >= 3
    other = ~(linked | ended)
    assert not (linked & ended).any()
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(target[:n][ended] - 3, y[ended])
    w = weights(dev)
    rows = []
    for split in ["teams", "maps"]:
        old = np.load(OUT / f"race-{split}-local.npz")
        if "--baseline" in sys.argv:
            p = old["mix_person"]
            q = old["base"]
            end = np.zeros(n)
        else:
            raw = np.load(OUT / f"ending-{split}-local.npy")
            end = raw[..., 3:].sum(2).mean(0, dtype=float)
            a = np.load(OUT / f"ending-{split}-parts.npz")
            b = np.load(OUT / f"race-{split}-parts.npz")
            np.testing.assert_allclose(a["empty"], b["empty"], atol=1e-5)
            for key in ["person", "peer", "event"]:
                np.testing.assert_allclose(a[key], raw[..., 4] + raw[..., :3].sum(2) * b[key], atol=1e-5)
            p = np.load(OUT / f"ending-{split}-local.npz")["mix_person"]
            q = old["mix_person"]
        gain = (q - y) ** 2 - (p - y) ** 2
        for group, m in dict(all=np.ones(n, bool), linked=linked, ended=ended, other=other).items():
            local = w * m / (w @ m)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    windows=m.sum(),
                    mass=w @ m,
                    observed_end=local @ ended,
                    predicted_end=local @ end,
                    end_brier=local @ (end - ended) ** 2,
                    brier=local @ (p - y) ** 2,
                    reference=local @ (q - y) ** 2,
                    **interval(dev, w, gain * m),
                )
            )
        np.testing.assert_allclose(sum(r["gain"] for r in rows[-3:]), rows[-4]["gain"], atol=1e-10)
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    if "--baseline" not in sys.argv:
        report.to_csv(OUT / "endingaudit.csv", index=False)


if __name__ == "__main__":
    main()
