"""Zunyite. Hold direct event mass and redistribute with the sequence.

After inspecting the original comparisons, reverse the test and
retain direct totals per side or globally with sequence shares.
Also try equal blends and rotation within living teammates. No tuned
coefficients. Primary exploratory strict first allied follow-up vs
direct at its own team totals. Development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from lazulitescore16 import OUT, SPLIT, brier, record, setup
from zunyitefire16 import TASK, Relay, decode, design, objective, read, run, target
from zunyitefit16 import cohorts, forecasts


def main():
    bank = {s: {} for s in SPLIT}

    def save(b, s, k, p):
        if k == "relay" and s == "strict":
            np.testing.assert_allclose(p, forecasts(b, "fire"), atol=8.0e-6, rtol=0)
        bank[s][k] = p.astype(float)

    run(Relay, target, objective, decode, ("relay", "direct"), (), design, save, short=True)
    _, b, u, frame, use = setup()
    y = read(b)["y"].astype(float)
    use = cohorts(b, use)
    keep = b["live"]
    peer = rotate(keep)

    def share(p, reference, groups):
        w = p.reshape(len(p), groups, -1)
        total = w.sum(2, keepdims=True)
        mask = keep.reshape(w.shape)
        uniform = mask / mask.sum(2, keepdims=True).clip(1)
        w = np.where(total > 0, w / total.clip(1.0e-15), uniform)
        out = w * reference.reshape(w.shape).sum(2, keepdims=True)
        np.testing.assert_allclose(out.sum(2), reference.reshape(w.shape).sum(2), atol=1.0e-8)
        return out.reshape(reference.shape)

    rows = []

    def score(q):
        return {name: brier(q[..., j] - y[..., j]) for j, name in enumerate(TASK)}

    for s, panel in bank.items():
        p = panel["relay"][..., :12]
        d = panel["direct"][..., 12:]

        def adjust(groups, p=p, d=d):
            return np.stack([share(p[..., j], d[..., j], groups) for j in range(12)], -1)

        part = adjust(2)
        moved = part[np.arange(len(p))[:, None], peer] * keep[..., None]
        np.testing.assert_allclose(moved.sum(1), d.sum(1), atol=1.0e-7)
        options = dict(
            side=part, rate=adjust(1), average=0.5 * (d + p), partial=0.5 * (part + d), rotated=moved, relay=p
        )
        for k, v in options.items():
            begin = len(rows)
            record(rows, s, frame, use, score(v), dict(direct=score(d)))
            for row in rows[begin:]:
                row["model"] = k
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zunyiteblend.csv", index=False, float_format="%.10f")
    print(df.query("task=='ally' and scope=='first' and model=='side'").to_string(index=False))


if __name__ == "__main__":
    main()
