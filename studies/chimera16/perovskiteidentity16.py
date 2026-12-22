"""Perovskite. Does the timing loss actually improve player identity?

Repeat the race and separate direct fit. Keep the race's overall or
two team event probabilities and redistribute the mass among live
players by each alternative. Primary strict after 16 ticks without
shots, quiet starter Brier vs direct-only at fixed event probability.
Additional diagnostics include the probability of a quiet start then
a kill and top-one error among actual quiet starters. Development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from lazulitescore16 import OUT, SPLIT, brier, record, setup
from perovskitefire16 import Starter, decode, design, objective, run, target, truth
from perovskitefit16 import cohorts, forecasts


def main():
    bank = {s: {} for s in SPLIT}

    def save(b, s, k, p):
        if k == "race" and s == "strict":
            np.testing.assert_allclose(p, forecasts(b, "fire"), atol=8.0e-6, rtol=0)
        bank[s][k] = p.astype(float)

    run(Starter, target, objective, decode, ("race", "direct"), (), design, save, short=True)
    _, b, u, frame, use = setup()
    y = truth(b).astype(float)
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
    for s, values in bank.items():
        tests = {}
        scores = {}
        for j, key in ((1, "quiet"), (3, "late_kill"), (0, "start")):
            a = values["race"][..., j]
            t = y[..., j]
            scores[key] = brier(a - t)

            def put(k, p, t=t, key=key, tests=tests):
                tests.setdefault(k, {})[key] = brier(p - t)

            for k, p in dict(
                head=values["race"][..., j + 9], direct=values["direct"][..., j + 9], uniform=keep
            ).items():
                put(k + "_rate", share(p, a, 1))
                put(k + "_side", share(p, a, 2))
            put("rotated", a[np.arange(len(a))[:, None], peer] * keep)
            if j == 1:
                with_event = t.sum(1) > 0

                def hit(p, t=t):
                    return (p.argmax(1) != t.argmax(1)).astype(float)

                record(
                    rows,
                    s,
                    frame,
                    {k: mask & with_event for k, mask in use.items()},
                    dict(top_error=hit(a)),
                    {
                        k: dict(top_error=hit(p[..., j + 9]))
                        for k, p in dict(head=values["race"], direct=values["direct"]).items()
                    },
                )
        record(rows, s, frame, use, scores, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "perovskiteidentity.csv", index=False, float_format="%.10f")
    print(df.query("task=='quiet' and scope=='lull' and ref=='direct_rate'").to_string(index=False))


if __name__ == "__main__":
    main()
