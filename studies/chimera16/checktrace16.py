"""Recover first-responder probability shifts from the history terms alone."""

import numpy as np
import pandas as pd
from edge16 import outcomes, prior_hits
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, _, _ = development()
    _, truth = outcomes(d, h, first=True)
    y = truth[:n].clip(min=0)
    valid = truth[:n] >= 0
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    active = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    hits = prior_hits(n)
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"trace-{split}-local.npz")
        actual = bank["original"].astype(float) * active
        masked = bank["masked"].astype(float)
        base = np.load(OUT / f"contest-{split}-events.npz")["person"]
        win = np.load(OUT / f"contest-{split}-parts.npz")["person"]
        np.testing.assert_allclose(bank["original"], base, atol=1e-5)
        np.testing.assert_allclose(bank["win"], win, atol=1e-5)
        correction = np.einsum("nijk,snk->snij", hits, bank["weights"])
        mass = masked * np.exp(correction)
        recovered = mass / (1 - masked.sum(2, keepdims=True) + mass.sum(2, keepdims=True))
        np.testing.assert_allclose(actual, recovered, atol=2e-6)
        change = actual - masked
        consistent = (change.min(0) > 1e-7) | (change.max(0) < -1e-7)
        p = actual.mean(0)
        q = masked.mean(0)
        ix, a, b = np.nonzero(active & (hits.sum(3) > 0))
        table = pd.DataFrame(
            dict(
                window=ix,
                sender=a,
                recipient=b,
                probability=p[ix, a, b],
                masked=q[ix, a, b],
                shift=(p - q)[ix, a, b],
                agreement=consistent[ix, a, b],
            )
        )
        for j in range(12):
            table[f"term_{j}"] = hits[ix, a, b, j] * bank["weights"].mean(0)[ix, j]
        table.to_csv(OUT / f"trace-{split}-players-local.csv", index=False)
        direct = hits[..., [1, 5]].any(-1)
        ally = hits[..., [2, 6]].any(-1) & ~direct
        for group, g in dict(
            history=hits.any(-1), self_hit=direct, ally_only=ally, repeat=hits[..., [0, 4]].any(-1)
        ).items():
            mask = g & valid
            count = mask.sum((1, 2))
            use = count > 0
            frame = dev[use]
            w = weights(frame)

            def mean(x, mask=mask, count=count, use=use):
                return (x * mask).sum((1, 2))[use] / count[use]

            loss = mean((p - y) ** 2)
            prior = mean((q - y) ** 2)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    windows=use.sum(),
                    pairs=mask.sum(),
                    agreement=w @ mean(consistent),
                    observed=w @ mean(y),
                    predicted=w @ mean(p),
                    masked=w @ mean(q),
                    absolute_shift=w @ mean(abs(p - q)),
                    brier=w @ loss,
                    reference=w @ prior,
                    **interval(frame, w, prior - loss),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "trace.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
