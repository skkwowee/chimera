"""Audit direct winner changes by leaving out one pair or one sender at a time."""

import numpy as np
import pandas as pd
from edge16 import prior_hits
from history16 import OUT, development, load_forecasts
from scipy.special import expit

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    eligible = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    hits = prior_hits(n)
    history = eligible & hits.any(-1)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"centered-{split}-terms-local.npz")
        terms = bank["terms"].astype(float)
        base = bank["intercept"].astype(float)
        assert np.isfinite(terms).all() and (terms[:, ~eligible] == 0).all()
        assert (terms[:, ~history.any((1, 2))] == 0).all()
        logits = base + terms.sum((2, 3))
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        fixed = parts["now"] + parts["early"] + parts["tree"]

        def mix(z, fixed=fixed):
            u = (fixed.reshape((-1,) + (1,) * (z.ndim - 2)) + expit(z).mean(0)) / 4
            return u**0.9 / (u**0.9 + (1 - u) ** 0.9)

        p = mix(logits)
        q = mix(base)
        np.testing.assert_allclose(p, np.load(OUT / f"centered-{split}-local.npz")["mix_person"], atol=1e-6)
        for name, contrib, mask in [
            ("pairs", terms, eligible & history.any(1, keepdims=True)),
            ("senders", terms.sum(3), history.any(2)),
        ]:
            total = logits.reshape(logits.shape + (1,) * (mask.ndim - 1))
            without = mix(total - contrib)
            ix = np.nonzero(mask)
            agree = (contrib.min(0) > 1e-8) | (contrib.max(0) < -1e-8)
            data = dict(
                window=ix[0],
                sender=ix[1],
                full=p[ix[0]],
                without=without[ix],
                shift=p[ix[0]] - without[ix],
                agreement=agree[ix],
            )
            if len(ix) == 3:
                data["recipient"] = ix[2]
            pd.DataFrame(data).to_csv(OUT / f"centered-{split}-{name}-local.csv", index=False)
        for group, use in dict(
            all=np.ones(n, bool), history=history.any((1, 2)), recent=(eligible & hits[..., :8].any(-1)).any((1, 2))
        ).items():
            frame = dev[use]
            w = weights(frame)
            score = (p[use] - y[use]) ** 2
            prior = (q[use] - y[use]) ** 2
            swing = terms.sum((2, 3))[:, use]
            agree = (swing.min(0) > 1e-8) | (swing.max(0) < -1e-8)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    windows=use.sum(),
                    absolute_shift=w @ abs(p[use] - q[use]),
                    agreement=w @ agree,
                    brier=w @ score,
                    reference=w @ prior,
                    **interval(frame, w, prior - score),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "centeredaudit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
