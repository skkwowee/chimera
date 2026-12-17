"""Audit the conditional forecasts separately from the prospective mixture."""

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    nxt, first = outcomes(d, h, first=True)
    active = (first[:n] >= 0).any(1)
    dead = h[nxt[:n].clip(min=0), -1, :, 5] <= 0
    live = h[:n, -1, :, 5] > 0
    y = dev.win.to_numpy()[:, None]
    rows = []
    for split in ["teams", "maps"]:
        pred = np.load(OUT / f"scenario-{split}-events.npz")["person"].astype(float)
        parts = np.load(OUT / f"scenario-{split}-parts.npz")
        r, s, e = [pred[..., j] for j in (20, 21, 22)]
        mix = (1 - r) * s + r * e
        np.testing.assert_allclose((mix * live).sum(-1) / live.sum(-1), parts["person"], atol=2e-7)
        shift = (s - e) * np.where(np.arange(10) < 5, 1, -1)
        ix, a = np.nonzero(live)
        pd.DataFrame(
            dict(
                window=ix,
                slot=a,
                elimination=r.mean(0)[ix, a],
                win_if_alive=s.mean(0)[ix, a],
                win_if_out=e.mean(0)[ix, a],
                mixture=mix.mean(0)[ix, a],
                own_side_gap=shift.mean(0)[ix, a],
            )
        ).to_csv(OUT / f"scenario-{split}-players-local.csv", index=False)
        for group, mask in dict(all=active, eliminated=active & dead, survived=active & ~dead).items():
            use = mask.any(1)
            frame = dev[use]
            w = weights(frame)

            def mean(v, mask=mask, use=use):
                return (v * mask).sum(1)[use] / mask.sum(1)[use]

            conditional = np.where(dead, e.mean(0), s.mean(0))
            loss = mean((conditional - y) ** 2)
            prior = mean((parts["empty"].mean(0)[:, None] - y) ** 2)
            rows.append(
                dict(
                    split=split,
                    group=group,
                    windows=use.sum(),
                    players=mask.sum(),
                    own_side_gap=w @ mean(shift.mean(0)),
                    positive_all_seeds=w @ mean(shift.min(0) > 0),
                    brier=w @ loss,
                    reference=w @ prior,
                    **interval(frame, w, prior - loss),
                )
            )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "scenarioaudit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
