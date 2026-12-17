"""Check first elimination probabilities, assignment controls and recovery of winner estimates."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from severity16 import outcomes, peer_index, race_targets

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    nxt, first = outcomes(d, h, first=True)
    active = (first >= 0).any(1)
    labels = race_targets(h, nxt, active, d.win.to_numpy())[:n]
    live = h[:n, -1, :, 5] > 0
    use = nxt[:n] >= 0
    y = np.column_stack([labels[..., 0], labels[:, 0, 1]]).clip(min=0)
    event = (live & (h[nxt[:n].clip(min=0), -1, :, 5] <= 0)).any(1)
    assert np.array_equal(y[use, 10] == 0, event[use])
    w = weights(dev[use])
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"race-{split}-events.npz")["person"].astype(float)
        parts = np.load(OUT / f"race-{split}-parts.npz")
        raw = pred[..., 21] * live
        none = pred[:, :, 0, 22]
        survive = pred[:, :, 0, 24]
        out = pred[..., 23]
        own = (survive[..., None] - out) * np.where(np.arange(10) < 5, 1, -1)
        assert (own[:, live] >= -1e-6).all()
        mean = raw.reshape(3, n, 2, 5).sum(-1) / live.reshape(n, 2, 5).sum(-1).clip(min=1)
        p = np.column_stack([raw.mean(0), none.mean(0)])
        loss = ((p - y) ** 2).sum(1)[use]
        for key, r in dict(
            person=raw, peer=np.take_along_axis(raw, peer_index(live)[None], 2), event=np.repeat(mean, 5, axis=2) * live
        ).items():
            np.testing.assert_allclose(r.sum(2) + none, 1, atol=2e-6)
            forecast = survive * none + (r * out).sum(2)
            np.testing.assert_allclose(forecast, parts[key], atol=2e-6)
            if key == "person":
                continue
            q = np.column_stack([r.mean(0), none.mean(0)])
            ref = ((q - y) ** 2).sum(1)[use]
            rows.append(
                dict(
                    split=split,
                    control=key,
                    windows=use.sum(),
                    observed=w @ event[use],
                    predicted=w @ (1 - p[use, 10]),
                    brier=w @ loss,
                    reference=w @ ref,
                    **interval(dev[use], w, ref - loss),
                )
            )
        ix, a = np.nonzero(live)
        shift = raw * (out - survive[..., None])
        pd.DataFrame(
            dict(
                window=ix,
                slot=a,
                first_out=raw.mean(0)[ix, a],
                win_no_loss=survive.mean(0)[ix],
                win_first_out=out.mean(0)[ix, a],
                weighted_shift=shift.mean(0)[ix, a],
            )
        ).to_csv(OUT / f"race-{split}-players-local.csv", index=False)
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / "raceaudit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
