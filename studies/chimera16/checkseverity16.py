"""Compare marginal elimination risk and conditional severity for known first senders."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    marginal = "--marginal" in sys.argv
    profile = "marginal" if marginal else "severity"
    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, _, _ = development()
    nxt, first = outcomes(d, h, first=True)
    valid = first[:n] >= 0
    source = first[:n].clip(min=0)
    active = valid.any(1)
    hit = source.any(1)
    recent = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any((1, 3))
    dead = h[nxt[:n].clip(min=0), -1, :, 5] <= 0
    print("Unmatched eliminations", (active & dead & ~hit).sum(), "of", (active & dead).sum())
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        assert set(bank.files) == {"person", "peer", "event"}
        predictions = {}
        arrays = dict(bank)
        if marginal:
            arrays["prior"] = np.load(OUT / f"severity-{split}-events.npz")["person"]
        for k, raw in arrays.items():
            prob, severity = np.split(raw[..., :20].astype(float), 2, axis=-1)
            prob *= valid
            risk = (prob * severity).sum(2).mean(0)
            if marginal and k != "prior":
                head = raw[..., 20].mean(0, dtype=float)
                if k != "event":
                    np.testing.assert_allclose(head[active], risk[active], atol=2e-6)
                risk = head
            assert (risk <= 1.00001).all() and (risk >= 0).all()
            predictions[k] = (risk, (source * severity.mean(0)).sum(1))
        for group, mask, idx in [
            ("all", active, 0),
            ("reply", active & recent, 0),
            ("known_first", hit, 1),
            ("known_reply", hit & recent, 1),
        ]:
            use = mask.any(1)
            frame = dev[use]
            w = weights(frame)

            def mean(a, mask=mask, use=use):
                return (a * mask).sum(1)[use] / mask.sum(1)[use]

            p = predictions["person"][idx]
            loss = mean((p - dead) ** 2)
            for control in predictions:
                if control == "person":
                    continue
                q = predictions[control][idx]
                prior = mean((q - dead) ** 2)
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        control=control,
                        windows=use.sum(),
                        players=mask.sum(),
                        observed=w @ mean(dead),
                        predicted=w @ mean(p),
                        ref_predicted=w @ mean(q),
                        brier=w @ loss,
                        reference=w @ prior,
                        **interval(frame, w, prior - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}risk.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
