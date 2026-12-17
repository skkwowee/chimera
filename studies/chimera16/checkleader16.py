"""Rank who first damages a known recipient, conditional on a hit."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    _, truth = outcomes(d, h, first=True)
    n = len(dev)
    y = truth[:n].clip(min=0)
    valid = truth[:n] >= 0
    eligible = (y.sum(1) > 0) & (valid.sum(1) >= 2)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    hp = h[:n, -5:, :, 5]
    died = (hp[:, :-1] > 0) & (hp[:, 1:] <= 0)
    loss = (past & died[:, :, None, :]).any((1, 3))
    recent = past.any((1, 3))
    assert (recent[loss]).all()
    rows = []
    baseline = "--baseline" in sys.argv
    profile = "recent" if baseline else "leader"
    if "--contest" in sys.argv:
        profile = "contest"
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-events.npz")

        def distribution(key, bank=bank):
            p = bank[key].mean(0, dtype=float) * valid
            return p / p.sum(1, keepdims=True).clip(min=1e-10)

        p = distribution("person")
        np.testing.assert_allclose(p.sum(1)[eligible], 1)
        controls = dict(uniform=valid / valid.sum(1, keepdims=True).clip(min=1))
        if not baseline:
            controls.update(rotated=distribution("peer"), any_hit=distribution("event"))
        if profile == "contest":
            controls["independent"] = controls.pop("any_hit")
        for label, mask in dict(
            all=eligible, reply=eligible & recent, death_bin=eligible & loss, quiet=eligible & ~recent
        ).items():
            use = mask.any(1)
            frame = dev[use]
            w = weights(frame)

            def metrics(q, mask=mask, use=use):
                winner = q == q.max(1, keepdims=True)
                hit = (winner * y).sum(1) / winner.sum(1)
                score = ((q - y) ** 2).sum(1)
                return [(v * mask).sum(1)[use] / mask.sum(1)[use] for v in (hit, score)]

            acc, brier = metrics(p)
            for control, q in controls.items():
                ref, prior = metrics(q)
                rows.append(
                    dict(
                        split=split,
                        group=label,
                        control=control,
                        windows=use.sum(),
                        targets=mask.sum(),
                        accuracy=w @ acc,
                        ref_accuracy=w @ ref,
                        brier=w @ brier,
                        reference=w @ prior,
                        **interval(frame, w, prior - brier),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}choice.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
