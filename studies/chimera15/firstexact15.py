"""Test exact first-event labels with and without short final windows."""

import sys

import numpy as np
from firstcomplete15 import tick_labels
from firstout15 import train
from firstsplit15 import Split
from firsttrees15 import score
from revision15 import windows
from swing15 import DEST, load_forecasts

MODES = ("moving", "linked", "side", "direct")


def targets(h, prev, sampled):
    full, _ = tick_labels(h)
    assert (full.sum(1) > 0).all()
    linked = full * (sampled.sum(1) > 0)[:, None]
    assert ((sampled * linked).sum(1) > 0).sum() == (sampled.sum(1) > 0).sum()
    alive = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    within = full[:, :10].reshape(-1, 2, 5)
    uniform = full.copy()
    uniform[:, :10] = (within.sum(2, keepdims=True) * alive / alive.sum(2, keepdims=True).clip(min=1)).reshape(-1, 10)
    np.testing.assert_allclose(uniform.sum(1), 1, atol=1e-6)
    assert (full[:, :10][~alive.reshape(-1, 10)] == 0).all()
    return dict(zip(MODES, (full, linked, uniform, full), strict=True))


def compare():
    from features14 import development

    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    _, groups = windows(d, h)
    t, _ = tick_labels(h)

    def models(suffix):
        pred = {name: np.load(DEST / f"firstexact{suffix}-local-{name}.npy").astype(float) for name in MODES}
        pred["sampled"] = np.load(DEST / f"firstsplit{suffix}-local-moving.npy").astype(float)
        return pred, [(key, "moving") for key in ("linked", "side", "direct", "sampled")] + [("sampled", "linked")]

    score(dev, h, groups, t[: len(dev)], custom=models, report="firstexact.csv")


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--compare" in sys.argv:
        compare()
    elif "--score" in sys.argv:
        from checksteady15 import main

        main(transfer, False, study=("firstexact", MODES))
    else:
        train(transfer, "--test" in sys.argv, Split, "firstexact", targets)
