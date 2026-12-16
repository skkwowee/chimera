"""Test linked player flag forecasts and the corresponding endpoint gains."""

import numpy as np
import pandas as pd
from checkduration15 import main as score
from checksubstitute15 import interval
from nextmark15 import MODES, labels
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    _, idx = targets(d, h, r)
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")
    truth = labels(flags, idx, h[:, -1, :, 5] > 0)[: len(dev)]
    rows = []
    for k, (aligned, ctrl) in enumerate([("two", "peer"), ("five", "fivepeer")]):
        y = truth[:, :, k]
        mask = y >= 0
        use = mask.any(1)
        sub = dev[use]
        w = weights(sub)
        losses = {}
        for key in (aligned, ctrl):
            a = np.load(DEST / f"nextmark-aux-{key}.npy")
            assert a.shape == (6, len(dev), 10)
            p = a.mean(0)
            assert p.min() >= 0 and p.max() <= 1
            losses[key] = ((p - y) ** 2 * mask).sum(1)[use] / mask.sum(1)[use]
        rows.append(
            dict(
                recipe=aligned,
                control=ctrl,
                windows=use.sum(),
                players=mask.sum(),
                positive=(y == 1).sum(),
                reference=w @ losses[ctrl],
                brier=w @ losses[aligned],
                **interval(sub, w, losses[ctrl] - losses[aligned]),
            )
        )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "nextmark_player.csv", index=False)
    score("nextmark", MODES, [("peer", "two"), ("fivepeer", "five")])


if __name__ == "__main__":
    main()
