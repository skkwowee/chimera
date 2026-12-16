"""Train separate winner corrections for each side, with the same separation targets."""

import sys

import numpy as np
import pandas as pd
import torch
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights
from widejoint15 import train
from widepool15 import Pool

MODES = ("first", "second", "late")


class Side(Pool):
    def select(self, summary):
        if self.mode == "late":
            return torch.stack((summary[:, 0] * 0, summary[:, 1]), 1)
        i = int(self.mode == "second")
        mask = summary.new_zeros(2)
        mask[i] = 1
        return summary * mask[None, None, :, None]


def compare():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    quiet = dev[q].sort_values("seconds")
    rows = []
    for suffix in ("", "maps"):
        pred = {k: np.load(DEST / f"sidepool{suffix}-{k}.npy").mean(0) for k in MODES}
        for k in ("moving", "unweighted", "none"):
            pred[k] = np.load(DEST / f"widepool{suffix}-{k}.npy").mean(0)
        assert all(np.isfinite(p).all() for p in pred.values())
        for sample, frame in dict(
            all=dev,
            window=dev[q],
            first=quiet.drop_duplicates(["series", "demo", "round"]),
            after45=quiet[quiet.seconds >= 45].drop_duplicates(["series", "demo", "round"]),
        ).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "window" else np.full(len(ix), 1 / len(ix))
            loss = {k: (p[ix] - frame.win.to_numpy()) ** 2 for k, p in pred.items()}
            for a in ("moving", "unweighted", "none"):
                for b in MODES:
                    old, new = loss[a], loss[b]
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            sample=sample,
                            windows=len(ix),
                            control=a,
                            recipe=b,
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "sidepool.csv", index=False)
    print(table[table.control == "unweighted"].round(6).to_string(index=False))


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare()
    else:
        train("--maps" in sys.argv, "--test" in sys.argv, MODES, Side, "sidepool")
