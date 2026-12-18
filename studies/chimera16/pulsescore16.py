"""Forecast pair identity and winner with side mass and conditional values frozen."""

import numpy as np
import pandas as pd
from fallpair16 import labels
from history16 import OUT, development, load_forecasts
from navscore16 import GROUP, correction, health
from order16 import interval, score, sequence, weights
from routescore16 import forecast


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    z = np.load(OUT / "pulsefeatures-local.npz")
    y = labels(z["valid"])[:n]
    cue = z["core"][:n, :, 2].any(1)
    pre = h[:n, -1, 0, 13] == 0
    rows = []
    for split in ("teams", "maps"):
        p = dict(np.load(OUT / f"pulsepair-{split}-local.npz"))
        p["inc"] = np.load(OUT / f"fallpair-{split}-local.npz")["actual"]
        q = health(split)
        ref = forecast(split, {"hp": q}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        ix = np.load(OUT / f"navvictim-{split}-local.npz")["ix"]
        shift = np.zeros(n)
        shift[ix] = correction(d, h, split, ix)
        credit = np.load(OUT / f"fallcredit-{split}-local.npz")
        mass = q[:, GROUP].sum(2)[:, ::-1, None]

        def scale(v, mass=mass):
            a = v.reshape(n, 2, 25)
            return (a * mass / a.sum(2, keepdims=True)).reshape(n, 50)

        old = scale(p["inc"])
        win = {
            k: np.clip(np.clip(ref + ((scale(v) - old) * credit["value"]).sum(1), 0, 1) + shift, 0, 1)
            for k, v in p.items()
        }
        table = pd.read_csv(OUT / "retakebroad.csv")
        base = table[
            (table.split == split) & (table.scope == "all") & (table.control == "hp") & (table.model == "delta_state")
        ]
        np.testing.assert_allclose(
            weights(dev) @ ((win["inc"] - dev.win.to_numpy()) ** 2), base.brier.item(), atol=1e-10, rtol=0
        )
        for subset, mask in [("all", np.ones(n, bool)), ("preplant", pre), ("hidden", cue), ("pre_hidden", cue & pre)]:
            for task in ("pair", "winner"):
                use = mask & y.any(1) if task == "pair" else mask
                frame = dev[use]
                w = weights(frame)
                loss = (
                    {k: ((v[use] - y[use]) ** 2).sum(1) for k, v in p.items()}
                    if task == "pair"
                    else {k: (v[use] - frame.win.to_numpy()) ** 2 for k, v in win.items()}
                )
                for a, b in [
                    ("inc", "cue"),
                    ("inc", "actual"),
                    ("cue", "actual"),
                    ("before", "actual"),
                    ("swap", "actual"),
                    ("bearing", "actual"),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            subset=subset,
                            task=task,
                            windows=len(frame),
                            control=a,
                            model=b,
                            reference=w @ loss[a],
                            brier=w @ loss[b],
                            ece=score(win[b][use], frame.win.to_numpy(), w)["ece"] if task == "winner" else None,
                            **interval(frame, w, loss[a] - loss[b]),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "pulsescore.csv", index=False)


if __name__ == "__main__":
    main()
