"""Check unique access and score winner prediction using historical access controls."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from swing15 import DEST, load_forecasts, weights
from territory15 import summarize
from territorywin15 import MODES, SEEDS


def check():
    rng = np.random.default_rng(1515)
    dist = rng.uniform(0, 2500, (25, 10, 32))
    live = rng.random((25, 10)) > 0.25
    _, person, own = summarize(dist, live)
    for i in range(10):
        mask = live.copy()
        mask[:, i] = False
        _, _, new = summarize(dist, mask)
        np.testing.assert_allclose(person[:, i], (own[:, i // 5] & ~new[:, i // 5]).mean(1))
    print("Unique coverage verified against explicit player removal")


def main(prefix="territorywin", modes=MODES):
    from features14 import development

    dev, _, m = load_forecasts()
    d, h, _, _ = development()
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(d.win.to_numpy()[: len(y)], y)
    base = m["candidate"]["win"][:, 1]
    w = weights(dev)
    np.testing.assert_allclose(w @ (base - y) ** 2, 0.152640, atol=1e-6)
    live = h[: len(y), :, :, 5] > 0
    stable = (live == live[:, [-1]]).all((1, 2))
    p = {}
    for name in modes:
        raw = np.load(DEST / f"{prefix}-{name}.npy")
        assert raw.shape == (len(SEEDS), 3, len(y)) and 0 <= raw.min() <= raw.max() <= 1
        p[name] = raw.mean((0, 1))
    rows = []
    for group, mask in [("all", np.ones(len(y), bool)), ("stable_past", stable), ("ten", live[:, -1].all(1))]:
        sub = dev[mask]
        sw = weights(sub)
        for share in (1, 0.25):
            preds = {k: share * v + (1 - share) * base for k, v in p.items()}
            preds["pool18"] = base
            for ctrl, name in [("pool18", k) for k in modes] + [(k, "route") for k in modes if k != "route"]:
                old = (preds[ctrl] - y) ** 2
                new = (preds[name] - y) ** 2
                prob = preds[name].clip(1e-7, 1 - 1e-7)
                logloss = -np.log(np.where(y, prob, 1 - prob))
                rows.append(
                    dict(
                        group=group,
                        windows=len(sub),
                        share=share,
                        control=ctrl,
                        recipe=name,
                        reference=sw @ old[mask],
                        brier=sw @ new[mask],
                        logloss=sw @ logloss[mask],
                        global_gain=w[mask] @ (old - new)[mask],
                        **interval(sub, sw, (old - new)[mask]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.query("group=='all' and recipe=='route'").round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}.csv", index=False)


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main()
