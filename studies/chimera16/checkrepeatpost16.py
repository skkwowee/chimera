"""Compare paired postplant refits and quantify batch-size differences in fixed-model predictions."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    post = h[: len(dev), -1, 0, 13] > 0
    frame = dev[post]
    y = frame.win.to_numpy(float)
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):

        def read(key, split=split):
            return {k: v[:, post].astype(float) for k, v in np.load(OUT / f"{key}-{split}-parts.npz").items()}

        old = read("withdraw")
        old["event"] = read("converge")["event"]
        new = read("repeatpost")
        check = np.load(OUT / f"withdrawshap-{split}-local.npy")[:, post, 31].astype(float)
        diff = abs(check - new["person"])
        print(split, "full mask vs separate evaluation", diff.mean(), diff.max())
        assert diff.max() < 0.0002
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][post].astype(float)
        both = {k: np.concatenate([old[k], new[k]]) for k in new}
        for group, p in [("original", old), ("repeat", new), ("six", both)]:
            seeds = [14, 114, 214] if group == "original" else [314, 414, 514]
            if group == "six":
                seeds = []
            for j, seed in enumerate([*seeds, "mean"]):
                q = {k: (v.mean(0) if seed == "mean" else v[j]) for k, v in p.items()}
                q["incumbent"] = inc
                for a, b in [
                    ("incumbent", "empty"),
                    ("incumbent", "person"),
                    ("empty", "event"),
                    ("empty", "person"),
                    ("event", "person"),
                    ("peer", "person"),
                ]:
                    oldloss = (q[a] - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            seed=seed,
                            control=a,
                            recipe=b,
                            reference=w @ oldloss,
                            **score(q[b], y, w),
                            **interval(frame, w, oldloss - (q[b] - y) ** 2),
                        )
                    )
    out = pd.DataFrame(rows)
    assert len(out) == 108
    np.testing.assert_allclose(out.gain, out.reference - out.brier, atol=1e-12)
    out.to_csv(OUT / "repeatpost.csv", index=False)
    print(
        out[(out.seed == "mean") & (out.recipe == "person")][
            ["split", "group", "control", "brier", "gain", "lower", "upper", "improved", "ece"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
