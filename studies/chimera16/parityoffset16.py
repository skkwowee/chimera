"""Exploratory preplant T calibration corrections. Full-development Brier gains."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from scipy.special import expit, logit
from weightbuy16 import gear


def main():
    d = load_forecasts()[0]
    n = len(d)
    y = d.win.to_numpy()
    w = weights(d)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    op = gear(f[:, :, 0], f[:, :, 2])[0]
    curr, even = gear(x[:, :, 5], x[:, :, 7])
    pre = x[:, 0, 13] == 0
    time = d.seconds.to_numpy()
    target = pre & even & (op <= -1000)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        z = logit(ref.clip(1e-7, 1 - 1e-7))
        for name, mask in dict(
            target=target,
            mid=target & (time >= 40) & (time < 80),
            early=target & (time < 40),
            late=target & (time >= 80),
            mirror=pre & even & (op >= 1000),
            close=pre & even & (abs(op) < 1000),
            current=pre & even & (curr <= -1000),
            tighter=pre & even & (op <= -1500),
            uneven=pre & ~even & (op <= -1000),
            parity=pre & even,
            underdog=pre & even & (ref < 0.4),
            other_dog=pre & even & (ref < 0.4) & ~target,
        ).items():
            idx = np.flatnonzero(mask)
            first = d.iloc[idx].assign(pos=idx).sort_values("seconds").drop_duplicates(["series", "demo", "round"])
            for rule, candidate in dict(plus=expit(z + 0.1), shrink=0.9 * ref + 0.05, minus=expit(z - 0.1)).items():
                p = np.where(mask, candidate, ref)
                loss = (y - p) ** 2
                gain = (ref - y) ** 2 - loss
                by = pd.Series(w * gain).groupby(d.series.to_numpy()).sum()
                keep = ~d.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        rule=rule,
                        scope=name,
                        windows=mask.sum(),
                        rounds=len(first),
                        first_gain=weights(first) @ gain[first.pos],
                        subset_gain=weights(d.iloc[idx]) @ gain[idx],
                        original_conditional=np.average(gain[idx], weights=w[idx]),
                        subset_gap=weights(d.iloc[idx]) @ (y - ref)[idx],
                        original_gap=np.average((y - ref)[idx], weights=w[idx]),
                        brier=w @ loss,
                        ece=score(p, y, w)["ece"],
                        logloss=-w @ np.log(np.where(y, p, 1 - p).clip(1e-7, 1)),
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(d, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "parityoffset.csv", index=False)


if __name__ == "__main__":
    main()
