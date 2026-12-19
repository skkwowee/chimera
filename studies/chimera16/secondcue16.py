"""Does a listener turn to another recent enemy cue during allied fire?

Pulse survivor pairs with map-blocked opposing step in recorded radius.
Freeze directions from listener at onset. Nearest teammate with possible
sight at last preceding sample is compared firing +/-8 ticks vs silent.
Other enemy cue is a shot in ticks -32..-1 (location proxy at preceding
sample), or last in-radius step in the complete 32-tick bin ending at that
sample (radius checked against listener at that sample). Nearest qualifying
enemy by preceding position, before any yaw outcomes. No hearing, intent,
actual shot target or causal inference. All measurements precede cutoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    r, e = np.where(core[..., 2] > 0)
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    lag = (128 * core[r, e, 4]).astype(int)
    k = 7 - lag // 32
    assert ((k >= 1) & ((8 - k) * 32 > lag) & (lag > 32)).all()
    x = h[r, k + 8]
    slots = np.arange(10)
    ally = (slots // 5 == i[:, None] // 5) & (slots != i[:, None]) & (x[:, :, 5] > 0)
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, k, :, j] & ally
    keep = seen.any(1)
    r, i, j, k, x, seen, lag = [z[keep] for z in (r, i, j, k, x, seen, lag)]
    row = np.arange(len(r))
    dist = np.linalg.norm(x[:, :, :3] - x[row, i, None, :3], axis=2)
    b = np.where(seen, dist, np.inf).argmin(1)
    fire = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    fired = fire[row, b, 2:7].any(1)
    rival = (slots // 5 == j[:, None] // 5) & (slots != j[:, None]) & (x[:, :, 5] > 0)
    shot = fire[:, :, :4].any(2) & rival
    snd = np.load(OUT / "demosound-local.npz")["events"][r, k - 1, :, 1]
    step = (snd[:, :, 0] > 0) & (np.linalg.norm(snd[:, :, 3:] - x[row, i, None, :3], axis=2) <= snd[:, :, 2]) & rival
    assert ((((8 - k) * 32)[:, None] + snd[:, :, 1] > lag[:, None]) | ~step).all()
    listener = np.empty((len(r), 4, 5))
    point = np.empty((len(r), 2))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        a = np.flatnonzero(np.isin(r, ix))
        if not len(a):
            continue
        q = np.searchsorted(ix, r[a])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            listener[a] = z["pose"][q, j[a], :, i[a], :5]
            onset = z["onset"][q, j[a]]
            np.testing.assert_array_equal(onset[:, 0], lag[a])
            point[a] = onset[:, 2:4]

    def direction(target):
        delta = target - listener[:, 1, 1:3]
        return np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))

    def gap(a, b):
        return abs((a - b + 180) % 360 - 180)

    source = direction(point)
    yaw = listener[:, :, 4]
    main_err = gap(yaw, source[:, None])
    main_gain = main_err[:, 1] - main_err[:, 3]
    rows = []
    for cue, ok in [("shot", shot), ("step", step), ("either", step | shot)]:
        other = np.where(ok, dist, np.inf).argmin(1)
        endpoint = np.where((step[row, other] & (cue != "shot"))[:, None], snd[row, other, 3:5], x[row, other, :2])
        angle = direction(endpoint)
        err = gap(yaw, angle[:, None])
        sep = gap(source, angle)
        pre = err[:, 0] - err[:, 1]
        post = err[:, 1] - err[:, 3]
        z = pd.DataFrame(
            dict(
                initial=err[:, 1],
                separation=sep,
                pre=pre,
                post=post,
                net=post - pre,
                other_turn=post >= 15,
                main_turn=main_gain >= 15,
                switch=(post >= 15) & (main_gain < 0),
            )
        )
        strata = pd.factorize(pd.MultiIndex.from_arrays([err[:, 1] // 45, main_err[:, 1] // 45, np.round(pre / 20)]))[0]
        for sample, mask in [
            ("all", r >= 0),
            ("distinct", sep >= 45),
            ("scored", (sep >= 45) & (r < n)),
            ("extra", (sep >= 45) & (r >= n)),
        ]:
            eligible = ok.any(1) & mask
            left = np.bincount(strata, weights=eligible & fired)[strata]
            right = np.bincount(strata, weights=eligible & ~fired)[strata]
            for arm, w in [
                ("fire", eligible & fired),
                ("silent", eligible & ~fired),
                ("matched_fire", eligible & fired & (right > 0)),
                ("matched_silent", (eligible & ~fired) * left / right.clip(min=1)),
            ]:
                if not w.sum():
                    continue
                rows.append(
                    dict(
                        cue=cue,
                        sample=sample,
                        arm=arm,
                        pairs=(w > 0).sum(),
                        windows=np.unique(r[w > 0]).size,
                        **dict(zip(z.columns, np.average(z, axis=0, weights=w), strict=True)),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "secondcue.csv", index=False, float_format="%.6f")
    print(df[(df["sample"] == "distinct") | (df.cue == "either")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
