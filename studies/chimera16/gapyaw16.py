"""Opening aim controls. Swap orientations while holding every position
and the set of living players fixed. Lag tests also vary positions. Reproduce gapcarry16 ten-second rule.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def geometry(history):
    x = history[:, -1]
    live = x[:, :, 5] > 0
    valid = live[:, :5, None] & live[:, None, 5:]
    counts = live.reshape(-1, 2, 5).sum(2)
    dist = np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3)
    near = np.exp(-dist / 800) * valid

    def hhi(score):
        mass = score.astype(float)
        mass /= mass.sum((1, 2), keepdims=True)
        return (mass.sum(2) ** 2).sum(1) - (mass.sum(1) ** 2).sum(1) - 1 / counts[:, 0] + 1 / counts[:, 1]

    def alignment(q):
        a = np.exp(-degrees(q) / 15)
        return a[:, :5, 5:] + a[:, 5:, :5].transpose(0, 2, 1)

    def risk(q):
        return hhi(near * alignment(q))

    bank = dict(actual=risk(x), distance=hhi(near), angle=hhi(valid * alignment(x)), sharp_distance=hhi(near**3))
    for delta in (90, -90, 180):
        q = x.copy()
        q[:, :, 3] += delta
        bank[f"rotate{delta}"] = risk(q)
    for lag in (1, 2, 4):
        q = x.copy()
        q[:, :, 3:5] = history[:, -1 - lag, :, 3:5]
        assert (history[:, -1 - lag, :, 5][live] > 0).all()
        bank[f"lag{lag}"] = risk(q)
        past = history[:, -1 - lag]
        prior_near = np.exp(-np.linalg.norm(past[:, :5, None, :3] - past[:, None, 5:, :3], axis=3) / 800) * valid
        bank[f"frame{lag}"] = hhi(prior_near * alignment(past))
        current = past.copy()
        current[:, :, 3:5] = x[:, :, 3:5]
        bank[f"position{lag}"] = hhi(prior_near * alignment(current))
    bank["smoothed"] = np.mean([bank[k] for k in ("actual", "frame1", "frame2")], axis=0)
    delta = x[:, :, :2] - history[:, -2, :, :2]
    q = x.copy()
    q[:, :, 3] = np.where(
        np.linalg.norm(delta, axis=2) > 5, np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0])), x[:, :, 3]
    )
    bank["motion"] = risk(q)
    # Each living player receives another living teammate's angles. Use the
    # same cyclic shift within the living roster to preserve team marginals.
    row, slot = np.where(live)
    side = slot // 5
    rank = np.cumsum(live.reshape(-1, 2, 5), axis=2) - 1
    index = rank[row, side, slot % 5]
    for field, cols in (("yaw", [3]), ("pitch", [4]), ("both", [3, 4])):
        variants = []
        for k in range(1, 5):
            size = counts[row, side]
            peer = np.arange(len(row)) - index + (index + 1 + (k - 1) % (size - 1)) % size
            assert (row[peer] == row).all() and (slot[peer] != slot).all() and (side[peer] == side).all()
            q = x.copy()
            for col in cols:
                q[row, slot, col] = x[row, slot[peer], col]
            variants.append(risk(q))
        bank[field + "_swap"] = variants[0]
        bank[field + "_mean"] = np.mean(variants, axis=0)
    return bank


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    r = np.load(OUT / "gaptimely-maps-local.npz")["r"]
    first = r[choose(rd[r], sec[r], np.ones(len(r), bool))]
    assert len(first) == 772
    source = np.full(rd.max() + 1, -1)
    source[rd[first]] = np.arange(len(first))
    origin = source[rd]
    age = sec - sec[first[origin]]
    use = (origin >= 0) & (age >= 0) & (age <= 10)
    assert use.sum() == 2308
    bank = geometry(h[first])
    y = d.win.to_numpy()
    w = weights(d)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        for key, signal in bank.items():
            p = ref.copy()
            p[use] = (ref[use] + 0.1 * signal[origin[use]]).clip(0, 1)
            change = (ref - y) ** 2 - (p - y) ** 2
            if key == "actual":
                actual = change
            contrast = interval(d, w, actual - change)
            rows.append(
                dict(
                    split=split,
                    model=key,
                    sd=signal.std(),
                    corr=np.corrcoef(bank["actual"], signal)[0, 1],
                    brier=w @ ((p - y) ** 2),
                    **interval(d, w, change),
                    actual_gain=contrast["gain"],
                    low=contrast["lower"],
                    high=contrast["upper"],
                )
            )
    df = pd.DataFrame(rows)
    previous = pd.read_csv(OUT / "gapcarry.csv").query("model=='aim' and mode=='ten'")
    np.testing.assert_allclose(df.query("model=='actual'").gain, previous.gain, atol=1e-9)
    df.to_csv(OUT / "gapyaw.csv", index=False)
    print(df.query("split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
