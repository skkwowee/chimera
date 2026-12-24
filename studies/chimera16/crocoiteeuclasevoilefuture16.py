"""Development labels only. Sample all surviving roles after each firearm death."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasespooldata16 import OUT, data, read
from crocoiteeuclasespooldata16 import store as spool
from fuseclock16 import rounds
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def store(k):
    return OUT / ("crocoiteeuclasevoile" + k + "-local.npz")


def main():
    _, d, *_ = data()
    o = read("data", spool)
    ref = read("ray", spool)
    index = np.flatnonzero(o["lag"] == 0)
    steps = np.arange(0, 65, 4)
    i = np.repeat(index, len(steps))
    lag = np.tile(steps, len(index))
    r = o["r"][i]
    tick = o["tick"][i] + lag
    x = np.zeros((len(i), 10, 8), "f")
    for rnd, start, _, frames, _ in rounds(d):
        ids = np.flatnonzero((r == rnd) & (tick < start + len(frames)))
        x[ids] = frames[tick[ids] - start, :, :8]
    np.testing.assert_allclose(x[lag == 0], o["x"][index, -1, :, :8])
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    pose = np.zeros((len(i), 10, 14), "f")
    pose[:, :, :5] = x[:, :, 2:7]
    pose[:, :, 5] = x[:, :, 0]
    pose[:, :, 11] = x[:, :, 7]
    wall, smoke = rays(meta, pose, (o["elapsed"][i] + np.where((x[:, :, 0] > 0).any(1), lag, 0)) / 64)
    duration, age, _, _ = clock(dict(r=r, tick=tick + 1), archive, 0)
    out = dict(wall=wall, smoke=smoke, flash=(duration - age / 64).clip(0), angle=degrees(pose))
    for k, v in out.items():
        np.testing.assert_allclose(v[lag == 0], ref[k][index], atol=1e-6)
    out["live"] = x[:, :, 0] > 0
    np.savez(
        store("future"),
        index=index,
        steps=steps,
        **{k: v.reshape(len(index), len(steps), *v.shape[1:]) for k, v in out.items()},
    )


if __name__ == "__main__":
    main()
