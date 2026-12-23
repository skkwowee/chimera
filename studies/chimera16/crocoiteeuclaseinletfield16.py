"""Refresh directed lines, smoke, flash and response cues at the latest observed snapshot."""

import numpy as np
from crocoiteeuclasedriftslot16 import ledger
from crocoiteeuclasehingefield16 import lookup
from crocoiteeuclaseinletchoice16 import G, V, data, load, store
from crocoiteeuclasesablenet16 import local


def main():
    b, z, _, _ = load()
    f = data()
    a, h, age = lookup(b, z)
    u = b["s"]
    pos = np.full(len(z["t"]), -1)
    pos[u] = np.arange(len(u))
    assert (pos[a][f["keep"]] >= 0).all()
    off = z["off"][h]
    np.testing.assert_array_equal(off, z["hs"][h - 1])
    x = z["x"][a, h].astype(float)
    earlier = z["x"][a, np.searchsorted(z["off"], off - 8)].astype(float)
    remain = np.zeros_like(x[:, :, 14])
    with np.load(local("data")) as bank:
        for k in np.unique(off):
            use = (off == k) & (pos[a] >= 0)
            remain[use] = bank[str(k) + "_remain"][pos[a[use]]]
            np.testing.assert_allclose(x[use, :, 14], bank[str(k) + "_report"][pos[a[use]]])
    clear = 1 - (remain / 2).clip(0, 1)
    alive = f["mask"].reshape(len(a), 10, 5).any(2)
    near = x[:, :, :3].copy()
    near[:, :, 2] += 64 - 18 * x[:, :, 11]
    d = near[:, V] - near[:, G]
    distance = np.linalg.norm(d, axis=2).clip(1)
    close = np.exp(-distance / 850)

    def focus(q):
        yaw, pitch = np.deg2rad(q[:, :, 3:5]).transpose(2, 0, 1)
        aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        return np.exp(-np.arccos(((aim[:, G] * d).sum(2) / distance).clip(-1, 1)) * 7)

    now = focus(x)
    old = focus(earlier)
    change = now - old
    sight = z["view"][a, h - 1][:, G, V]
    smoke = z["veil"][a, h - 1][:, G, V]
    loaded = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    decay = np.exp(-age[:, None] / 96)
    count = ledger(b, z)
    end = 224 - age[:, None]
    cues = []
    for tag, source, exponent in (("step", V, 1), ("shot", V, 0.5), ("hurt", G, 0), ("give", G, 0)):
        active = count(tag, end - 24, end - 8) > 0
        cues.append(active[:, source] * close**exponent)
    cue = np.stack(cues, 2)
    out = dict(
        age=age,
        near=close,
        focus=now,
        old=old,
        change=change,
        view=sight,
        smoke=smoke,
        clarity=clear[:, G],
        ready=loaded[:, G],
        cue=cue,
        decay=decay,
        alive=alive,
        point=near,
    )
    print(
        "reads",
        f["keep"].sum(),
        "ray smoke partial flash",
        *((f["keep"] & (f["mask"] & m).any(1)).sum() for m in (sight, smoke, clear[:, G] < 1)),
    )
    assert not (sight & smoke).any()
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
