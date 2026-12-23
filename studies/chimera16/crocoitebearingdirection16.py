"""With history present, isolate distance, aim and motion to the stored
point. No present enemy location enters the learned features."""

import numpy as np
from crocoitebearingpair16 import FILE as PAIR
from crocoitebearingpair16 import ROOT, data, development, fit, g, sample, torch

FILE = ROOT / "crocoitebearingdirection-lag-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    with np.load(PAIR) as b:
        np.testing.assert_array_equal(a["y"], b["y"])
    use = a["own_seen"] | a["team_seen"]
    u = a["s"][a["q"][use]]
    y = a["y"][use]
    x = make("base")[use]
    # The basic vector precedes two 10-field histories
    # (age flags, distance, facing, displacement, height) and 8 current fields.
    basic = x.shape[1] - 28
    full = make("full")[use]
    assert not full[:, -8:].any()
    raw = full[:, basic:-8].reshape(-1, 2, 10)
    signals = raw.copy()
    signals[:, :, 3:] = 0

    def design(mode):
        values = signals.copy()
        if mode in ("full", "distance", "aim", "motion", "past"):
            values[:, :, [3, 4, 9]] = raw[:, :, [3, 4, 9]]
        if mode in ("full", "aim", "only"):
            values[:, :, 5:7] = raw[:, :, 5:7]
        if mode in ("full", "motion"):
            values[:, :, 7:9] = raw[:, :, 7:9]
        if mode == "past":
            # Keep the same point, replacing only the current facing.
            w = a["w"][use]
            yaw, pitch = np.deg2rad(z["x"][u, 1, w, 3:5]).T
            forward = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            for j, key in enumerate(("own", "team")):
                diff = a[key + "_loc"][use] - z["x"][u, 4, w, :3]
                align = (diff * forward).sum(1) / np.linalg.norm(diff, axis=1).clip(1)
                values[:, j, 5:7] = np.c_[align, np.exp(10 * (align - 1))] * a[key + "_seen"][use, None]
        return np.c_[x[:, :basic], values.reshape(len(y), -1)].astype("f")

    bank = dict(y=y, u=u, own=a["own_seen"][use])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "age", "distance", "aim", "motion", "past", "only"):
            if split != "strict" and mode in ("only", "motion"):
                continue
            bank[split + "_" + mode] = fit(design(mode), y, tr[:, u], te[:, u], 691, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
