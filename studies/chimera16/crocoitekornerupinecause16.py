"""Does knowing the killer location absorb the shot effect?
Add identical opening landmarks to every arm and test pre/post shots."""

import numpy as np
from crocoitekornerupinenet16 import EVENTS, LOCAL, ROOT, builder, development, fit, g, sample, torch

FILE = ROOT / "crocoitekornerupinecause-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as f, np.load(EVENTS) as b:
        a = {k: f[k] for k in ("s", "q", "u", "killer", "dead", "y", "own", "told")}
        for k in ("s", "q", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        a["available"] = b["available"]
        e = b["events"]
    i = a["s"][a["q"]]
    u = a["u"]
    owner = a["killer"]
    pos = z["x"][i, 3, owner, :3]
    eye = z["x"][i, 8, u]
    gap = pos - eye[:, :3]
    weight = np.exp(-np.linalg.norm(gap, axis=1) / 1300)
    angle = np.arctan2(gap[:, 1], gap[:, 0]) - np.deg2rad(eye[:, 3])
    cos = np.cos(angle)
    sin = np.sin(angle)
    extra = np.stack([np.c_[weight, cos, weight * cos, sign * sin, sign * weight * sin] for sign in (1, -1)], 1).astype(
        "f"
    )
    make = builder(z, a, e)
    shot = make("shot")
    mute = make("mute")
    own = e[:, 1] == owner[e[:, 0].astype(int)]
    pre = e[:, 4] <= 0
    inputs = {}
    for mode, events in dict(killer=own, others=~own, pre=pre, post=~pre).items():
        inputs[mode] = builder(z, a, e[events])("shot")
    inputs.update(mute=mute, shot=shot, steps=make("exact"), zero=mute, plain=shot)
    s = np.repeat(i, 2)
    y = a["y"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, value in inputs.items():
            geo = extra * int(mode not in ("zero", "plain"))
            x = np.c_[value, geo.reshape(len(s), -1)]
            a[split + "_" + mode] = fit(x, y.reshape(len(s), -1), tr[:, s], te[:, s], 787, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
