"""Forecast vacated and replaced coverage of a frozen location."""

import numpy as np
from crocoitehambergiteroute16 import features, fit, g, torch
from crocoitekornerupinelane16 import FILE as LANE
from crocoitekornerupinelane16 import LOCAL, ROOT, development, sample

FILE = ROOT / "crocoitekornerupinehandoff-local.npz"
NAMES = [
    "watch",
    "hold",
    "move",
    "swivel",
    "acquire",
    "actual",
    "leave",
    "vacant",
    "replace",
    "follow",
    "share",
    "kill",
    "return",
    "untraded",
    "lost",
    "hit",
]


def labels(a, y):
    v = a["frozen"]
    initial = v[:, 0]

    def partner(mask):
        return np.repeat(mask.reshape(-1, 4, mask.shape[1]).sum(1), 4, axis=0) - mask > 0

    new = ~initial[:, None] & v
    out = initial[:, None] & ~v
    replace = out & partner(new)
    follow = new & partner(out)
    open_lane = out & ~partner(v)
    overlap = v & partner(v)
    actor = a["actual"]
    result = np.c_[
        v[:, 1:].any(1),
        (v[:, 1:] & v[:, :-1]).any(1),
        a["move"][:, 1:].any(1),
        a["swivel"][:, 1:].any(1),
        new.any(1),
        actor[:, 1:].any(1),
        out.any(1),
        open_lane.any(1),
        replace.any(1),
        follow.any(1),
        overlap[:, 1:].any(1),
        y[:, [1, 3, 4, 2, 0]],
    ]
    return result.astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LANE) as a, np.load(LOCAL) as b:
        for k in ("s", "q", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        target, make, _ = features(z, b)
        y = labels(a, target)
        out = dict(s=a["s"], q=a["q"], u=a["u"], initial=a["frozen"][:, 0], y=y)
    print(y.sum(0), flush=True)
    s = out["s"][out["q"]]
    inputs = {k: make(k) for k in ("full", "wrong", "solo", "base", "reverse", "still", "mute", "silent")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"])]:
            label = y.copy()
            if mode == "direct":
                label[:, :11] = 0
            out[split + "_" + mode] = fit(x, label, tr[:, s], te[:, s], 773, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
