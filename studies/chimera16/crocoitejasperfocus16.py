"""Isolate clock scarcity, defender proximity and site assignment.
All quantities describe the current board. The assigned carrier can
have moved since the feed snapshot that identifies them."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitejasperprice16 import PRIOR, ROOT, ROUTE, development, fields, g, inputs, run, sample, torch
from scipy.special import expit

FILE = ROOT / "crocoitejasperfocus-access-local.npz"


def compact(z, f, mode):
    s = f["s"]
    live = f["live"]
    held = f["held"][:, :, 0]
    has = held.any(1)
    drop = f["drop"]
    loose = drop[:, 0] > 0
    slot = held.argmax(1)
    i = np.arange(len(s))
    if mode == "wrong":
        slot = rotate(live)[i, slot]
    x = z["x"][s, 4 if mode == "old" else 8]
    route = f["dist"][:, :, :, int(mode == "line")]
    d = route[:, :10] if mode == "old" else route[:, 10:20]
    gap = np.linalg.norm(x[:, :, :3] - drop[:, None, 4:7], axis=2)
    gap = np.where(live, gap, 1e5)
    pickup = gap[:, :5].min(1)
    deny = gap[:, 5:].min(1)
    to = np.where(has[:, None], d[i, slot], route[:, 20] + pickup[:, None])
    nearest = to.argmin(1)
    target = 1 - nearest if mode == "far" else nearest
    t = to[i, nearest] / 220 + 3.2
    ct = np.where(live[:, 5:], d[i, 5:, target], 1e5).min(1) / 220
    left = 115 - f["age"]
    deadline = left - t
    busy = (has | loose).astype(float)
    clock = np.c_[expit((10 - left) / 3), expit((25 - left) / 6)]
    access = (
        np.c_[t, np.exp(-t / 6), expit(-deadline / 2), expit(-deadline / 6), np.minimum(deadline, 0).clip(-12)]
        * busy[:, None]
    )
    pressure = np.c_[np.minimum(ct, 20), expit((ct - t) / 3), expit((ct - t) / 3) * expit(deadline / 2)] * busy[:, None]
    release = np.c_[np.exp(-pickup / 600), np.exp(-deny / 600), expit((deny - pickup) / 300)] * loose[:, None]
    return np.c_[
        clock,
        access * (mode != "age"),
        pressure * (mode not in ("age", "reach")),
        release * (mode not in ("age", "reach", "defense")),
    ]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PRIOR) as bank:
        s = f["s"]
        np.testing.assert_array_equal(s, bank["s"])
        delta, terminal = fields(f)
        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in (
                "age",
                "reach",
                "defense",
                "compact",
                "far",
                "line",
                "old",
                "wrong",
                "strong",
                "weak",
                "shrink",
                "plain",
            ):
                if split != "strict" and mode in ("old", "line", "weak"):
                    continue
                extra = compact(z, f, mode)
                if mode in ("shrink", "plain"):
                    extra = inputs(z, f, "still") * (mode == "shrink")
                penalty = dict(strong=480, weak=40, shrink=480, plain=480).get(mode, 120)
                state = np.c_[f["state"], extra]
                result = run(
                    state, delta, f["y"][:, 3:], f["path"], tr[:, s], te[:, s], bank[split], terminal, False, penalty
                )
                out[split + "_" + mode] = result[:, 0]
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
