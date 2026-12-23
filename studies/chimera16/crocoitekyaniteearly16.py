"""Forecast next pair split by lead to first post-read damage."""

import numpy as np
from crocoitekyanitenet16 import FILE as NET
from crocoitekyanitenet16 import LABEL, ROOT, build, development, fit, g, sample, torch
from crocoitekyanitereact16 import response

FILE = ROOT / "crocoitekyaniteearly-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s = a["s"]
    with np.load(NET) as f, np.load(LABEL) as b:
        y = f["target"].sum(2)
        lag = np.minimum(b["hit"], b["back"]).reshape(-1, 40)
        assert (lag[y > 0] <= f["time"][y > 0]).all()
    out = dict(s=s)
    design = response(z, a, True)
    base = make("mute")
    x = np.c_[base[:, :-48], base[:, -12:], design("event")].astype("f").reshape(len(s), 40, -1)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, t in (("short", 48), ("long", 64)):
            target = np.stack([y * (lag < t), y * (lag >= t)], 2)
            out[mode] = target
            out[split + "_" + mode] = fit(x, target, tr[:, s], te[:, s], 659)
            print(split, mode, target[:, :, 1].sum(), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
