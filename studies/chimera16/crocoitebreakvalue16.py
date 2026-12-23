"""At the shot compare a round predictor and mixtures over contact
and casualties. Train conditional odds exclusively inside each fold."""

import numpy as np
from crocoitebreaknet16 import ROOT, data, development, events, fit, g, sample, torch
from crocoitecontestvalue16 import context

FILE = ROOT / "crocoitebreakvalue-round-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    s = a["s"][::2]
    v = a["v"][::2]
    _, pressure, win, _ = context(z, d, s, np.zeros_like(s), v)
    y = a["y"][::2]
    dead = y[:, 8] > 0
    other = y[:, 9] > 0
    status = np.select([dead & other, dead, other, y[:, 2] > 0, y[:, 1] > 0, y[:, 3] > 0], [6, 4, 5, 3, 2, 1], 0)
    count = events(z)
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    lost = count("dead", 0, end[:, None], clock) > 0
    margin = 5 + lost[:, 5:].sum(1) - lost[:, :5].sum(1)
    labels = np.c_[win, np.eye(7)[status], np.eye(11)[margin], lost].astype("f")
    bank = dict(s=s, v=v, pressure=pressure, win=win, status=status, margin=margin, labels=labels)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "direct", "base"):
            a0 = design("none" if mode == "none" else "full")
            x = np.c_[pressure, a0[::2], a0[1::2, -29:]].astype("f")
            if mode == "base":
                x[:, pressure.shape[1] :] = 0
            y = labels if mode not in ("direct", "base") else labels[:, :1]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (610, 611)], 0)
            bank[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
