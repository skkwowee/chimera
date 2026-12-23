"""Re-read the same kill at +125, +250, +500 ms while still live preplant.
Update the survivor set for every arm and keep the original two-second deadline."""

import numpy as np
from crocoiteeuclaseflankdata16 import degrees, rotate
from crocoiteeuclaseflanknet16 import DATA, ROOT, development, features, fit, g, sample, torch

FILE = ROOT / "crocoiteeuclaseflanklag-local.npz"
DELAYS = (8, 16, 32)


def read(z, b, delay):
    j = np.searchsorted(z["off"], delay)
    assert z["off"][j] == delay
    s = b["s"]
    alive = z["x"][s, j, :, 5] > 0
    ok = (
        alive[np.arange(len(s)), b["p"]]
        & alive[:, :5].any(1)
        & alive[:, 5:].any(1)
        & (z["t"][s] + delay < z["plant"][s])
        & (z["remaining"][s] > delay)
    )
    r = {k: v[ok] for k, v in b.items()}
    s = r["s"]
    v = r["v"]
    u = r["p"][:, None]
    row = np.arange(len(s))[:, None]
    r["live"] = alive[ok][row, v]
    assert (r["lag"] > delay).all() and not r["y"][~r["live"]].any()
    r["order"] = rotate(r["live"])[:, :5]
    init = features(r)["full"]
    for name, offset in (("now", delay), ("prev", delay - 8), ("old", delay - 16)):
        i = np.searchsorted(z["off"], offset)
        assert z["off"][i] == offset and z["hs"][i - 1] == offset
        a = z["x"][s, i]
        angle = degrees(a)
        dist = np.linalg.norm(a[row, v, :3] - a[row, u, :3], axis=2)
        aim = angle[row, v, u]
        line = z["view"][s, i - 1][row, v, u]
        sight = line & (aim <= 45) & (a[row, v, 14] <= 0)
        r[name] = np.stack([dist, aim, sight, angle[row, u, v], line], 2)
    prev = z["x"][s, np.searchsorted(z["off"], delay - 8)]
    fixed = z["x"][s, j].copy()
    fixed[:, :, 3:5] = prev[:, :, 3:5]
    r["bearing"] = degrees(fixed)[row, v, u]
    r["own"] = np.linalg.norm(prev[row, v, :3] - fixed[row, u, :3], axis=2)
    modes = features(r)
    bank = {k: modes[k] for k in ("full", "move", "turn", "close", "wrong", "stale", "yaw", "walk", "history")}
    bank["init"] = init
    return r, bank


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(DATA) as a:
        b = dict(a)
    out = {}
    for delay in DELAYS:
        r, bank = read(z, b, delay)
        s = r["s"]
        out[str(delay) + "_s"] = s
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name, x in bank.items():
                out[str(delay) + "_" + split + "_" + name] = fit(x, r["live"], r["y"], tr[:, s], te[:, s])
            print(delay, split, len(s), r["y"].sum(), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
