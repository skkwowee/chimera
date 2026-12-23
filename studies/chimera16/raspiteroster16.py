"""Raspite. Refit two-second casualty sets from compact pair features.
Two seeds, no active weapon parser. Condition on the first kill, the
trade and subsequent deaths as in Pyromorphite. Marginals inform
the independent first-injury clock. Development only.
"""

import time

import numpy as np
from pyromorphitenet16 import ROOT, SETS, development, g, prepare, targets, tensor, torch, train

FILE = ROOT / "raspiteroster-law-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("stride", "current", "reverse", "noevents"):
            if split != "strict" and name in ("reverse", "current"):
                continue
            if name == "noevents":
                x = inputs["stride"].clone()
                x[:, :, [9, 10, 11, 12, 13, 23, 24, 25, 26, 27, 31, 38]] = 0
            else:
                x = inputs[name]
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, 0.0) for seed in (761, 762)], 0)
            joint = p[:, :36].reshape(-1, 6, 6)
            for j in (0, 1):
                v = p[:, 36 + j * 32 : 68 + j * 32]
                np.testing.assert_allclose(v @ np.eye(6)[SETS.sum(1)], joint.sum(2 - j), atol=2e-6)
                assert (v @ SETS)[~z["live"][:, j * 5 : j * 5 + 5]].max() < 1e-6
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
