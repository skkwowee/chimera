"""Erythrite. Does recent orientation improve forecasts of the next roster?
Linarite movement and heading views. Use the same two-second linked
opening model on identical widths. No future movements are supplied.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from erythritenet16 import ROOT, development, g, prepare, targets, tensor, torch, train
from linaritemove16 import history

FILE = ROOT / "erythritemotion-counts-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = history(inputs, z)
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "still", "remaining", "move", "wrong", "reverse"):
            if split != "strict" and name in ("still", "move", "wrong", "reverse"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
