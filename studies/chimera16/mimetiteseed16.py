"""Mimetite. Replicate the auxiliary comparison with disjoint seeds.
Preserve all ten actors, per-pair inputs and target masks. Repeat the
original and zero weights and average with the previous seed pair.
"""

import time

import numpy as np
from mimetiteweight16 import FILE as REF
from mimetiteweight16 import ROOT, build, designs, development, g, prepare, targets, tensor, torch, train

FILE = ROOT / "mimetiteseed-replicate-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = build(inputs, z)("full")
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    aux = designs(z)["base"]
    y = tensor(np.concatenate([aux, dead[:, :, None]], 2).astype("f"))
    with np.load(REF) as f:
        for key in save:
            np.testing.assert_array_equal(z[key], f[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name, weight in (("base", 0.4), ("none", 0.0)):
                p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, weight) for seed in (861, 862)], 0)
                np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
                old = f[split + "_" + name]
                save[split + "_" + name + "new"] = p
                save[split + "_" + name] = (p + old) / 2
                save[split + "_" + name + "old"] = old
                print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
