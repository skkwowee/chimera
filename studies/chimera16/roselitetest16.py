"""Roselite. Which information predicts a specific reply?
Keep the joint opening and return architecture fixed. Remove selected
blocks including derived support where needed. Rotate living targets'
extra pressure estimates only. Read attacks from the eligible pose.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from roselitechain16 import ROOT, development, g, prepare, rotate, support, targets, tensor, torch, train

FILE = ROOT / "roselitetest-ablate-local.npz"


def variants(inputs, z):
    build = support(inputs, z)
    full = build("joint")

    def make(name):
        if name in ("pair", "wrong", "blind", "before", "after"):
            return build(name)
        x = full.clone()
        if name in ("silent", "sound"):
            # 9..13 are shot, incoming, outgoing, kill and step per slot.
            for i in (0, 14):
                x[:, :, i + 9] = 0
                x[:, :, i + 13] = 0
                if name == "silent":
                    x[:, :, i + 10 : i + 13] = 0
            if name == "silent":
                x[:, :, [31, 38]] = 0
        if name == "static":
            x[:, :, 54:66] = 0
            x[:, :, 78:] = 0
        if name == "kit":
            x[:, :, 66:] = 0
        if name == "aim":
            x[:, :, [29, 30, 34, 36, 37, 41]] = 0
            x[:, :, 78:] = 0
        return x

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = variants(inputs, z)
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    rot = tensor((rotate(z["live"]) % 5).reshape(-1, 2, 5)[:, ::-1].copy())
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "pair", "wrong", "silent", "sound", "static", "kit", "aim", "before", "after"):
            if split != "strict" and name in ("silent", "sound", "kit", "aim", "before", "after", "wrong"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), rot, tr, te, seed, "chain") for seed in (761, 762)], 0)
            assert np.isfinite(p).all() and (p[:, 51:].sum(1) < 1.00001).all()
            assert p[:, 51:][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(
                split, name, round(time.monotonic() - start, 2), ((p[:, 51:].sum(1) - (b > 0)) ** 2).mean(), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
