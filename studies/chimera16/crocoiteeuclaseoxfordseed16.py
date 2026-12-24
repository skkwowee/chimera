"""Matched parameter counts, starting values and stopping times for all history ablations."""

import numpy as np
from crocoiteeuclaseoxfordnet16 import CORE, DIRECT, JOINT, data, folds, read, store, train, weave


def variants(z):
    fields = CORE.split()
    base = [z[k] for k in fields]
    for tag, keys in [
        ("joint", ()),
        ("core", ()),
        ("state", ("path", "trajectory", "injury", "support")),
        ("now", ("path",)),
        ("still", ("trajectory",)),
        ("clean", ("injury",)),
        ("solo", ("support",)),
    ]:
        x = np.concatenate(
            [arr if key not in keys else np.zeros_like(arr) for key, arr in zip(fields, base, strict=True)], 2
        )
        yield tag, x, DIRECT if tag == "core" else JOINT
    for tag in ["wrong", "lag"]:
        yield tag, np.concatenate([z[tag] if k == "path" else z[k] for k in fields], 2), JOINT
    for tag in ["sound", "swap"]:
        yield tag, np.concatenate(base + [z[tag]], 2), JOINT


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("features", store)
    r = a["r"][z["read"]]
    out = {}
    for tag, x, aux in variants(z):
        for k, tr, te in folds(b, a["src"][z["read"]]):
            probs = np.array([train(x, z, r, tr, te, aux, seed, steps=(50,))[50] for seed in (29, 190, 464)])
            out[k + tag] = probs.mean(0)
            if tag == "joint":
                for n, q in enumerate(probs):
                    out[k + tag + str(n)] = q
        print(tag, flush=True)
    np.savez(store("seed"), **out)


if __name__ == "__main__":
    main()
