"""Hold architecture and square-root sampling fixed while varying
the training-only auxiliary task. A second seed group estimates how
much of the gain can come from averaging independent predictions.
"""

import time

import numpy as np
from crocoiteorderfactor16 import (
    DUAL,
    ROOT,
    combine,
    development,
    enrich,
    fit,
    g,
    labels,
    mask,
    order,
    prepare,
    reports,
    tensor,
    torch,
    weights,
)

FILE = ROOT / "crocoitepathnet-aux-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    bins, state, a, h = labels(z, data)
    y = order(a, h)
    shot = reports(z, data, "full")[0]
    target = np.zeros((len(y), 6, 9), "f")
    target[:, 0] = np.eye(9)[bins]
    target[:, 1] = np.eye(9)[shot]
    for j, v in enumerate(DUAL):
        i = bins == v
        assert mask()[j, y[i] - 5].all()
        target[i, j + 2, y[i] - 4] = 1
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    ix = data["ix"]
    w = weights(z, data)
    x = make("weapons")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in (
            "direct",
            "repeat",
            "shots",
            "wrong",
            "late",
            "survival",
            "self",
            "simple",
            "motion",
            "weapon_swap",
        ):
            if split != "strict" and name in ("self", "simple"):
                continue
            tar = target.copy()
            if name in ("direct", "repeat", "simple"):
                tar[:, 1] = 0
            if name == "simple":
                tar[:, 2:] = 0
            if name in ("wrong", "late"):
                tar[:, 1] = np.eye(9)[reports(z, data, name)[0]]
            if name == "survival":
                tar[:, 1] = np.eye(9)[state]
            if name == "self":
                tar[:, 1] = tar[:, 0]
            t = tensor(tar)
            xx = make("full") if name == "motion" else make("wrong") if name == "weapon_swap" else x
            seeds = (431, 432, 433) if name == "repeat" else (321, 322, 323)
            p = np.mean([fit(xx, t, np.sqrt(w), tr[:, ix], te[:, ix], seed) for seed in seeds], 0)
            c = p[:, 2:, 1:6]
            q = combine(p[:, 0], c)
            save[split + "_" + name] = q
            save[split + "_" + name + "inner"] = c
            save[split + "_" + name + "bins"] = p[:, 0]
            print(split, name, round(time.monotonic() - start, 2), ((q - np.eye(10)[y]) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
