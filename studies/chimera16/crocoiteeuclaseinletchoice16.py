"""Conditional second matchup given a hypothetical first pair and the existence of a second kill."""

import numpy as np
from crocoiteeuclasearcbranch16 import ALLOW
from crocoiteeuclasehingeduel16 import INDEX, OUT
from crocoiteeuclasehingematch16 import SPLITS, G, R, T, V, blocks, data, gpu, load, solve


def store(k):
    return OUT / ("crocoiteeuclaseinlet" + k + "-local.npz")


TAGS = ("base", "range", "wrong", "old", "aim", "turn", "separate", "shared")


def design(fields, tag):
    if tag == "range":
        return fields["aim"][:, :, : fields["base"].shape[2] + 1]
    return fields[tag if tag in fields else "turn"]


def main():
    b, z, _, _ = load()
    f = data()
    blocks0 = dict(blocks(b, z, f))
    r, j = np.where(f["y"] & f["keep"][:, None])
    s, u = np.where(f["follow"] & f["keep"][:, None])
    first = f["labels"][s, 0]
    assert np.array_equal(ALLOW[:, T], ALLOW[:, R])
    repeat = ((G[:, None] == G[T]) | (G[:, None] == V[T])).astype(float)
    row = np.r_[r, s]
    mask = np.vstack([f["mask"][r][:, T], f["mask"][s][:, T] & ALLOW[first][:, T]])
    y = np.eye(25)[INDEX[np.r_[j, u]]]
    assert not y[~mask].any()
    out = {}
    for name in TAGS:
        x = design(blocks0, name)[row]
        h = x.shape[2]
        flag = np.pad(repeat[first], ((len(r), 0), (0, 0))) * 3
        if name == "separate":
            a = np.dstack([x, flag])[len(r) :]
        elif name == "shared":
            a = np.dstack([x, flag])
        else:
            a = np.dstack([x, flag, 0.5 * x * (np.arange(len(row)) >= len(r))[:, None, None]])
        start = len(r) if name == "separate" else 0
        a = gpu(a)
        for split in SPLITS:
            tr = b[split + "_tr"][:, row[start:]]
            w = np.vstack(
                [
                    solve(a, gpu(mask[start:]).bool(), gpu(y[start:]), part)
                    for part in np.array_split(tr, (len(tr) + 4) // 5)
                ]
            )
            if w.shape[1] > h + 1:
                w[:, :h] += 0.5 * w[:, h + 1 :]
            out[split + "_" + name] = np.c_[w[:, :h], 3 * w[:, h]]
        print(name)
    np.savez(store("choice"), **out)


if __name__ == "__main__":
    main()
