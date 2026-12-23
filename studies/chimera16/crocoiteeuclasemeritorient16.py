"""Do turns after demo steps or gunfire identify the next target?"""

import numpy as np
from crocoiteeuclaselumenrisk16 import rotate
from crocoiteeuclasemeritnet16 import SPLITS, choice, load, store
from scipy.special import softmax


def fields(v):
    a = v["aim"]
    old = v["lag"]
    m = v["mask"]
    e = v["enemy"]
    change = a[:, :, 3] - old[:, :, 3]
    earlier = e[:, :, 4:8]
    recent = e[:, :, 8:12]
    near = a[:, :, 0]
    r = np.arange(len(a))[:, None]
    rot = rotate(m)

    def signals(cue):
        walk, shot, hurt, give = cue.transpose(2, 0, 1)
        return np.stack(
            [
                change * walk,
                change * shot,
                change * hurt,
                change * give,
                near * walk,
                near * shot,
                a[:, :, 5] * walk,
                a[:, :, 5] * shot,
            ],
            2,
        )

    base = np.concatenate([e, a, old[:, :, 3:7]], 2)
    yield "history", base
    yield "early", np.concatenate([base, signals(earlier)], 2)
    yield "recent", np.concatenate([base, signals(recent)], 2)
    yield "wrong", np.concatenate([base, signals(earlier[r, rot])], 2)
    yield "both", np.concatenate([base, signals(earlier), signals(recent)], 2)


def main():
    b, _, _, _ = load()
    with np.load(store("quiet")) as f:
        v = dict(f)
    row = v["q"][v["i"]]
    m = v["mask"]
    y = v["order"]
    select = (y.sum(1) == 1) & (m.sum(1) > 1)
    out = {}
    for name, x in fields(v):
        for split in SPLITS:
            tr = b[split + "_tr"][:, row]
            te = b[split + "_te"][:, row].argmax(0)
            w = np.vstack(
                [
                    choice(x[select], y[select], m[select], u[:, select])
                    for u in np.array_split(tr, (len(tr) + 11) // 12)
                ]
            )
            logits = np.einsum("ijk,ik->ij", x, w[te])
            out[split + "_" + name] = softmax(np.where(m, logits, -np.inf), axis=1)
        print(name)
    np.savez(store("orient"), **out)


if __name__ == "__main__":
    main()
