"""Decompose movement forecast gains into actor state and contact geometry."""

import numpy as np
from crocoiteeuclaseirismotion16 import ACTION, OUT, SPLITS, fit, inputs, sample

FILE = OUT / "crocoiteeuclaseirisview-local.npz"


def main():
    b, z, d, active, path = sample()
    q, p, y, designs = inputs(b, z, active, path)
    with np.load(ACTION) as f:
        geo = f["geometry"][active][q, p]
        state = f["base"][active][q, p, 7:11]
    base = designs["move"]
    out = dict(q=q, p=p, y=y)
    for split in SPLITS:
        tr = b[split + "_tr"][:, active][:, q]
        te = b[split + "_te"][:, active][:, q]
        for name, v in dict(
            move=geo[:, :0],
            state=state,
            geometry=geo,
            view=np.c_[geo, state],
            proximity=geo[:, 4:5],
            screen=geo[:, [0, 1, 2, 3, 5]],
            veil=geo[:, 6:],
        ).items():
            x = np.c_[base, v]
            out[split + "_" + name] = fit(
                x[:, None], np.ones((len(x), 1), bool), y[:, None], tr, te, penalty=8, independent=True
            )[:, 0]
        print(split)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
