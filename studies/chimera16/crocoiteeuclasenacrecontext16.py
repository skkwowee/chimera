"""Nested forecast residuals on geometry, firing, step and damage cues."""

import numpy as np
from crocoiteeuclasenacrecal16 import MARK, NET, OUT, SPLITS, folds, labels, load, model
from crocoiteeuclasenacresign16 import FILE as SIGN
from crocoiteeuclasenacresign16 import MODES as NAMES

FILE = OUT / "crocoiteeuclasenacrecontext-local.npz"
MODES = (*NAMES, "weak", "strong", "only")


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    eligible = b["alive"].sum(1) >= 3
    out = {}
    with np.load(NET) as a, np.load(MARK) as f, np.load(SIGN) as g:
        inputs = dict(g)
        for split in SPLITS:
            key = split + "_"
            pp = {name: np.zeros(len(tie)) for name in MODES}
            for train, te, _x, p, _q, _r in folds(b, split, a[split], f):
                tr = train & ~tie & eligible
                for name in MODES:
                    features = np.log1p(inputs.get(name, inputs["response"]))
                    ridge = {"weak": 20, "strong": 500}.get(name, 120)
                    pp[name][te] = model(p, trade, tr, te, features, ridge, name != "only", direct=name == "only")
            for name, v in pp.items():
                assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
                out[key + name] = np.where(eligible, v, 0.0)
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
