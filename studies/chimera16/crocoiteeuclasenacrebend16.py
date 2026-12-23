"""Can a one-dimensional score transformation match a marked process?
Compare a fixed monotone curve, inner-fit logit offsets and round weighting."""

import numpy as np
from crocoiteeuclasenacrecal16 import MARK, NET, OUT, SPLITS, folds, labels, load, log, model
from scipy.special import expit

FILE = OUT / "crocoiteeuclasenacrebend-local.npz"
MODES = ("fixed", "bend", "round", "roundbend", "loglog", "half", "soft")


def main():
    b, z, d, _ = load()
    trade, _, times, plan, tie = labels(b, z)
    eligible = b["alive"].sum(1) >= 3
    r = z["r"][b["s"]]
    out = {}
    with np.load(NET) as a, np.load(MARK) as f:
        for split in SPLITS:
            key = split + "_"
            pp = {name: np.zeros(len(tie)) for name in MODES}
            for train, te, _x, p, _q, _r in folds(b, split, a[split], f):
                tr = train & ~tie & eligible
                counts = np.bincount(r[tr], minlength=r.max() + 1)
                w = 1 / counts[r].clip(min=1)
                w /= w[tr].mean()
                family = np.log1p(1.75 / (1 + p / 0.05))
                score = expit(log(p) + family)
                pp["fixed"][te] = score[te]
                pp["bend"][te] = model(p, trade, tr, te, family[:, None], ridge=1)
                pp["round"][te] = model(p, trade, tr, te, weight=w)
                pp["roundbend"][te] = model(p, trade, tr, te, family[:, None], ridge=1, weight=w)
                pp["half"][te] = (p[te] + model(p, trade, tr, te)) / 2
                pp["soft"][te] = expit(log(p[te]) + 0.7 * (log(model(p, trade, tr, te)) - log(p[te])))
                pp["loglog"][te] = model(p, trade, tr, te, np.log1p(-p.clip(max=0.999))[:, None], ridge=10)
            for name, v in pp.items():
                out[key + name] = np.where(eligible, v, 0.0)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
