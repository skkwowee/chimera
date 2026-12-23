"""Single-threaded regularized logistic replication of the mixture test."""

import numpy as np
from crocoitebondnet16 import build, development, g, sample
from crocoitebondscore16 import OUT, run
from crocoitecontestvalue16 import m


def fit(x, y, tr, te):
    result = np.zeros(len(y))
    for train, test in zip(tr, te, strict=True):
        xx, st = m.transform(x, train)
        coef = m.logistic(xx, y[train], penalty=80)
        result[test] = m.expit(st(x[test]) @ coef)
    return result


def main():
    z = sample()
    d = development()[0]
    a, make = build(z)
    q, w, y = a["q"], a["w"], a["y"]
    kk = w == a["p"][q]
    flag = np.zeros(len(z["r"]), bool)
    flag[q[kk]] = y[kk, 0] > 0
    b = a.copy()
    x = make("full").astype(float)
    # Keep the same evidence across both arms of the conditional model.
    print(x.shape, flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train = tr[:, q]
        test = te[:, q]
        a[split + "_full"] = np.column_stack([fit(x, y[:, k], train, test) for k in (0, 1)])
        b[split + "_full"] = np.column_stack(
            [fit(x, y[:, 0], train & ~kk & (flag[q] == i), test) for i in (False, True)]
        )[:, :, None]
        print(split, flush=True)
    from crocoitebondnet16 import ROOT

    np.savez(
        ROOT / "crocoitebondlinear-heads-local.npz",
        **{k: v for k, v in a.items() if k.endswith("_full")},
        **{"branches_" + k: v for k, v in b.items() if k.endswith("_full")},
    )
    run(z, d, a, b).to_csv(OUT / "crocoitebondlinear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
