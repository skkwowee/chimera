"""Challenge casualty identity with direct aim context and role controls.
Rotate costs separately inside and outside the opening pair."""

import numpy as np
from crocoitecostvalue16 import (
    EDGE,
    NET,
    ROOT,
    SIGN,
    TEN,
    centered,
    context,
    development,
    distribution,
    earliest,
    fit,
    g,
    integrate,
    integrate_subsets,
    riskbank,
    rotate,
    sample,
    torch,
)

FILE = ROOT / "crocoitecoststate-control-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    with np.load(TEN) as b, np.load(NET) as n, np.load(EDGE) as e:
        s, i, j, q, w, live = [b[k] for k in ("s", "i", "j", "q", "w", "live")]
        h = np.full_like(s, 32)
        first = earliest(z, s, h, i, j, s >= 0)
        _, pressure, win, _ = context(z, d, s, h, j)
        dead = np.zeros(live.shape)
        dead[q, w] = b["y"][:, 0]
        bank = dict(s=s, first=first, win=win, live=live)
        r = np.arange(len(s))[:, None]
        perm = rotate(live)
        role = (np.arange(10) == i[:, None]) | (np.arange(10) == j[:, None])
        others = rotate(live & ~role)
        raw = n["full"].astype(float)
        aim = raw[:, :, 14]
        ally = raw[:, :, 12]
        desc = centered(raw, live)

        def side(v):
            return np.c_[v[:, :5].sum(1), v[:, 5:].sum(1)]

        ctx = np.c_[pressure, side(aim), side(ally), side(aim * role), side(aim * ~role)]
        rolefeat = centered(role[:, :, None], live)

        def run(mat, key, cv, predict):
            direct, table = integrate(mat, win, cv, dead @ SIGN + 5, 11)
            count = (table * distribution(risk)).sum(1)
            out = dict(count=count, direct=direct)
            for name, feat in dict(
                aim=desc[:, :, 14:15], role=rolefeat, full=desc, both=np.concatenate([rolefeat, desc], 2)
            ).items():
                base, delta, cost = fit(mat, win, cv, dead, feat)
                inc = cost.sum(2)
                out[name] = predict(base, delta + inc)
                if name in ("aim", "both"):
                    out[name + "_swap"] = predict(base, delta + inc[r, perm])
                    out[name + "_others"] = predict(base, delta + inc[r, others])
                    out[name + "_zero"] = predict(base, delta)
            bank.update({key + "_" + k: v for k, v in out.items()})

        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            risk = riskbank(b, e, split)
            predict = integrate_subsets(risk)
            for tag, mat in (("base", pressure), ("extra", ctx)):
                run(mat, split + "_" + tag, (tr[:, s], te[:, s]), predict)
            print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
