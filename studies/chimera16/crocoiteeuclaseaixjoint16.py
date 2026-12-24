"""All subsets of eligible responders, including simultaneous alignments. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import fit, folds
from crocoiteeuclaseaixrace16 import build, data, read, sat, store, weave
from crocoiteeuclasesateentime16 import OUT, compare


def score(p, y, h, count):
    # With probability rho, a single uniform draw gates all teammate responses.
    slot = np.arange(len(h)) - (count.cumsum() - count)[h]
    grid = np.zeros((len(count), count.max()))
    grid[h, slot] = p
    obs = np.bincount(h, y * (1 << slot)).astype(int)
    independent = np.ones((len(count), 1))
    high = np.ones_like(independent)
    low = np.zeros_like(independent)
    for q in grid.T:
        q = q[:, None]
        independent = np.hstack([independent * (1 - q), independent * q])
        high = np.hstack([high, np.minimum(high, q)])
        low = np.hstack([np.maximum(low, q), low])
    shared = np.maximum(high - low, 0)
    multiple = np.array([j.bit_count() >= 2 for j in range(shared.shape[1])])
    for weight in (0, 0.1, 0.25):
        pred = (1 - weight) * independent + weight * shared
        np.testing.assert_allclose(pred.sum(1), 1)
        yield (
            weight,
            np.c_[
                1 + (pred**2).sum(1) - 2 * pred[np.arange(len(obs)), obs],
                (pred[:, 0] - (obs == 0)) ** 2,
                (pred[:, multiple].sum(1) - multiple[obs]) ** 2,
            ],
        )


def main(export=False):
    out = {}
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("field", store)
    move = z["move"]
    l["eligible"] &= (move[:, 6] * 180 <= 5) & ~read("field", sat)["wall"].any(1)
    order, reads, h, count, alt = build(a, l)
    base = np.c_[z["base"][:, :5], z["vision"][:, :2]][order]
    motion = move[order, :8]
    core = np.c_[base, motion]
    r = a["r"][reads]
    ok = count >= 2
    test = ok & (reads < len(src))
    keep = ok[h]
    i = reads[h[keep]]
    rows = []
    for tag, end in [("half", 28), ("full", 60)]:
        y = l["delay"][order] <= end
        hits = np.bincount(h, y)
        print(tag, test.sum(), sum(test & (hits >= 2)))
        for k, tr, te in folds(b, a["src"]):
            w = tr[:, i].astype("f") / np.bincount(r[ok])[r[h[keep]]].astype("f") / count[h[keep]].astype("f")
            vals = {}
            for name, x in dict(
                state=base,
                move=core,
                swap=np.c_[base, motion[alt]],
                sound=np.c_[core, z["gun"][order, :2], z["foot"][order, :2]],
            ).items():
                p = np.zeros(len(y))
                p[keep] = fit(x[keep], y[keep], w, te[i])
                if export:
                    full = np.zeros(len(a["i"]))
                    full[order] = p
                    out[k + tag + name] = full
                for rho, value in score(p, y, h, count):
                    if rho == 0:
                        vals[name] = value
                    elif name == "move":
                        vals["shared" + str(int(100 * rho))] = value
                    else:
                        break
            compare(
                rows,
                d,
                r,
                test,
                0,
                tag,
                k[:-1],
                vals,
                [(t, "move") for t in ["state", "swap", "sound", "shared10", "shared25"]],
                ["subset", "any", "multiple"],
            )
            print(k, flush=True)
    if export:
        return out
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixjoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
