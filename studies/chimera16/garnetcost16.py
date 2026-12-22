"""Garnet. Local public pricing inputs for the 18 injury endings.

Use only +16 clocks for the complementary price model. Keep identical
+16 buy and branch pricing folds for comparison with Beyond. Keep
other clocks out of these logistic fits. Observed opposing purchases
and victim / attacker outcomes are targets or training branches only.
"""

import numpy as np
from garnetbank16 import OUT, SPLITS
from garnetbank16 import load as source
from garnetvalue16 import build, burst, dataset, events, features, logistic, price, scale, solve
from scipy.special import expit

BANK = OUT / "garnetcost-local.npz"


def prepare(data, z, age):
    t = build(data, age)
    i = z["age"] == age
    for key in ("r", "tick", "v"):
        np.testing.assert_array_equal(t[key], z[key][i])
    x, pub, moves, q = features(t, data[0])
    out, dt = events(t, data[-1])
    if age == 16:
        t["burst"] = burst(t, data[-1])[0]
    code = ((out[:, 0] * 3 + out[:, 1] + out[:, 2]) * 3 + out[:, 4]).astype(int)
    result = dict(cost=x, bucket=q, ending=code, deadlines=dt)
    return result, (t, x, pub, moves, q, out, code)


def rates(t, x, pub, moves, q, out, code, s):
    v = np.zeros((len(x), 3, 18), "f")
    dist = np.zeros_like(q)
    for a, b in t["folds"][s]:
        tr = a[t["group"]]
        te = b[t["group"]]
        f = scale(x, tr)(x)
        allx = np.c_[x, pub]
        norm = scale(allx, tr)(allx)
        w = np.stack([logistic(norm[tr], 1 - q[tr, 0]), logistic(norm[tr], q[tr, 2])], 1)
        u, r = np.sort(expit(norm[te] @ w), axis=1)[:, ::-1].T
        dist[te] = np.c_[1 - u, u - r, r]
        v[te] = price(f[tr], f[te], q[tr], t["win"][tr].astype("f"), code[tr], 18)
    p, _ = solve(t, s, x, pub, moves, q, out)
    return {
        "price_" + s: v,
        "buy_" + s: dist,
        **{k + "_" + s: p[k] for k in ("beyond", "direct", "rescue", "shrink", "inferred")},
    }


def main():
    z = source()
    data = dataset()
    parts = []
    result = {k: z[k][z["age"] == 16] for k in ("r", "tick", "v", "age")}
    for age in (16,):
        u, aux = prepare(data, z, age)
        parts.append(u)
        if age == 16:
            for s in SPLITS:
                print("pricing", s, flush=True)
                result.update(rates(*aux, s))
    for k in parts[0]:
        result[k] = np.concatenate([d[k] for d in parts])
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
