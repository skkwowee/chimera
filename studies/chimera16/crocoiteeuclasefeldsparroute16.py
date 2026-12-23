"""Transport reply identity mass into terminal paths, holding reply odds fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatedecompose16 import decompose
from crocoiteeuclasefeldsparanswer16 import FILE, OUT, SPLITS, data, load, predict, score
from crocoiteeuclaseonyxedgeprice16 import PRICE, compile_process, values


def main():
    b, z, d, plan = load()
    n, k, y, good, reply, lag, cuts, ids, r, t = data(b, z)
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    call = compile_process(responder=True)
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            key = split + "_cover"
            paths = np.zeros((len(n), 6, 46))
            status = call(
                len(n),
                4,
                np.ascontiguousarray(a[key + "_rate"].transpose(0, 3, 1, 2), dtype=float),
                roster,
                np.ascontiguousarray(k, dtype=np.int32),
                paths,
            )
            assert status == 0
            p = predict(a, key, n, k)
            mass = paths[:, :, :36].sum(2)
            np.testing.assert_allclose(mass[:, :5], p["rate"], atol=1e-8)
            raw = a[key]
            np.testing.assert_allclose(paths.sum(1), np.c_[raw[:, 39:], raw[:, :10]], atol=1e-8)
            val = {}

            def norm(x):
                return x / x.sum(1, keepdims=True).clip(1e-80)

            base = mass[:, :5]
            for kind in ["rate", "mix", "seq"]:
                q = p[kind]
                for label, who in dict(natural=q, freeze=base, equal=(base > 0), square=q**2).items():
                    target = np.c_[norm(who) * q.sum(1, keepdims=True), 1 - q.sum(1)]
                    w = np.divide(target, mass, out=np.ones_like(mass), where=mass > 0)
                    v = np.einsum("nki,nk->ni", paths, w)
                    np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-7)
                    assert np.all(v[:, 36:] <= b["alive"] + 1e-7)
                    err = v[:, 36:] - b["y"].any(2)
                    val[kind + label] = np.c_[
                        values(b, v, f[split + "_count_price"])[:, :5], decompose(err)[:, 1], err[n, k] ** 2
                    ]
            for ref in ("ratenatural", "mixnatural", "seqnatural"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "route",
                    val,
                    ["win", "log", "dead", "swing", "count_log", "within", "killer"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefeldsparroute.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
