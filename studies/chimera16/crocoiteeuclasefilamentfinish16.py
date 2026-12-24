"""Keep unordered pair mass fixed. Evaluate side allocation and propagation to round value."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", store)
    rows = []

    p = read("pair", store)
    c = read("convert", store)
    a, bk = c["forward"], c["reverse"]
    i = p["i"][a]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    event = p["y"][a] | p["y"][bk]
    state = f["state"]
    actual = np.eye(3)[state]
    np.testing.assert_array_equal(i[event], np.flatnonzero(state))
    for k, _, warp in forecasts(b, src):
        m = f[k + "nowmass"]
        t = p[k + "now"][a] * m[i, 1]
        ct = p[k + "now"][bk] * m[i, 2]
        total = t + ct
        vals = {}
        cond = {}
        for tag in [
            "original",
            "space",
            "motion",
            "now",
            "fixed",
            "moved",
            "old",
            "wrong",
            "help",
            "fake",
            "sound",
            "other",
            "half",
        ]:
            old = t / total.clip(1e-25)
            q = old if tag == "original" else (0.5 * (old + c[k + "now"]) if tag == "half" else c[k + tag])
            new = np.c_[m[:, 0], np.add.reduceat(total * q, first), np.add.reduceat(total * (1 - q), first)]
            if tag == "original":
                np.testing.assert_allclose(new, m, atol=1e-6)
            joint = (m[:, 0] - actual[:, 0]) ** 2 + np.add.reduceat(
                (total * q - p["y"][a]) ** 2 + (total * (1 - q) - p["y"][bk]) ** 2, first
            )
            price = (new * f[k + "nowprice"]).sum(1)
            pred = (warp + 0.5 * (price - f[k + "nowdirect"])).clip(0.001, 0.999)
            vals[tag] = np.c_[joint, ((new - actual) ** 2).sum(1), (price - y) ** 2, (pred - y) ** 2]
            cond[tag] = (q[event] - p["y"][a[event]])[:, None] ** 2
        tests = [("now", tag) for tag in ["original", "motion", "old", "wrong", "fixed", "moved"]] + [
            ("help", "now"),
            ("help", "fake"),
            ("sound", "now"),
            ("sound", "other"),
            ("half", "original"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], vals, tests, ["pair", "state", "integrated", "win"])
        for scope, mask in [("all", state > 0), ("soon", f["dt"] <= 32), ("later", f["dt"] > 32)]:
            compare(rows, d, r[state > 0], mask[state > 0], 0, scope, k[:-1], cond, tests, ["conditional"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentfinish.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
