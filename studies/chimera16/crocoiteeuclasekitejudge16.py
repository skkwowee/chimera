"""Named pickup predictions before the pickup, including no-pickup outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclaseirischase16 import FILE as IRIS
from crocoiteeuclasejadeeval16 import score
from crocoiteeuclasekiteguard16 import FILE, OUT, SPLITS, data
from crocoitefeedscore16 import units


def main():
    b, z, d, active, path = data()
    rows = []
    with np.load(FILE) as f, np.load(IRIS) as a:
        for h in (0, 16, 32):
            k = str(h) + "_"
            ix = f[k + "ix"]
            ids, r = np.unique(z["r"][path["s"][ix]], return_inverse=True)
            age = path["age"][ix]
            plan = units(dict(r=ids), r, dict(all=r >= 0, fresh=age == 0, prior=age > 0))
            y = f[k + "y"]
            for split in SPLITS:
                key = k + split + "_"
                val = {}
                for name in f:
                    if not name.startswith(key):
                        continue
                    p = f[name]
                    if name[len(key) :] in ("move", "contact"):
                        np.testing.assert_allclose(p, a[name], atol=1e-8)
                    val[name[len(key) :]] = np.c_[((p - y) ** 2).sum(1), (p.sum(1) - y.sum(1)) ** 2]
                for ref in ("same", "move"):
                    score(rows, d, plan, split, "guard" + str(h), val, ["actor", "any"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekitejudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
