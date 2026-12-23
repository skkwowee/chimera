"""Six versus four groups in the inner calibration split."""

import numpy as np
import pandas as pd
from crocoiteazuritescore16 import FILE as BASE
from crocoiteazuritescore16 import OUT, ROUTE, STREAM, bench, development, sample
from crocoitelapisrepeat16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(BASE) as b, np.load(ROUTE) as f, np.load(STREAM) as old:
        s = f["s"]
        for obj in (a, b, old):
            np.testing.assert_array_equal(s, obj["s"])
        r = z["r"][s]
        y = f["y"][:, 4]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            p = a[key + "pathfit"]
            q = b[key + "pathfit"]
            np.testing.assert_allclose(a[key + "pathfixed"], b[key + "pathfixed"])
            probs = dict(
                four=q,
                six=p,
                mean=(p + q) / 2,
                scale=a[key + "pathscale"],
                direct=a[key + "directfit"],
                fixed=old[key + "online"],
                original=old[key + "feed"],
            )
            for scope, mask in (("all", s >= 0), ("first", f["first"])):
                sample_p = {k: v[mask] for k, v in probs.items()}
                for ref in ("fixed", "four"):
                    bench(rows, d, r[mask], split, scope, sample_p, y[mask], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapiscal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
