"""Top 100 review slots ranked by lead or by any next kill."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitekyaniteclean16 import FILE as CLEAN
from crocoitekyaniteearly16 import FILE


def main():
    rows = []
    with np.load(FILE) as a, np.load(CLEAN) as b:
        np.testing.assert_array_equal(a["s"], b["s"])
        for split in ("strict", "teams", "maps"):
            for mode in ("short", "long"):
                y = a[mode][:, :, 1]
                p = a[split + "_" + mode]
                for name, f in dict(lead=p[:, :, 1], any=p.sum(2), trade=b[split + "_event"].sum(2)).items():
                    j = f.argmax(1)
                    r = np.argsort(-f.max(1), kind="stable")[:100]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            rank=name,
                            n=len(y),
                            positive=y.sum(),
                            selected=len(r),
                            correct=y[r, j[r]].sum(),
                            forecast=f[r, j[r]].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekyanitelead.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
