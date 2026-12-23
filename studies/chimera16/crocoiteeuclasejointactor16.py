"""Per-player near-site transitions, both orientations scored separately."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasejointlaw16 import NET, forecasts
from crocoiteeuclasejointnet16 import CUT, ROUTE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(ROUTE) as b:
        k, u = a["k"], a["u"]
        q = a["q"][k]
        y = a["future"].astype(float)
        now = np.take_along_axis(b["route"][k, 2, u, :, 0], a["order"], axis=1)
        proj = np.take_along_axis(b["route"][k, 3, u, :, 0], a["order"], axis=1)
        groups = units(
            dict(r=z["r"][a["s"]]),
            q,
            dict(all=q >= 0, inside=now[:, 0] >= CUT, edge=np.abs(now[:, 0] - CUT) < 0.08, outside=now[:, 0] < CUT),
        )
        for split in ("strict", "teams", "maps"):
            rates = forecasts(a, split)
            probs = {name: np.minimum(p, 1 - h[:, None] if np.ndim(h) else 1) for name, (p, h) in rates.items()}
            probs.update(linear=(proj >= CUT).astype(float), half=((now + proj) >= 2 * CUT).astype(float))
            score(
                rows,
                d,
                groups,
                split,
                "actor",
                {k: (v - y) ** 2 for k, v in probs.items()},
                ["near", "alternate"],
                "flip",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointactor.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
