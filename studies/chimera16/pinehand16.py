"""Separate current equipment signals within the Pine site forecast.

Only the listed additions to the personal hand block change. Oak's
global context, active gear and readiness proxies elsewhere remain.
Three-seed strict development refits. Outcome observed only for scoring.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import pandas as pd
import torch
from history16 import OUT, development
from order16 import weights
from pinenet16 import inputs, path, run
from tidetail16 import intervals

CUT = {"zone": [16, 17], "draw": [13, 19], "gun": [*range(13), 14, 15, 18]}


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    z, a = inputs()
    for label, indices in CUT.items():
        h = a["hand"].copy()
        h[:, :, indices] = 0
        run(z, dict(a, hand=h), "strict", label)
    d = development()[0].iloc[z["r"]]
    bank = {}
    for label in ["joint", *CUT]:
        with np.load(path("strict", label)) as f:
            np.testing.assert_array_equal(z["r"], f["r"])
            p = f["cross"].sum(1)
            v = f["chain"].sum(1)
        bank[label] = dict(
            site=np.square(np.eye(7)[z["site"]] - p).sum(1),
            plant=np.square((z["site"] == 4) - p[:, 4]),
            winner=np.square((z["target"] % 2) - v[:, 1::2].sum(1)),
        )
    rows = []
    for task in bank["joint"]:
        for scope, mask in [("all", z["known"]), ("away", z["known"] & ~a["hand"][:, :, 16].any(1))]:
            frame = d[mask]
            w = weights(frame)
            score = bank["joint"][task][mask]
            delta = np.stack([bank[k][task][mask] - score for k in CUT], 1)
            ci = intervals(frame, w, delta)
            for j, k in enumerate(CUT):
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        removed=k,
                        n=len(w),
                        score=w @ score,
                        cost=w @ delta[:, j],
                        low=ci["series_low"][j],
                        high=ci["series_high"][j],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pinehand.csv", index=False, float_format="%.10f")
    print(table.head(9).to_string(index=False))


if __name__ == "__main__":
    main()
