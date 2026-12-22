"""Sugilite. Do route assignments improve the gated death forecasts?

Assess role, timing and controls on delayed untraded gun losses.
Series bootstrap with fixed development fits. Brier sums over slots,
victim scores marginalize shooter, net scores use signed difference.
"""

import numpy as np
import pandas as pd
from iolitescore16 import data, record, scope, scores
from sugilitenet16 import OUT, SPLIT, TEST, add, path, previous, read


def main():
    z = add(data())
    use = scope(z)
    _, idx = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert use["once"][idx].all()
    cut = dict(pre=use["once"] & ~z["post"], post=use["once"] & z["post"])
    rows = []
    for s in SPLIT:
        a = read(z, s, "route", path)
        q = scores(z, a)
        record(rows, z, s, "route", "heads", q, scores(z, a, True), use)
        ref = scores(z, read(z, s, "gate", previous))
        record(rows, z, s, "route", "gate", q, ref, {**use, **cut})
        for k in ("basic", "blank") + (TEST[1:] if s == "strict" else ()):
            other = scores(z, read(z, s, k, path))
            record(rows, z, s, "route", k, q, other, {**use, **cut} if k in ("blank", "basic") else use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sugilitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='late_safe' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
