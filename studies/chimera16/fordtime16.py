"""Audit independent versus conditional clocks on players outside the duel.

Only held predictions are read. Clipping enforces that a 32..128 tick
death probability cannot exceed total two-second death probability.
Score the three exhaustive states, then each component. Flat weighting
over eligible slots per injury, then equal rounds and series. Diagnostic
contradiction counts are unweighted. No timing cut on outcomes.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights


def main():
    z = read()
    d = development()[0]
    r = z["r"]
    frame = d.iloc[r]
    ids = np.arange(len(r))
    slots = np.arange(10)
    mask = z["live"] & (slots != z["i"][:, None]) & (slots != z["j"][:, None])
    assert mask.any(1).all()
    state = np.stack([z["died"] < 32, (z["died"] >= 32) & (z["died"] <= 128), z["died"] > 128], -1)
    values = {}
    rows = []
    for prefix, names in [
        ("estuarynet", ["mechanics"]),
        ("fordnet", ["press", "wrong", "quiet"]),
        ("fordpath", ["chain", "given", "swap", "pure"]),
    ]:
        for name in names:
            with np.load(OUT / f"{prefix}-strict-{name}-local.npz") as f:
                for field in ("r", "tick"):
                    np.testing.assert_array_equal(f[field], z[field])
                p = f["player224"].astype(float)
            death = p[:, :, 0]
            later = p[:, :, 3]
            conflict = (later > death + 1e-6) & mask
            over = (p[:, :, 2] > p[:, :, 1] + 1e-6) & mask
            if prefix == "fordpath":
                assert not conflict.any() and not over.any()
                np.testing.assert_allclose(p[:, :, 1], p[:, :, 4] + p[:, :, 5], atol=1e-6)
            late = np.minimum(later, death)
            pred = np.stack([death - late, late, 1 - death], -1)
            np.testing.assert_allclose(pred.sum(2), 1.0)
            sq = np.square(pred - state)

            def pool(x, valid=mask):
                return (x * valid).sum(1) / valid.sum(1)

            values[name] = np.stack([pool(sq.sum(2)), pool(sq[:, :, 0]), pool(sq[:, :, 1]), pool(sq[:, :, 2])], 1)
            rows.append(
                dict(scope="all", task="integrity", ref=name, n=mask.sum(), conflicts=conflict.sum(), over=over.sum())
            )
    for scope, take in dict(all=ids, first=first(r >= 0, r, z["tick"])).items():
        sample = frame.iloc[take]
        w = weights(sample)
        for j, task in enumerate(["joint", "early", "late", "live"]):
            for k, loss in values.items():
                if k == "chain":
                    continue
                a = loss[take, j]
                b = values["chain"][take, j]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        n=len(take),
                        ref=k,
                        base=w @ a,
                        chain=w @ b,
                        gain=w @ (a - b),
                        **compare(sample, a - b, w),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "fordtime.csv", index=False, float_format="%.9f")
    print(table.loc[table.ref.isin(["mechanics", "press", "given"])].to_string(index=False))


if __name__ == "__main__":
    main()
