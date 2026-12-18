"""Perturb later observations to audit the turn inputs, then check aggregate scores."""

import numpy as np
import pandas as pd
from chainaux16 import frame
from history16 import OUT, development


def main():
    _, h, _, _ = development()
    h = h[:256].copy()
    seen = np.load(OUT / "pastview-local.npz")["possible"][:256]
    rng = np.random.default_rng(17)
    for t in (-4, -3, -2):
        initial = frame(h, seen, t)
        alt = h.copy()
        alt[:, t + 1 :] = rng.normal(size=alt[:, t + 1 :].shape)
        view = seen.copy()
        view[:, t + 1 :] = ~view[:, t + 1 :]
        changed = frame(alt, view, t)
        for j in range(4):
            np.testing.assert_array_equal(initial[j], changed[j])
        assert np.any(initial[4] != changed[4])
        assert np.any(initial[1] != initial[2])
        assert not (initial[5] & ~initial[3]).any()
    print("Historical feature checks passed")
    df = pd.read_csv(OUT / "chainaux.csv")
    assert len(df) == 8 and not df.duplicated(["split", "mode"]).any()
    assert df.turn_brier.isna().equals(df["mode"] == "no_aux")
    assert np.isfinite(df[["pair_nll", "brier", "ece"]]).all().all()
    for split, part in df.groupby("split"):
        assert set(part["mode"]) == {"direct", "chain", "peer", "no_aux"}
        base = pd.read_csv(OUT / "fallvalue.csv")
        ref = base.loc[(base.split == split) & (base.control == "uniform"), "brier"].item()
        np.testing.assert_allclose(part.brier + part.gain, ref, atol=1e-10)
    print("Forecast checks passed")


if __name__ == "__main__":
    main()
