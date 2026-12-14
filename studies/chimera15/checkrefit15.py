"""Compare the compact refit against every selected development forecast."""

import numpy as np
import pandas as pd
from reproduce15 import cached, main
from swing15 import DEST


def check():
    main()
    expected = pd.read_csv(DEST / "selected.csv")
    actual = pd.read_csv(DEST / "refit.csv")
    pd.testing.assert_frame_equal(expected, actual, rtol=0, atol=1e-7)
    with np.load(DEST / "refit.npz") as fresh:
        for key, ref in zip(("change", "side"), cached(), strict=True):
            delta = np.abs(fresh[key] - ref)
            print(key, delta.shape, delta.max(), delta.mean())
            np.testing.assert_allclose(fresh[key], ref, rtol=0, atol=1e-5)


if __name__ == "__main__":
    check()
