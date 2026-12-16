"""Verify objective features and score the arrival controls."""

import numpy as np
from arrivalwin15 import MODES, make
from checkterritory15 import main
from swing15 import DEST

if __name__ == "__main__":
    data = np.load(DEST / "arrival.npy", mmap_mode="r")[0, :96]
    mask = np.ones(data.shape[:3], bool)
    assert np.isfinite(data).all()
    for mode in MODES:
        a = make(data, mask, mode)
        assert a.shape == (len(data), 5, 10, 19) and a.dtype == np.float32
        assert (a == 0).all() if mode == "zero" else True
    np.testing.assert_allclose(make(data, mask, "route")[:, -1], make(data, mask, "snapshot")[:, -1])
    print("Objective inputs checked", flush=True)
    main("arrivalwin", MODES)
