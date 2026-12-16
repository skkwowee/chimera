"""Check chronology, side changes, missing early windows and within-team permutations."""

import numpy as np
import pandas as pd
from openingref15 import anchors
from openplayer15 import build


def main():
    rng = np.random.default_rng(1515)
    d = pd.DataFrame(
        dict(series=1, demo="demo", round=[1, 1, 2, 2, 13, 14, 14, 25], seconds=[10, 15, 10, 15, 15, 10, 15, 10])
    )
    h = rng.normal(size=(len(d), 17, 10, 14)).astype(np.float32)
    h[..., 5] = 100
    count, b = anchors(d, h)
    np.testing.assert_array_equal(count, [0, 0, 1, 1, 0, 1, 1, 0])
    assert not b["other"][:5].any()
    assert b["other"][5].any()
    a = build(d, h)
    assert not a[count == 0].any()
    later = h.copy()
    later[3:, ..., :3] += 10000
    np.testing.assert_array_equal(a[:3], build(d, later)[:3])
    for k, v in anchors(d, later)[1].items():
        np.testing.assert_array_equal(v[:3], b[k][:3])
    order = [3, 2, 1, 0, 4, 8, 6, 9, 7, 5]
    for k, v in anchors(d, h[:, :, order])[1].items():
        np.testing.assert_allclose(v, b[k], atol=1e-7)
    changed = h.copy()
    changed[2, 9:, :, :3] += 10000
    np.testing.assert_array_equal(a[2, :9], build(d, changed)[2, :9])
    print("Opening chronology, half boundary, permutation and frame-prefix tests passed")


if __name__ == "__main__":
    main()
