"""Hematite. Exhaustive death clock reduction and predictor boundary.

Flip or rotate every future label, price and hidden impact cell.
Rebuilding each input must leave the friendly feature tensor intact.
This tests the bank interface only. Raw feature provenance is separate.
"""

import numpy as np
from hematiteclock16 import MAIN as CLOCK
from hematiteclock16 import TEST as EXTRA
from hematiteclock16 import encode
from hematitenet16 import MAIN, TEST, features, load
from hematiteorder16 import coarse, labels


def main():
    z = load()
    code = labels(z, "order")
    n = np.arange(84)
    expected = (n // 21 > 0) * 9 + np.array([0, 1, 2, 1, 2, 1, 2])[n // 3 % 7] * 3 + n % 3
    eye = np.eye(85)[:84]
    np.testing.assert_array_equal(coarse(eye), np.eye(19)[expected])
    np.testing.assert_array_equal(expected[code], z["ending"])
    np.testing.assert_array_equal(encode(z) % 6, z["code"] % 6)
    keys = (
        "win",
        "lag",
        "kill",
        "shot",
        "lost",
        "code",
        "fresh",
        "rescue",
        "label",
        "ending",
        "deadlines",
        "again",
        "fatal",
        "first",
        "vanish",
        "bucket",
    )
    w = {
        k: (np.roll(v, 17, axis=0) if k in keys or k.startswith(("y_", "price_", "buy_", "beyond_", "direct_")) else v)
        for k, v in z.items()
    }
    for key in sorted(set(MAIN + TEST + CLOCK + EXTRA + ("order", "target"))):
        a = features(z, key)
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, features(w, key))
    print(len(n), len(code), int(z["fresh"].sum()), "verified")


if __name__ == "__main__":
    main()
