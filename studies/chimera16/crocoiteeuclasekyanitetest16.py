"""Check shot cutoff, gap bounds, cue alignment and conservation."""

import numpy as np
from crocoiteeuclasekyaniteburst16 import clocks, options
from crocoiteeuclasekyanitemix16 import combine
from crocoiteeuclasekyaniteshot16 import DATA, FILE, SPLITS
from crocoiteeuclasekyaniteshot16 import options as firing
from crocoiteeuclasekyaniteturn16 import options as turning


def main():
    stream = np.array([50, 94, 100, 105, 106, 120])
    query = np.array([100, 104, 112, 146])
    v = clocks(stream, query)
    np.testing.assert_allclose(v[0], clocks(stream[:3], query[:1])[0])
    np.testing.assert_array_equal(v[:, 4:6], [[1, 1], [1, 1], [0, 0], [0, 0]])
    assert v[0, 2] == np.float32(2 / 6)
    assert v[1, 6] == np.float32(2 / 12)
    with np.load(DATA) as f:
        b = dict(f)
    base = firing(b)
    burst = options(b)
    np.testing.assert_array_equal(burst["hist"][..., [0, 1, 2, 8, 9, 10]], base["shot"])
    motion = turning(b)
    np.testing.assert_allclose(motion["turn"] + motion["move"], motion["total"], atol=1e-6)
    with np.load(FILE) as a:
        for split in SPLITS:
            x = a[split + "_zero_rate"]
            y = a[split + "_shot_rate"]
            z = combine(x, y)
            np.testing.assert_allclose(z.sum(2), x.astype(float).sum(2), atol=1e-12)
            np.testing.assert_allclose(combine(y, y), y, atol=1e-12)
            assert not z[~b["mask"]].any()
    print("cutoff, decomposition and conservation passed")


if __name__ == "__main__":
    main()
