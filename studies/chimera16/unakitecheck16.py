"""Verify the reverse links against Topaz and compare Ruby outcomes.
Past-only links must agree with a separate forward scan. Test roster
membership, both target names, deadlines and fold isolation.
"""

import numpy as np
from rubynet16 import SPLITS, load, targets
from topaznet16 import targets as forward
from unakitenet16 import previous


def main():
    z, _ = load()
    t = targets(z)
    old = forward(z)
    earlier = previous(z)
    ids = np.arange(len(earlier))
    same = ids.copy()
    index = {tuple(z["kills"][j]): j for j in ids[z["active"]]}
    for j in ids[old["ahead"] & (old["one"] < 50)]:
        k = index.get((z["r"][j], z["tick"][j] + old["lag"][j], old["source"][j], old["victim"][j]))
        if k is None or not t["even"][k]:
            continue
        assert same[k] == k
        same[k] = j
    np.testing.assert_array_equal(same, earlier)
    new = ids[earlier != ids]
    past = earlier[new]
    diff = z["tick"][new] - z["tick"][past]
    assert (diff > 0).all() and (diff <= 320).all()
    np.testing.assert_array_equal(z["r"][new], z["r"][past])
    for s in SPLITS:
        for k in ("train", "test"):
            np.testing.assert_array_equal(z[k][s][:, new], z[k][s][:, past])
    goal = np.where(t["source"][new] < 10, t["victim"][new] * 5 + t["source"][new] % 5, 50)
    np.testing.assert_array_equal(goal, old["two"][past])
    np.testing.assert_array_equal(z["j"][new], old["victim"][past])
    np.testing.assert_array_equal(z["i"][new], old["source"][past])
    print("matched, named, prior lag ticks", len(new), (goal < 50).sum(), np.quantile(diff, [0, 0.5, 1]))


if __name__ == "__main__":
    main()
