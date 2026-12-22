"""Export the complete development casualty distribution for Bayberry.

Regenerate the Bastnasite exposure network on each split. Require
the original summary arrays to reproduce exactly before emitting the
full 1,024-state law for that split. No model or score selection.
"""

from bastnasitenet16 import OUT, main, np
from bastnasitenet16 import path as old


def path(s):
    return OUT / f"monazitegun-{s}-local.npz"


def emit(s, key, data, law):
    assert key == "learn"
    with np.load(old(s, key)) as ref:
        assert set(ref.files) == set(data)
        for k in ref.files:
            np.testing.assert_array_equal(ref[k], data[k])
    np.savez(path(s), e=data["e"], law=law)


if __name__ == "__main__":
    main(emit)
