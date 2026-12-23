"""Recover the distribution over lost player subsets. Keep all nonzero masks."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasehelixlaw16 import compile_process, predict
from crocoiteeuclasekyaniteshot16 import DATA, OUT, SPLITS
from crocoiteeuclasekyaniteshot16 import FILE as SHOT

FILE = OUT / "crocoiteeuclaselapismask-local.npz"
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)


def main():
    call = compile_process()
    export = compile_process(rosters=True)
    out = {}
    with np.load(DATA) as b, np.load(SHOT) as c:
        live = b["alive"]
        killer = b["killer"]
        for split in SPLITS:
            for mode in ("zero", "shot"):
                key = split + "_" + mode
                dist = np.zeros((len(killer), 1024))

                def collect(*args, dist=dist):
                    return export(*args, dist)

                rate = c[key + "_rate"]
                p = predict(collect, rate, live, killer)
                np.testing.assert_array_equal(p, c[key])
                np.testing.assert_array_equal(predict(call, rate[:64], live[:64], killer[:64]), p[:64])
                np.testing.assert_allclose(dist @ BITS, p[:, :10], atol=1e-10)
                np.testing.assert_allclose(dist @ np.eye(11)[(BITS @ SIDE).astype(int) + 5], p[:, 10:21], atol=1e-10)
                out[key] = dist
                print(key, np.count_nonzero(dist), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
