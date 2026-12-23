"""Replace expected volume without changing the predicted three-second net count."""

import numpy as np
from crocoiteeuclaseemberalign16 import SPLITS, TIMES, align, drift, signed, store


def main():
    out = {}
    with np.load(drift("slot")) as net, np.load(store("team")) as team, np.load(store("hazard")) as hazard:
        for delay in TIMES:
            k = str(delay) + "_"
            i, j = net[k + "row"], net[k + "slot"]
            n = len(team[k + "y"])
            live = np.zeros((n, 2, 5), bool)
            ix = i, j // 5, j % 5
            live[ix] = True
            cap = live.sum(2)
            for split in SPLITS:
                key = k + split + "_"
                raw = np.zeros((n, 2, 5, 3))
                raw[ix] = hazard[split + "_" + k + "response"]
                own = raw.sum(2)
                for name in ("direct", "total", "react"):
                    target = team[key + name]
                    want = signed(target, own, cap)
                    p, used = align(raw, live, want)
                    np.testing.assert_allclose(
                        (used[:, 1] - used[:, 0])[:, -1], (own[:, 1] - own[:, 0])[:, -1], atol=1e-9
                    )
                    out[key + name] = p[ix]
                    if split == "strict":
                        print(delay, name, ((abs(used - want) > 1e-7) & (cap.sum(1) > 0)[:, None, None]).sum((0, 1)))
    np.savez(store("volume"), **out)


if __name__ == "__main__":
    main()
