"""Direct team death counts with a symmetric activity control in addition to signed features."""

import numpy as np
from crocoiteeuclasecordinterval16 import fit
from crocoiteeuclasedriftlive16 import models
from crocoiteeuclasedriftslot16 import ledger, markers
from crocoiteeuclaseemberhazard16 import SPLITS, TIMES, drift, load, store


def main():
    b, z, _, _ = load()
    count = ledger(b, z)
    with np.load(drift("data")) as f:
        f = dict(f)
    with np.load(drift("clock")) as c:
        c = dict(c)
    with np.load(drift("stream")) as d:
        d = dict(d)
    out = {}
    with np.load(drift("slot")) as net, np.load(drift("live")) as direct:
        for delay in TIMES:
            k = str(delay) + "_"
            row, slot, x, options = markers(b, z, c, delay, count)
            np.testing.assert_array_equal(row, net[k + "row"])
            np.testing.assert_array_equal(slot, net[k + "slot"])
            y = np.zeros((len(b["win"]), 2, 3))
            np.add.at(y, (row, slot // 5), net[k + "y"])
            keep = c[k + "live"]
            np.testing.assert_array_equal((y[:, 1] - y[:, 0])[keep, 1:], c[k + "net"][keep, :2])
            out[k + "y"] = y

            def aggregate(raw, i=row, j=slot, n=y.shape[0]):
                a = np.zeros((n, 10, raw.shape[1]))
                a[i, j] = raw
                return np.c_[a.sum(1), a.max(1), a[:, :5].max(1) - a[:, 5:].max(1)]

            state = np.c_[aggregate(x[:, [3, 4, 5]]), aggregate(np.ones((len(x), 1)))]
            flags = options["all"][:, ::3]
            response = options["response"][:, 24:]
            for name, s, extra in models(f, c, d, delay):
                if name != "flags":
                    continue
                for tag, v, p in (
                    ("direct", extra, s),
                    ("total", np.c_[extra, aggregate(flags)], np.c_[s, state]),
                    ("react", np.c_[extra, aggregate(np.c_[flags, response])], np.c_[s, state]),
                ):
                    for split in SPLITS:
                        pred = fit(
                            np.c_[p, v], y.reshape(len(y), 6), b[split + "_tr"] & keep, b[split + "_te"], p.shape[1]
                        ).reshape(y.shape)
                        if tag == "direct":
                            np.testing.assert_allclose(
                                pred[:, 1, 1:] - pred[:, 0, 1:], direct[k + split + "_flags"][:, 1:3], atol=1e-7
                            )
                        out[k + split + "_" + tag] = pred
            print(delay)
    np.savez(store("team"), **out)


if __name__ == "__main__":
    main()
