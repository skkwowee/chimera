"""Compare direct individual death with prices conditional on damage from a quiet opponent."""

import numpy as np
from crocoiteeuclaselumenrisk16 import fit, inputs, load_data
from crocoiteeuclasemeritfactor16 import SPLITS, lumen, store
from scipy.special import expit


def main():
    b, row, j, designs, _ = inputs()
    f, _ = load_data()
    with np.load(store("quiet")) as a:
        v = dict(a)
    with np.load(lumen("risk")) as risk:
        y = risk["cap"]
        np.testing.assert_array_equal(row, risk["row"])
        np.testing.assert_array_equal(j, risk["slot"])
    q = v["q"]
    i = np.searchsorted(q, row)
    target = np.zeros((len(q), 10))
    np.add.at(target, v["i"], v["order"] & (v["time"][:, None] <= 32))
    event = (target[i, j] > 0).astype(float)
    print(event.sum(), y[event > 0].mean(), y[event == 0].mean())
    out = dict(event=event)
    for tag in ("range", "now"):
        x = designs[tag]
        for split in SPLITS:
            tr = b[split + "_tr"][:, row] & f["keep"][row]
            te = b[split + "_te"][:, row].argmax(0)
            for name, a in (("event", event), ("damage", event)):
                if name == "event":
                    w = fit(x, a, tr, 100)[te]
                    p = expit(w[:, 0] + (w[:, 1:] * x).sum(1))
                else:
                    w = fit(np.c_[x, a], y, tr, 100)[te]
                    u = w[:, 0] + (w[:, 1:-1] * x).sum(1)
                    p = expit(u[:, None] + w[:, -1, None] * np.arange(2))
                out[split + "_" + tag + "_" + name] = p
        print(tag)
    np.savez(store("conditional"), **out)


if __name__ == "__main__":
    main()
