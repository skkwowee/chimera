"""Train on equal frames and test whether sharper early windows improve pair calibration."""

import numpy as np
from crocoiteeuclaseweaverace16 import data, folds, predict, read, risk, store


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    x = dict(risk(h, z))["now"]
    v = x[:, -8:]
    peak = v[:, [1, 5]].max(1)
    y = h["yes"]
    i = np.arange(len(y))
    out = {}
    for tag, a in [("frame", x), ("curve", np.c_[x, peak**2, np.sqrt(peak), v[:, [0, 4]] ** 2])]:
        for k, tr, te in folds(b, h["src"]):
            for task, t, ix in [("first", y, i), ("early", h["dt"] <= 64, i[y]), ("soon", h["dt"] <= 32, i[y])]:
                out[k + tag + task] = predict(a, t, ix, tr, te[: int(h["size"])], i)
        print(tag, flush=True)
    np.savez(store("frame"), **out)


if __name__ == "__main__":
    main()
