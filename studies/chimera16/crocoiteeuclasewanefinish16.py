"""Separate reaching a defuse from finishing it and price losses by remaining slack."""

import numpy as np
from crocoiteeuclasewanelaw16 import data, fit, folds, losses, predict, read, store
from crocoiteeuclasewaneprice16 import blocks
from scipy.special import expit


def features(route, future, f, count):
    # Distinguish a lone CT sprinting into contact from a group with redundant access.
    for tag, reach in [
        ("current", route[:, -8:]),
        ("still", future["still2"]),
        ("toward", future["toward2"]),
        ("wrong", future["wrong2"]),
        ("pace", future["pace2"]),
    ]:
        slack = reach[:, 0]
        t, c = count.T
        edge = np.c_[
            slack * route[:, 2],
            slack * (c == 1),
            slack * (t == 1),
            slack * np.log(c / t),
            slack * route[:, 5],
            slack**2,
            reach[:, 2] * (c >= 2),
        ]
        yield tag, np.c_[route, reach, edge], reach
    yield "direct", route, route[:, -8:]
    yield "rich", np.c_[route, future["toward2"], f["sight"], f["sound"]], future["toward2"]


def main():
    b, d, src, n, f, a, count, route = data()
    future = read("reach", store)
    y = b["win"][src]
    attempt = a["tap"] < 9999
    print("attempts", attempt.sum(), "unseen", ((y == 0) & ~attempt).sum())
    assert ((y == 0) <= attempt).all()
    out = {}
    state = losses(f, 128) @ np.array([3, 1])
    for tag, x, reach in features(route, future, f, count):
        block = blocks(count, reach, "slack")
        augmented = np.c_[x, block[np.arange(len(src)), state]]
        for k, tr, te in folds(b, src):
            win = predict(x, y, tr, te, 100)
            start = predict(x, attempt, tr, te, 100)
            finish = predict(x, y == 0, tr & attempt, te, 100)
            w = fit(augmented, y, tr, 100)[te]
            prefix = 1 + x.shape[1]
            off = w[:, 0] + (w[:, 1:prefix] * x).sum(1)
            price = expit(off[:, None] + np.einsum("ijk,ik->ij", block, w[:, prefix:]))
            out[k + tag + "price"] = price
            out[k + tag] = np.c_[win, start, finish, 1 - start * finish]
        print(tag)
    np.savez(store("finish"), **out)


if __name__ == "__main__":
    main()
