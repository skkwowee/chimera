"""Predict dense exposure and gun damage on currently blocked angular matches."""

import numpy as np
from crocoiteeuclaseflintpose16 import data, read, store, vane
from crocoiteeuclasevaneguard16 import folds, options, predict


def indices(p, i, j, h):
    key = p["i"] * 100 + p["j"] * 10 + p["h"]
    want = i * 100 + j * 10 + h
    idx = np.searchsorted(key, want)
    np.testing.assert_array_equal(key[idx], want)
    return idx


def designs(p, idx, x):
    yield "base", x
    kin = np.c_[x, p["kin"][idx]]
    yield "kin", kin
    room = np.c_[kin, p["plus"][idx], p["minus"][idx]]
    yield "room", room
    for tag in ("both", "actor", "enemy", "back", "swap", "lag"):
        yield tag, np.c_[room, p[tag][idx]]
    yield "all", np.c_[room, p["both"][idx], p["actor"][idx], p["enemy"][idx]]


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", vane)
    q = read("line", vane)
    i, j, h = [s[z][q["ix"]] for z in ("i", "j", "h")]
    x = options(n, f, s, a, count)["current"][q["ix"]]
    p = read("probe", store)
    idx = indices(p, i, j, h)
    e = read("events", store)
    out = dict(idx=idx)
    for name, features in designs(p, idx, x):
        for k, tr, te in folds(b, src):
            for task, y in [("open", e["exposure"] <= 64), ("hit", e["hit"] <= 128), ("early", e["exposure"] <= 16)]:
                if task == "early" and name not in ["base", "kin", "both", "room", "all"]:
                    continue
                out[k + name + task] = predict(features, y, tr[:, i], te[i], 200)
        print(name)
    np.savez(store("model"), **out)


if __name__ == "__main__":
    main()
