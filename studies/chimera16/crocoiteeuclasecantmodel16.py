"""Match motion windows to the same blocked pair and same five probe horizons."""

import numpy as np
from crocoiteeuclasecantprobe16 import flint, speeds, store
from crocoiteeuclaseflintmodel16 import data, designs, folds, options, predict, read, vane
from crocoiteeuclaselumenfield16 import rotate


def extra(s):
    v = speeds(s)

    def mag(x):
        return np.linalg.norm(x, axis=2) / 250

    fast = mag(v["four"])
    old = mag(v["past"])
    brake = (old > 0.4) & (fast < 0.18)
    flip = (v["four"] * v["past"]).sum(2) < 0
    return np.stack(
        [
            fast,
            old,
            fast - old,
            mag(v["two"]),
            mag(v["four"] - v["old"]),
            brake,
            flip,
            (old > 0.4) & (fast > 0.4),
            s[:, -1, :, 7] - s[:, 2, :, 7],
        ],
        2,
    )


def candidates(x, idx, probe, kin, wrong):
    for tag in ["one", "two", "four", "old", "trend", "swap", "reverse"]:
        yield tag, np.c_[x, probe[tag][idx]]
    allprobe = np.c_[x, probe["four"][idx], probe["eight"][idx]]
    yield "multi", allprobe
    yield "brake", np.c_[allprobe, kin]
    yield "fake", np.c_[allprobe, wrong]


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", vane)
    q = read("line", vane)
    i, j, h = [s[z][q["ix"]] for z in ("i", "j", "h")]
    x = options(n, f, s, a, count)["current"][q["ix"]]
    p = read("probe", flint)
    idx = read("model", flint)["idx"]
    room = dict(designs(p, idx, x))["room"]
    kin = extra(read("history", store)["x"])
    alt = rotate(f["live"])
    e = read("events", flint)
    out = {}
    for name, features in candidates(
        room, idx, read("probe", store), np.c_[kin[i, j], kin[i, h]], np.c_[kin[i, alt[i, j]], kin[i, alt[i, h]]]
    ):
        for k, tr, te in folds(b, src):
            for task, y in [("open", e["exposure"] <= 64), ("hit", e["hit"] <= 128), ("early", e["exposure"] <= 16)]:
                out[k + name + task] = predict(features, y, tr[:, i], te[i], 200)
        print(name)
    np.savez(store("model"), **out)


if __name__ == "__main__":
    main()
