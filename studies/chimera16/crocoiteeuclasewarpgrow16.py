"""Add training rounds from the same development demos while freezing original test rows."""

import numpy as np
from crocoiteeuclasekeelroute16 import build
from crocoiteeuclasewarpsample16 import block, data, folds, inputs, learn, read, store


def setup(b, d, src, n, f, a):
    at, g, h = inputs(n, a, f)
    ex = read("expand", store)
    ray = read("ray", store)
    ex.update(active=np.zeros_like(ex["live"]), progress=np.zeros_like(ex["live"], int))
    ext = dict(block(ex, ex["x"][:, -1], ray))
    from crocoiteeuclasewarpsample16 import loom

    z = read("anchor", loom)
    for v, x, design in [
        (dict(live=f["live"], age=n["age"], equipment=a["gear"], kit=a["kit"], path=a["route"]), n["x"], g),
        (at, z["x"], h),
        (ex, ex["x"], ext),
    ]:
        design["rich"] = build(v["live"], v["age"], x[:, -1].astype(float), v["equipment"], v["kit"], v["path"])
        design["pressure"] = np.c_[design["rich"], design["aim"][:, -2:]]
        design["fake"] = np.c_[design["rich"], design["wrong"][:, -2:]]
    r = np.r_[n["r"], ex["r"]]
    assert not np.intersect1d(n["r"], ex["r"]).size
    source = np.r_[src, ray["ref"]]
    y = d.win.to_numpy()[r]
    np.testing.assert_array_equal(y[: len(src)], b["win"][src])
    train = {tag: np.vstack([g[tag], ext[tag]]) for tag in g}
    test = {tag: np.vstack([g[tag], h[tag]]) for tag in g}
    return at, source, r, y, train, test


def main():
    b, d, src, n, f, a, count, route = data()
    at, source, r, y, train, test = setup(b, d, src, n, f, a)
    out = {}
    for k, tr, te in folds(b, source):
        assert not tr[te, np.arange(len(te))].any()
        for fold, mask in enumerate(tr):
            assert not np.intersect1d(r[mask], r[te == fold]).size
        test_id = np.r_[te[: len(src)], te[at["i"]]]
        for tag, x in train.items():
            for name, size in [("original", len(src)), ("expanded", len(r))]:
                out[k + name + tag] = learn(x[:size], y[:size], r[:size], tr[:, :size], test_id, test[tag])
            print(k, tag)
    np.savez(store("grow"), **out)


if __name__ == "__main__":
    main()
