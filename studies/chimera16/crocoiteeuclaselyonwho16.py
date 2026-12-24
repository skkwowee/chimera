"""Score reply mass separately from identifying the returning teammate."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, data, folds, generate, read, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclasesateentime16 import OUT, compare


def tests():
    return [
        ("gap", "base"),
        ("angle", "base"),
        ("shape", "base"),
        ("shape", "distance"),
        ("shape", "gap"),
        ("shape", "rotate"),
        ("arc", "shape"),
        ("swing", "shape"),
        ("swing", "older"),
        ("swing", "swap"),
        ("view", "shape"),
        ("ray", "view"),
        ("ray", "linewrong"),
        ("cue", "ray"),
        ("cue", "wrong"),
    ] + [(t, "calico") for t in ["close", "shape", "small", "arc", "view", "ray", "cue", "base"]]


def main(tests=tests, extra=None):
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bank()
    z = read("race", path)
    if extra:
        if extra == "isolate":
            z.update(read("corner", path))
        z.update(read(extra, path))
    edge = z["edge"]
    idx = z["idx"]
    np.testing.assert_array_equal(edge, pack[1]["edge"])
    np.testing.assert_array_equal(idx, pack[1]["idx"])
    i = a["i"]
    r = a["r"][i]
    key = r.astype(np.int64) * 10**7 + a["tick"][i] + a["dt"][i]
    valid = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"]) & (i < len(src))
    count = np.bincount(edge, minlength=len(i))
    pick = np.flatnonzero(valid & (count > 0))
    order = pick[np.argsort(a["tick"][i[pick]])]
    first = order[np.unique(key[order], return_index=True)[1]]
    take = np.isin(np.arange(len(i)), first)
    traded = a["reply"] <= 128
    hit = a["responder"][i[edge]] == a["u"][idx]
    print(len(first), sum(take & (count > 1)), sum(take & (count > 1) & traded[i]))

    def pool(x):
        return np.bincount(edge, x, minlength=len(i))

    np.testing.assert_array_equal(pool(hit)[pick], traded[i[pick]])
    rows = []
    for k, _, _ in folds(b, src):
        tag, q, p, _ = next(item for item in generate(a, k, pack) if item[0] == "oxford")
        probs = {name[len(k) :]: v for name, v in z.items() if name.startswith(k)}
        probs["calico"] = pack[1][k + "motion"]
        vals = {}
        given = {}
        grid = {}
        for name, x in probs.items():
            chance = pool(x)
            err = (chance - traded[i]) ** 2
            vals[name] = np.c_[err, err + pool((x - hit) ** 2)]
            given[name] = pool((x / np.maximum(1e-12, chance[edge]) - hit) ** 2)[:, None]
            pred = np.bincount(i, (q + p) * chance)
            margin = np.bincount(i, (q + p) * (1 - chance) * np.where(a["u"] < 5, 1.0, -1.0))
            actual = np.where(a["yes"] & ~traded, np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
            grid[name] = np.c_[(pred - traded) ** 2, (margin - actual) ** 2][: len(src)]
        for scope, mask in [
            ("first", take),
            ("multi", take & (count > 1)),
            ("single", take & (count == 1)),
            ("all", valid & (count > 0)),
        ]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests(), ["reply", "identity"])
        compare(rows, d, r, take & (count > 1) & traded[i], 0, "answered", k[:-1], given, tests(), ["helper"])
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], grid, tests(), ["reply", "net"])
    pd.DataFrame(rows).to_csv(
        OUT / ("crocoiteeuclaselyon" + ("checks" if extra == "isolate" else "access" if extra else "who") + ".csv"),
        index=False,
        float_format="%.10f",
    )


if __name__ == "__main__":
    main()
