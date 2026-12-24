"""First continuous defuse outcome with live attackers. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclaseaixtunedwin16 import grid
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftdata16 import OUT, store
from fuseclock16 import rounds


def labels(d, o):
    lookup = {r: i for i, r in enumerate(o["r"])}
    assert len(lookup) == len(o["r"])
    out = np.full((len(lookup), 4), -1)
    for r, start, _, x, e in rounds(d):
        if r not in lookup:
            continue
        i = lookup[r]
        j = o["j"][i]
        t = o["tick"][i] - start
        np.testing.assert_allclose(x[t], o["x"][i, 32])
        active = (x[:, j, 0] > 0) & (x[:, j, 1] > 0)
        assert active[t] and not active[:t].any()
        off = np.flatnonzero(~active[t:])
        stop = t + off[0] if len(off) else len(x)
        complete = e[t : stop + 1, j, 2].any()
        out[i] = [complete, stop - t >= 64, e[t:, 5:, 2].any(), (x[t : stop + 1] == 0).all((1, 2)).any()]
    assert (out >= 0).all()
    return out


def designs(o, z):
    x = o["x"][:, 32]
    j = o["j"]
    ix = np.arange(len(j))
    hp = x[:, :, 0] / 100
    live = hp > 0
    assert live[:, :5].any(1).all()
    ally = live[:, 5:] & (j[:, None] != np.arange(5, 10))
    gap = np.linalg.norm(x[:, :, 2:5] - x[ix, j, None, 2:5], axis=2)
    near = np.exp(-gap / 600) * live
    base = np.c_[
        live[:, :5].sum(1),
        ally.sum(1),
        hp[:, :5].sum(1),
        hp[:, 5:].sum(1),
        hp[ix, j],
        o["kit"][ix, j],
        o["age"] / 640,
        near[:, :5].max(1),
        (near[:, 5:] * ally).max(1),
    ]
    result = dict(base=base)
    for name, lag in [("current", "0"), ("prior", "-16"), ("dry", "0"), ("smoke", "0"), ("flash", "0"), ("swap", "0")]:
        visible = z["wall" + lag]
        aim = np.exp(-z["angle" + lag] / 15)
        if name not in ("dry", "flash"):
            visible = visible & ~z["smoke" + lag]
        if name not in ("dry", "smoke"):
            aim = aim * np.exp(-z["flash" + lag][:, :, None])
        ray = visible * aim
        threat = ray[ix, :5, j] * live[:, :5]
        support = (ray[:, 5:, :5] * ally[:, :, None]).max(1) * live[:, :5]
        if name == "swap":
            for row, mask in zip(support, live[:, :5], strict=True):
                row[mask] = np.roll(row[mask], 1)
        if name == "current":
            result["threat"] = np.c_[base, threat.max(1)]
            result["support"] = np.c_[base, support.max(1)]
        result[name] = np.c_[
            base, threat.max(1), support.max(1), (threat * (1 - support)).max(1), (support * near[:, :5]).max(1)
        ]
    return result


if __name__ == "__main__":
    b, d, src, n, _ = data()
    with np.load(store("tap")) as a, np.load(store("ray")) as ray:
        take = a["actual"]
        o = {k: a[k][take] for k in ["r", "tick", "x", "age", "j", "kit"]}
        z = {k: ray[k][take] for k in ray.files if k.endswith("0") or k.endswith("-16")}
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    r = o["r"]
    j = np.arange(len(r))
    labels0 = labels(d, o)
    print(len(r), labels0.sum(0), flush=True)
    designs0 = designs(o, z)
    rows = []
    for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
        assert not tr[te, j].any()
        predictions = {}
        for name, x in designs0.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            predictions[name] = np.stack([grid(x, y * 0.998 + 0.001, tr, pen)[te, j] for y in labels0[:, :3].T], 1)
        losses = {name: (p - labels0[:, :3]) ** 2 for name, p in predictions.items()}
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "first",
            k[:-1],
            losses,
            [("current", name) for name in ["base", "prior", "dry", "swap", "threat", "support", "smoke", "flash"]],
            ["finish", "hold64", "any_defuse"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapfinish.csv", index=False, float_format="%.10f")
