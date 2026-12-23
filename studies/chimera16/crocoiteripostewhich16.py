"""Trade-chain forecast scores. The conditional scorer uses future
pairs for diagnosis only. Unconditional scores never select trades."""

import numpy as np
import pandas as pd
from crocoitebearingnet16 import CACHE
from crocoitepinchpool16 import FILE as OLD
from crocoitepinchscore16 import OUT, edges, plan, project, score, truth, units
from crocoiteripostetrade16 import FILE, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(OLD) as b, np.load(CACHE) as cache:
        s = f["s"]
        np.testing.assert_array_equal(s, cache["s"])
        y = truth(f)
        p, w = edges()
        e = f["firstedge"].clip(max=49)
        rapid = f["branch"] == 1
        slot = f["trader"]
        j = np.flatnonzero(rapid)
        choices = w[e[j], None] // 5 * 5 + np.arange(5)
        live = z["x"][s[j], 4, :, 5] > 0
        m = np.arange(len(j))[:, None]
        ok = live[m, choices] & (choices != w[e[j], None])
        near = cache["route"][j[:, None], choices, p[e[j], None]]
        assert ok[np.arange(len(j)), slot[j]].all()
        ids, r = np.unique(z["r"][s[j]], return_inverse=True)
        cond = units(dict(r=ids), r, dict(trades=rapid[j], choice=ok.sum(1) >= 2))
        print(len(j), (ok.sum(1) >= 2).sum(), flush=True)
        groups = plan(z, f)
        target = np.zeros((len(s), 50, 5))
        target[j, e[j], slot[j]] = 1
        chain = np.concatenate(
            [
                target.reshape(len(s), 2, 5, 5, 5).sum((2, 3))[:, 1],
                target.reshape(len(s), 2, 5, 5, 5).sum((2, 3))[:, 0],
            ],
            1,
        )
        for split in ("strict", "teams", "maps"):
            costs = {}
            cond_probs = {
                "nearest": np.eye(5)[np.where(ok, near, np.inf).argmin(1)],
                "uniform": ok / ok.sum(1, keepdims=True),
            }
            for mode in ("fast", "all", "transfer", "old"):
                raw = (f[split + "_" + mode] if mode != "old" else b[split + "_local"]).astype(float)
                pred = project(raw[:, :352], f["feed"])
                cost = np.c_[(pred["trade"] - rapid) ** 2, ((pred["path"] - y["path"]) ** 2).sum(1)]
                if mode != "old":
                    v = raw[:, 352:].reshape(-1, 50, 5)
                    np.testing.assert_allclose(v.sum((1, 2)), pred["trade"], atol=1e-6)
                    selected = v[j, e[j]]
                    cond_probs[mode] = selected / selected.sum(1, keepdims=True).clip(1e-14)
                    named = v.reshape(len(s), 2, 5, 5, 5).sum((2, 3))[:, ::-1].reshape(len(s), 10)
                    cost = np.c_[cost, ((named - chain) ** 2).sum(1), ((v - target) ** 2).sum((1, 2))]
                costs[mode] = cost
            score(rows, d, groups, split, "board", {k: v[:, :2] for k, v in costs.items()}, ["rapid", "path"], "old")
            score(
                rows,
                d,
                groups,
                split,
                "named",
                {k: v[:, 2:] for k, v in costs.items() if k != "old"},
                ["player", "chain"],
                "transfer",
            )
            loss = {
                k: np.c_[((v - np.eye(5)[slot[j]]) ** 2).sum(1), v.argmax(1) != slot[j]] for k, v in cond_probs.items()
            }
            score(rows, d, cond, split, "conditional", loss, ["player", "error"], "transfer")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteripostewhich.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
