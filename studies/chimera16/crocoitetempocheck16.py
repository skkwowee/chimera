"""Same held reports and deadlines. Compare coupling vs product,
capacity controls, and transfer from the first impact cohort.
"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW
from crocoitepulsescore16 import e, m, setup, slot, timing
from crocoitetempopair16 import FILE, development, g, outcomes, sample
from crocoitetempopool16 import FILE as POOL


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    state, live = outcomes(z)
    q = np.arange(len(state))
    i, j = b["i"], b["j"]
    mask = live.copy()
    mask[q, i] = False
    mask[q, j] = False
    y = np.eye(4)[state]
    duel = y[q, i, :, None] * y[q, j, None, :]
    result = np.array([a * 4 + c for a in range(4) for c in range(4)])
    coarse = np.eye(4)[(result // 4 >= 2).astype(int) + 2 * (result % 4 >= 2)]
    obs = duel.reshape(len(y), 16) @ coarse
    rows = []
    with np.load(FILE) as f, np.load(POOL) as a, np.load(LAW) as h:
        for k in b:
            for bank in (f, h, a):
                np.testing.assert_array_equal(bank[k], b[k])
        for split in ("strict", "teams", "maps"):
            bank = {}
            for file, prefix in ((f, ""), (a, "pool_")):
                for k in file.files:
                    if k.startswith(split + "_"):
                        bank[prefix + k.removeprefix(split + "_")] = file[k]
            v = bank["joint"]
            p = v[:, :40].reshape(len(q), 10, 4)
            bank["product"] = np.c_[v[:, :40], (p[q, i, :, None] * p[q, j, None, :]).reshape(len(q), 16)]
            err = {}
            for name, v in bank.items():
                p = v[:, :40].reshape(len(q), 10, 4)
                pair = v[:, 40:].reshape(len(q), 4, 4)
                np.testing.assert_allclose(pair.sum(2), p[q, i], atol=1e-5)
                np.testing.assert_allclose(pair.sum(1), p[q, j], atol=1e-5)
                pred = v[:, 40:] @ coarse
                other = (((p - y) ** 2).sum(2) * mask).sum(1) / mask.sum(1).clip(1)
                err[name] = np.c_[
                    ((pair - duel) ** 2).sum((1, 2)),
                    ((pred - obs) ** 2).sum(1),
                    (pred[:, 2] - obs[:, 2]) ** 2,
                    other,
                    (((p - y) ** 2).sum(2) * live).sum(1) / live.sum(1),
                ]
                if name == "joint":
                    s, t = (v[use] for v in timing(z))
                    for cut in (0.55, 0.7, 0.8):
                        ids = e.first_crossing(b, pred[:, 2], cut)
                        if not len(ids):
                            continue
                        good = ids[obs[ids, 2] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=name,
                                n=len(ids),
                                cut=cut,
                                hits=len(good),
                                useful=(t[good] >= 32).sum(),
                                forecast=pred[ids, 2].mean(),
                                observed=obs[ids, 2].mean(),
                                lead=np.median(t[good] - 16) / 64 if len(good) else np.nan,
                            )
                        )
                        if split == "strict" and cut == 0.7:
                            for sel in (good[t[good] >= 32], ids[obs[ids, 2] == 0]):
                                if len(sel):
                                    x = sel[np.argmax(pred[sel, 2])]
                                    r = d.iloc[b["r"][x]]
                                    print(r.demo, r["round"], b["t"][x], slot(i[x]), slot(j[x]), pred[x, 2], s[x], t[x])
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                losses = {k: reduce(v) for k, v in err.items()}
                for k, v in losses.items():
                    ref = "pool_dedicated" if k.startswith("pool_") and k != "pool_dedicated" else "joint"
                    if k != ref:
                        g.summarize(
                            rows,
                            meta,
                            "check",
                            split,
                            scope,
                            k + "_vs_" + ref,
                            ["pair", "duel", "victim", "other", "all"],
                            v,
                            losses[ref],
                        )
                base = h[split + "_full"][:, 21]
                g.summarize(
                    rows,
                    meta,
                    "check",
                    split,
                    scope,
                    "law_vs_joint",
                    ["victim"],
                    reduce(((base - obs[:, 2]) ** 2)[:, None]),
                    losses["joint"][:, [2]],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in losses.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempocheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
