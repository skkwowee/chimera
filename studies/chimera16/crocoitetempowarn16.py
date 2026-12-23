"""Early and late warnings outside the reported pair. Late means
death +49..128, leaving more than half a second after the +16 update.
Early resolutions count as misses. No future survival filter.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import k as log
from crocoitepulsescore16 import e, m, setup, slot
from crocoiterolealert16 import plans
from crocoitetempopair16 import FILE, development, g, outcomes, sample


def main():
    d, z = development()[0], sample()
    b, use, _ = setup(z)
    state, live = outcomes(z)
    row = np.arange(len(state))
    mask = live.copy()
    mask[row, b["i"]] = False
    mask[row, b["j"]] = False
    clock = log.events()["dead"]
    key = (100 * b["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + b["t"][:, None] + 16
    dt = np.append(clock, 10**17)[np.searchsorted(clock, key + 1)] - key
    late = (dt > 32) & (dt <= 112)
    np.testing.assert_array_equal(late[mask], state[mask] == 3)
    rows = []
    with np.load(FILE) as f:
        for k in b:
            np.testing.assert_array_equal(b[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            ps = {}
            for name in ("joint", "actor", "zero", "wrong", "stale"):
                if split + "_" + name not in f:
                    continue
                p = f[split + "_" + name][:, :40].reshape(len(row), 10, 4)
                ps[name] = p[:, :, 3]
                if name == "joint":
                    death = p[:, :, 2:].sum(2)
                    scaled = np.zeros_like(death)
                    for tr, te in zip(*cv, strict=True):
                        ratio = late[tr][mask[tr]].sum() / ((dt[tr] <= 112) & mask[tr]).sum()
                        scaled[te] = death[te] * ratio
                    ps["scaled"] = scaled
            for scope, (r, reduce) in plans(b, mask.any(1)).items():
                a = {
                    k: reduce(((((v - late) ** 2) * mask).sum(1) / mask.sum(1).clip(1))[:, None]) for k, v in ps.items()
                }
                for k, v in a.items():
                    if k != "joint":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "late",
                            split,
                            scope,
                            k + "_vs_joint",
                            ["brier"],
                            v,
                            a["joint"],
                        )
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 6) for k, v in a.items()})
            for name in ("joint", "scaled"):
                risk = np.where(mask, ps[name], -1)
                for cut in (0.1, 0.2, 0.3, 0.4):
                    ids = e.first_crossing(b, risk.max(1), cut)
                    if not len(ids):
                        continue
                    top = risk[ids].argmax(1)
                    hit = late[ids, top]
                    delay = dt[ids, top]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="first",
                            design=name,
                            cut=cut,
                            n=len(ids),
                            eligible=len(np.unique(b["r"][mask.any(1)])),
                            hits=hit.sum(),
                            early=(delay <= 32).sum(),
                            forecast=risk[ids, top].mean(),
                            observed=hit.mean(),
                            lead=np.median(delay[hit]) / 64 if hit.any() else np.nan,
                        )
                    )
                    if name == "joint" and split == "strict" and cut == 0.2:
                        for which in (hit, delay <= 32, delay > 112):
                            if which.any():
                                a = np.where(which, risk[ids, top], -1).argmax()
                                j = ids[a]
                                h = d.iloc[b["r"][j]]
                                print(
                                    h.demo,
                                    h["round"],
                                    b["t"][j],
                                    slot(b["i"][j]),
                                    slot(b["j"][j]),
                                    slot(top[a]),
                                    risk[j, top[a]],
                                    min(113, delay[a]),
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempowarn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
