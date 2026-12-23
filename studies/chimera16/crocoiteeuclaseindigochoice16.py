"""Diagnostic conditional on two distinct later deaths.
Give every model the same second death time and victim side, and optionally
the second gun shooter. Only relative rates within the choice set count."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclasehelixcast16 import FILE as CAST
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseindigopath16 import MARK
from crocoiteeuclaseindigoscore16 import OUT, SPLITS, load, score


def main():
    rows = []
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    i, gun, times, valid, tie = order(b)
    # The first shooter is eligible to be the next victim.
    elig = valid & (i[:, 1] // 5 == gun[:, 0] // 5)
    live = b["alive"] & (np.arange(10) // 5 == gun[:, 0, None] // 5)
    elig &= live.sum(1) > 1
    plan = units(dict(r=ids), r, dict(all=elig, fast=elig & ((times[:, 1] - times[:, 0]) <= 32)))
    q = np.arange(len(r))
    y = np.arange(10) == i[:, 1, None]
    trade = gun[:, 0] == i[:, 1]
    stage = ((times[:, 1] - 1) // 32).clip(0, 3)

    def rates(v):
        # Sum over all surviving candidate shooters on the other side.
        u = v[q, :, :, stage]
        u[q, :, i[:, 0] % 5] = 0
        return u * live[:, :, None]

    options = (gun[:, 0, None] // 5) * 5 + (gun[:, 0, None] + np.arange(1, 6)) % 5
    alt = options[q, live[q[:, None], options].argmax(1)]
    print("choices", elig.sum(), trade[elig].sum(), (1 / live[elig].sum(1)).sum())
    with np.load(MARK) as f, np.load(CAST) as c:
        for split in SPLITS:
            key = split + "_"
            bank = dict(project=rates(c[key + "project"]))
            for mode in ("global", "role", "sham", "local", "trade", "role_wrong"):
                v = f[key + ("role" if mode == "role_wrong" else mode)]
                main = rates(v[:, :, :, :, 1])
                chosen = alt if mode in ("sham", "role_wrong") else gun[:, 0]
                main[q, chosen] = rates(v[:, :, :, :, 2])[q, chosen]
                bank[mode] = main
            for name in ("side", "shooter"):
                costs = {}
                for k, v in bank.items():
                    p = v.sum(2) if name == "side" else v[q, :, gun[:, 1] % 5]
                    assert np.all(p[elig].sum(1) > 0)
                    p = p / p.sum(1, keepdims=True).clip(1e-25)
                    hit = p[q, gun[:, 0]]
                    if split == "strict" and name == "shooter":
                        print(k, hit[elig].sum())
                    costs[k] = np.c_[((p - y) ** 2).sum(1), -np.log(p[q, i[:, 1]].clip(1e-10)), (hit - trade) ** 2, hit]
                for ref in ("project", "role"):
                    score(rows, d, plan, split, name, costs, ["actor", "log", "trade", "forecast"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigochoice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
