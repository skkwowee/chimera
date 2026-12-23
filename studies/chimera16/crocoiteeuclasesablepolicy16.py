"""One spectator alert per round. A 25% threshold assumes three misses cost one hit."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclasesabletime16 import CLOCKS, OUT, SPLITS, load, local, matched, old, path, score, stages, units


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("net")) as f, np.load(old("gradient")) as g:
        for split in SPLITS:
            for h in CLOCKS:
                _, keep = matched(b, a, split, h)
                groups = units(dict(r=ids), np.arange(len(ids)), dict(all=np.isin(np.arange(len(ids)), r[keep])))
                for m in (16, 32):
                    i, j, e, l = stages(f, g[split] * 1.025, split, h, m)
                    gate = j * (1 - e.sum(1, keepdims=True)) / (1 - i.sum(1, keepdims=True)).clip(1e-10)
                    options = dict(
                        prior=j,
                        both=l,
                        gate=gate,
                        mix=(l + gate) / 2,
                        veto=l - 0.25 * e,
                        vetoall=l - 0.25 * e.sum(1, keepdims=True),
                        strict=l - 0.5 * e,
                        agree=np.minimum(j, l),
                        skip=np.where(e > 0.2, -1, l),
                    )
                    values = {}
                    for name, p in options.items():
                        slot = p.argmax(1)
                        u = first(z, s, h, slot, p.max(1), keep, 0.25)
                        v = np.zeros((len(ids), 6))
                        correct = a["y"][u, slot[u]]
                        early = a["lag"][u] - h < m
                        hit = correct & ~early
                        v[r[u]] = np.c_[
                            np.ones(len(u)),
                            hit,
                            correct & early,
                            ~correct,
                            (4 * hit - 1) / 3,
                            hit * (a["lag"][u] - h) / 64,
                        ]
                        values[name] = v
                    score(
                        rows,
                        d,
                        groups,
                        split,
                        f"{h}plus{m}",
                        values,
                        ["calls", "hit", "late", "miss", "utility", "seconds"],
                        "prior",
                    )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesablepolicy.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
