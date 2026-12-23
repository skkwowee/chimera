"""Separate finishing the victim from the subsequent trade."""

import numpy as np
import pandas as pd
from crocoitepulsepath16 import FILE as OLD
from crocoitepulsescore16 import e, m, setup, slot, timing
from crocoiterelaychain16 import FILE, development, g, sample, targets
from crocoiterelaynet16 import FILE as NET


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    y = targets(z)
    kill = 1 - y[:, 0]
    traded = y[:, 2:].sum(1)
    s = timing(z)[0][use]
    rows = []
    with np.load(FILE) as f, np.load(OLD) as h, np.load(NET) as net:
        for k in b:
            for bank in (f, h, net):
                np.testing.assert_array_equal(bank[k], b[k])
        for split in ("strict", "teams", "maps"):
            err = {}
            for key in ["sequence"] + [k.removeprefix(split + "_") for k in f.files if k.startswith(split + "_")]:
                if key == "sequence":
                    a = net[split + "_sequence"][:, :, 4]
                else:
                    p = f[split + "_" + key]
                    a = p[:, -10:]
                pr = a.sum(1)
                err[key] = np.c_[(pr - traded) ** 2, ((a - y[:, 2:]) ** 2).sum(1)]
                if key not in ("direct", "sequence"):
                    err[key] = np.c_[err[key], (1 - p[:, 0] - kill) ** 2, ((p - y) ** 2).sum(1)]
                if key not in ("full", "direct", "sequence"):
                    continue
                for cut in (0.10, 0.15, 0.25, 0.35):
                    sel = e.first_crossing(b, pr, cut)
                    if not len(sel):
                        continue
                    good = sel[traded[sel] > 0]
                    top = a.argmax(1)
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="first",
                            design=key,
                            cut=cut,
                            n=len(sel),
                            eligible=len(units["round"][0]),
                            hits=len(good),
                            identity=y[good, top[good] + 2].sum(),
                            useful=(s[good] >= 32).sum(),
                            forecast=pr[sel].mean(),
                            observed=traded[sel].mean(),
                            lead=np.median(s[good] - 16) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and key == "full" and cut == 0.25:
                        for ids in (good[y[good, top[good] + 2] > 0], sel[traded[sel] == 0]):
                            if len(ids):
                                j = ids[np.argmax(pr[ids])]
                                r = d.iloc[b["r"][j]]
                                print(
                                    r.demo,
                                    r["round"],
                                    b["t"][j],
                                    slot(b["i"][j]),
                                    slot(b["j"][j]),
                                    slot(top[j]),
                                    pr[j],
                                    kill[j],
                                    s[j],
                                )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    n = v.shape[1]
                    if k != "full":
                        g.summarize(
                            rows,
                            meta,
                            "trade",
                            split,
                            scope,
                            k + "_vs_full",
                            ["trade", "identity", "kill", "all"][:n],
                            v,
                            a["full"][:, :n],
                        )
                old = h[split + "_direct"][:, 2]
                g.summarize(
                    rows,
                    meta,
                    "trade",
                    split,
                    scope,
                    "pulse_vs_full",
                    ["trade"],
                    reduce(((old - traded) ** 2)[:, None]),
                    a["full"][:, [0]],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelayfinish.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
