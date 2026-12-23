"""Per-round path uncertainty on development. Flat tree is valid at 12s only."""

import numpy as np
import pandas as pd
from crocoitemapclock16 import FILE as CLOCK
from crocoitemapscore16 import e, m
from crocoiteracenet16 import FILE, development, g, labels, project, sample, setup


def curves(f, b, split):
    for k in b:
        np.testing.assert_array_equal(b[k], f[k])
    return {key.removeprefix(split + "_"): f[key] for key in f.files if key.startswith(split + "_")}


def score(rows, d, units, split, panel, loss, names, ref):
    for scope, (r, reduce) in units.items():
        meta = d.iloc[r].reset_index(drop=True)
        full = reduce(loss[ref])
        for k, v in loss.items():
            if k != ref:
                g.summarize(rows, meta, panel, split, scope, k + "_vs_" + ref, names, reduce(v), full)


def evaluate(rows, d, b, units, split, t, bank):
    win = t % 2
    ps = {k: p[:, 1:14:2].sum(1) if p.shape[1] > 1 else p[:, 0] for k, p in bank.items()}
    if "both" in bank:
        ps["aux"] = bank["both"][:, 14]
    score(rows, d, units, split, "win", {k: ((p - win) ** 2)[:, None] for k, p in ps.items()}, ["win"], "full")
    for h, sec in enumerate((8, 12, 20), 1):
        y = project(np.eye(14)[t], h)
        pred = {k: project(p, h) for k, p in bank.items() if p.shape[1] > 1 and (k != "flat" or h == 2)}
        err = {}
        for k, p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            diff = (p - y) ** 2
            err[k] = np.c_[diff, diff.sum(1)]
        score(rows, d, units, split, "race" + str(sec), err, ["plant", "ct", "t", "open", "sum"], "full")
        if h == 2:
            for k in ("full", "base", "flat"):
                if k not in pred:
                    continue
                for j, out in enumerate(("plant", "ct", "t", "open")):
                    p = pred[k][:, j]
                    for cut in (0.3, 0.5, 0.7):
                        sel = e.first_crossing(b, p, cut)
                        if not len(sel):
                            continue
                        rows.append(
                            dict(
                                panel="first12",
                                split=split,
                                scope="first",
                                design=k,
                                endpoint=out,
                                n=len(sel),
                                cut=cut,
                                forecast=p[sel].mean(),
                                observed=y[sel, j].mean(),
                                hits=y[sel, j].sum(),
                                win=win[sel].mean(),
                            )
                        )


def main():
    d = development()[0]
    z = sample()
    b, units, _, lag = setup(z)
    t = labels(d, z, b, lag)
    rows = []
    with np.load(FILE) as f, np.load(CLOCK) as clock:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            evaluate(rows, d, b, units, split, t, bank)
            old = curves(clock, b, split)
            loss = {k: ((v - (lag <= 768)) ** 2)[:, None] for k, v in old.items()}
            loss["full"] = ((project(bank["full"], 2)[:, 0] - (lag <= 768)) ** 2)[:, None]
            score(rows, d, units, split, "plant12", loss, ["plant"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
