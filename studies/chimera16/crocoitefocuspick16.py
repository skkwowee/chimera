"""Opening candidate motion with late-confirmation timing and geometry checks."""

import numpy as np
import pandas as pd
from crocoitefocusmove16 import curves, m, players, product, score
from crocoitefocusreact16 import FILE, development, g, inputs, prepare, sample
from crocoitefocusverify16 import audit


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, code, make = prepare(d, z)
    outcomes, lead, _ = audit(d, z, b, allowed, target)
    build = inputs(d, z, b, make)
    mask = allowed[:, 5:].any(1)
    units = {"all": (b["r"], lambda v: v), "eligible": (b["r"][mask], lambda v: v[mask])}
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            bank = curves(f, b, split)
            bank["linear"] = players(make("full")[0], allowed, target, cv)
            bank["motion"] = players(build("simple"), allowed, target, cv)
            loss = {}
            joint = {}
            for k, p in bank.items():
                err = (p - target) ** 2
                loss[k] = np.c_[err[:, 5:].sum(1) / allowed[:, 5:].sum(1).clip(1), err[:, :5].sum(1) / 4]
                pred = product(1 - (1 - p[:, 5:]).prod(1), 1 - (1 - p[:, :5]).prod(1))
                joint[k] = np.c_[((pred - np.eye(4)[code]) ** 2).sum(1), (pred[:, 3] - (code == 3)) ** 2]
                if k not in ("full", "simple", "motion", "linear"):
                    continue
                for start in (0, 5):
                    idx = p[:, start : start + 5].argmax(1) + start
                    rr = np.arange(len(idx))
                    best = p[rr, idx]
                    hit = target[rr, idx]
                    tick = lead[rr, idx]
                    agree = outcomes[rr, idx, 2]
                    for cut in (0.3, 0.4, 0.5, 0.6, 0.7):
                        sel = best >= cut
                        if not sel.any():
                            continue
                        rows.append(
                            dict(
                                panel="pick",
                                split=split,
                                scope="opening",
                                design=k,
                                endpoint="ct" if start else "t",
                                cut=cut,
                                n=sel.sum(),
                                forecast=best[sel].mean(),
                                observed=hit[sel].mean(),
                                hits=hit[sel].sum(),
                                supported=agree[sel].sum(),
                                lead=np.median(tick[sel & hit]) / 64 if (sel & hit).any() else np.nan,
                            )
                        )
                        if split == "strict" and k == "simple" and cut == 0.6 and start == 5:
                            for ok in (True, False):
                                for j in np.flatnonzero(sel & (agree if ok else ~hit))[:3]:
                                    info = d.iloc[b["r"][j]]
                                    print(info.demo, info["round"], b["t"][j] + 16, idx[j], best[j], tick[j], code[j])
            score(rows, d, units, split, "person", loss, ["ct", "t"], "full")
            score(rows, d, units, split, "independent", joint, ["joint", "both"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocuspick.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
