"""Slot-level vs team-level opening shift forecasts. Score all eligible roles."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, branch, curves, m, setup
from crocoitefocusshift16 import FILE, development, g, opening, prepare, sample
from crocoitemapcarrier16 import fit
from crocoiteracescore16 import score


def product(c, t):
    return np.c_[(1 - c) * (1 - t), c * (1 - t), (1 - c) * t, c * t]


def collapse(p):
    c = p[:, 1] + p[:, 3]
    t = p[:, 2] + p[:, 3]
    return np.c_[c, t, p[:, 3]]


def players(unit, allowed, target, cv):
    ps = np.zeros(target.shape)
    for part in (slice(0, 5), slice(5, 10)):
        r, i = np.where(allowed[:, part])
        x = unit[:, part][r, i]
        y = target[:, part][r, i].astype(float)
        ps[:, part][r, i] = fit(x, y, (cv[0][:, r], cv[1][:, r]))
    return ps


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, code, make = prepare(d, z)
    ix = opening(z)[1]
    allb = setup(z)[0]
    obs = np.eye(4)[code]
    y = d.win.to_numpy()[b["r"]].astype(float)
    units = dict(opening=(b["r"], lambda v: v))
    units["both_possible"] = (b["r"][allowed[:, 5:].any(1)], lambda v: v[allowed[:, 5:].any(1)])
    rows = []
    inputs = {k: make(k) for k in ("full", "wrong", "still", "mute", "listener", "source", "blind", "old")}
    with np.load(FILE) as f, np.load(BASE) as bank:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            outputs = curves(f, b, split)
            direct = outputs.pop("direct")[:, 0]
            core = curves(bank, allb, split)
            unitloss = {}
            for k, (x, _) in inputs.items():
                p = players(x, allowed, target, cv)
                outputs["unit_" + k] = product(1 - (1 - p[:, 5:]).prod(1), 1 - (1 - p[:, :5]).prod(1))
                err = (p - target) ** 2
                unitloss[k] = np.c_[err[:, 5:].sum(1) / allowed[:, 5:].sum(1).clip(1), err[:, :5].sum(1) / 4]
                if k == "full":
                    for start in (0, 5):
                        best = p[:, start : start + 5].max(1)
                        slot = p[:, start : start + 5].argmax(1) + start
                        actual = target[np.arange(len(p)), slot]
                        for cut in (0.2, 0.3, 0.4, 0.5):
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
                                    observed=actual[sel].mean(),
                                    hits=actual[sel].sum(),
                                )
                            )
                            if split == "strict" and cut == 0.4:
                                for hit in (True, False):
                                    for j in np.flatnonzero(sel & (actual == hit))[:2]:
                                        info = d.iloc[b["r"][j]]
                                        print(
                                            info.demo,
                                            info["round"],
                                            b["t"][j] + 16,
                                            slot[j],
                                            best[j],
                                            actual[j],
                                            code[j],
                                            flush=True,
                                        )
            score(rows, d, units, split, "player", unitloss, ["ct", "t"], "full")
            c, t = collapse(outputs["full"])[:, :2].T
            outputs["independent"] = product(c, t)
            outputs["constant"] = sum(te[:, None] * obs[tr].mean(0) for tr, te in zip(*cv, strict=True))
            loss = {k: np.c_[((p - obs) ** 2).sum(1), (collapse(p) - collapse(obs)) ** 2] for k, p in outputs.items()}
            for ref in ("full", "unit_full"):
                score(rows, d, units, split, "path_" + ref, loss, ["joint", "ct", "t", "both"], ref)
            x = inputs["full"][1]
            w = branch(x, y, np.ones(len(y)), code, 4, cv)
            pred = dict(net=direct, prior=core["prior"][ix], linear=fit(x, y, cv))
            for k in ("full", "constant", "unit_full", "independent", "still"):
                pred[k] = (outputs[k] * w).sum(1)
                pred[k + "_adj"] = (pred["prior"] + pred[k] - pred["linear"]).clip(0, 1)
            score(
                rows, d, units, split, "value", {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, ["win"], "prior"
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusmove.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
