"""Six-way pickup scores include no recovery. First alerts are
selected before checking pickup outcomes or timing."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteescortfetch16 import FILE, development, sample


def mass(v, r, w, n):
    p = np.zeros((n, 6))
    p[r, w] = v
    p[:, 5] = (1 - p.sum(1)).clip(0)
    return p / p.sum(1, keepdims=True)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u, r, w, wait, who = [f[k] for k in ("u", "r", "w", "wait", "who")]
        n = len(u)
        ids, rnd = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        many = f["many"]
        plan = units(
            dict(r=ids), rnd, dict(all=u >= 0, many=many, lethal=f["lethal"], old=f["age"] > 64, instant=f["age"] == 0)
        )
        names = ["one", "three", "five", "ever"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            losses = {}
            for k, v in pred.items():
                cols = []
                for h, limit in enumerate((64, 192, 320, 99998)):
                    label = np.where(wait <= limit, who, 5)
                    p = mass(v[:, h], r, w, n)
                    cols.append(((np.eye(6)[label] - p) ** 2).sum(1))
                    if limit == 320:
                        early = p
                        target = label
                losses[k] = np.column_stack(cols + [((target == 5) - early[:, 5]) ** 2, early.argmax(1) != target])
            score(rows, d, plan, split, "collector", losses, names + ["none", "error"], "move")
            v = mass(pred["move"][:, 2], r, w, n)
            selected = v[:, :5].argmax(1)
            best = v[:, :5].max(1)
            for cut in (0.3, 0.5, 0.7, 0.85):
                j = np.flatnonzero(best >= cut)
                if not len(j):
                    continue
                j = j[np.lexsort((-best[j], tick[j], rnd[j]))]
                group = j[np.unique(rnd[j], return_index=True)[1]]
                hit = group[selected[group] == target[group]]
                miss = group[selected[group] != target[group]]
                rows.append(
                    dict(
                        panel="call",
                        scope="all",
                        split=split,
                        design="move",
                        cut=cut,
                        n=len(group),
                        hits=len(hit),
                        forecast=best[group].mean(),
                        lead=np.median(wait[hit]),
                        early=(wait[hit] >= 32).sum(),
                        possible=len(ids),
                        other=(target[miss] != 5).sum(),
                        nearest=(f["nearest"][group] == target[group]).sum(),
                    )
                )
                if split == "strict" and cut == 0.5:
                    for sel in (hit[wait[hit] >= 64], miss):
                        for j in sel[:2]:
                            print(
                                d.iloc[ids[rnd[j]]][["demo", "round"]].tolist(),
                                tick[j],
                                selected[j],
                                best[j],
                                who[j],
                                wait[j],
                                f["age"][j],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortpick.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
