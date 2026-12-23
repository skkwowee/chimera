"""Named return forecasts under the same absolute target deadline."""

import numpy as np
import pandas as pd
from crocoitecosttrade16 import score, units
from crocoitefeednet16 import FILE, development, g, sample
from crocoitefeedraw16 import OUT


def snapshot(f, h):
    pre = str(h) + "_"
    return {k[len(pre) :]: f[k] for k in f.files if k.startswith(pre)}


def pack(a, v, n):
    mat = np.zeros((n, 10))
    mat[a["q"], a["w"]] = v
    return mat


def norm(a):
    return a / np.maximum(1, a.sum(1, keepdims=True))


def first(r, t, mask, key):
    u = np.flatnonzero(mask)
    j = u[np.lexsort((u, -key[u], t[u], r[u]))]
    return j[np.unique(r[j], return_index=True)[1]]


def main():
    d = development()[0]
    z = sample()
    n = len(z["r"])
    rows = []
    ids, r = np.unique(z["r"], return_inverse=True)
    with np.load(FILE) as f:
        base = snapshot(f, 0)
        for h in (0, 16, 32):
            a = snapshot(f, h)
            eligible = pack(a, np.ones(len(a["q"])), n) > 0
            mask = eligible.any(1)
            s = np.arange(n)
            truth = pack(a, a["y"][:, 0], n)
            hit = truth.sum(1)
            assert (hit <= 1).all()
            np.testing.assert_array_equal(truth[mask], pack(base, base["y"][:, 0], n)[mask])
            lag = pack(a, a["lag"] * a["y"][:, 0], n).sum(1)
            multi = eligible.sum(1) > 1
            cover = pack(a, a["seen"], n).sum(1) > 0
            plan = units(
                dict(r=ids), r, dict(all=mask, hidden=mask & ~cover, open=mask & cover, choice=multi & (hit > 0))
            )
            q = a["q"]
            actor = units(dict(r=ids), r[q], dict(all=q >= 0, hidden=~a["seen"], visible=a["seen"], peer=a["alt"]))
            for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                models = {k[len(split) + 1 :]: v.astype(float) for k, v in a.items() if k.startswith(split + "_")}
                score(
                    rows,
                    d,
                    actor,
                    split,
                    f"slot{h}",
                    {k: (v - a["y"]) ** 2 for k, v in models.items() if k != "direct"},
                    ["reply", "quick", "give", "take", "dead", "shot", "first"],
                    "full",
                )
                pred = {k: norm(pack(a, v[:, 0], n)) for k, v in models.items()}
                if h:
                    # Earlier risk is restricted to the still-eligible candidates.
                    pred["frozen"] = norm(pack(base, base[split + "_full"][:, 0], n) * eligible)
                losses = {}
                for name, v in pred.items():
                    mass = v.sum(1)
                    pick = v.argmax(1)
                    prob = v[s, pick]
                    correct = truth[s, pick]
                    losses[name] = np.c_[((v - truth) ** 2).sum(1) + (mass - hit) ** 2, (mass - hit) ** 2, 1 - correct]
                    if name not in ("full", "frozen", "static", "direct"):
                        continue
                    for cut in (0.2, 0.35, 0.5, 0.65, 0.8):
                        j = first(r, z["t"], mask & (prob >= cut), prob)
                        if not len(j):
                            continue
                        yes = j[correct[j] > 0]
                        wrong = j[(hit[j] > 0) & (correct[j] == 0)]
                        quiet = j[hit[j] == 0]
                        rows.append(
                            dict(
                                panel=f"call{h}",
                                split=split,
                                scope="all",
                                design=name,
                                cut=cut,
                                n=len(j),
                                possible=len(plan["all"][0]),
                                forecast=prob[j].mean(),
                                hits=len(yes),
                                wrong=len(wrong),
                                quiet=len(quiet),
                                lead=np.median(lag[yes]) if len(yes) else np.nan,
                                early=(lag[yes] >= 16).sum(),
                            )
                        )
                        if cut == 0.5 and split == "strict" and name == "full":
                            for group in (yes[lag[yes] >= 16], wrong, quiet):
                                for u in group[:2]:
                                    print(
                                        h,
                                        d.iloc[z["r"][u]][["demo", "round"]].tolist(),
                                        z["t"][u] + h,
                                        z["w"][u],
                                        z["p"][u],
                                        pick[u],
                                        prob[u],
                                        lag[u],
                                        truth[u].argmax() if hit[u] else -1,
                                    )
                score(rows, d, plan, split, f"board{h}", losses, ["named", "return", "error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
