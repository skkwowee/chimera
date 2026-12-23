"""Does a predicted C4 carrier casualty change the price of a fixed kill count?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import BITS
from crocoiteeuclasegalefield16 import ITEMS, fields, rotate
from crocoiteeuclasegalescore16 import MASK, OUT, RESULT, SPLITS, load, losses, m, score, target, terms
from crocoitefeedscore16 import first


def main():
    b, z, d, plan = load()
    live = b["alive"]
    size = live.reshape(-1, 2, 5).sum(2)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    with np.load(ITEMS) as f:
        carrier = f["inv"][:, 1, :, 0].astype(bool)
    swapped = carrier[np.arange(len(t))[:, None], rotate(live)]
    has = carrier.any(1)
    death = b["y"].any(2)
    hit = (carrier & death).any(1)
    count = death.reshape(-1, 2, 5).sum(2)
    c = terms(size, count, b["state"][:, 0], "count")
    state = fields(b, z)["team"]
    rows = []
    calls = []
    print("hit", hit.sum())
    with np.load(MASK) as a, np.load(RESULT) as f:
        n, mask = a["n"], a["m"]
        grid = BITS[mask].reshape(-1, 2, 5).sum(2)
        query = terms(size[n], grid, b["state"][n, 0], "count")
        for split in SPLITS:
            w = a[split + "_instant"]
            unif = a[split + "_uniform"]

            def pool(v):
                return np.bincount(n, weights=v, minlength=len(t))

            vals = {}
            for name, who in dict(base=carrier, real=carrier, wrong=swapped).items():
                signed = (who & death).any(1) - has * count[:, 0] / size[:, 0]
                actual = (who[n] & BITS[mask].astype(bool)).any(1)
                centered = actual - has[n] * grid[:, 0] / size[n, 0]
                if name == "base":
                    signed *= 0
                    centered *= 0
                costs = []
                for key, y in (("win", b["win"]), ("plant", target(b, z).astype(float))):
                    pred = np.zeros((len(t), 5))
                    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                        xx, st = m.transform(b["state"], tr)
                        beta = m.logistic(np.c_[xx, 4 * state[tr], 4 * c[tr], 4 * signed[tr]], y[tr], penalty=120)
                        pred[te, 0] = np.c_[st(b["state"][te]), 4 * state[te]] @ beta[:-4]
                        pred[te, 1:] = 4 * beta[-4:]
                    q = m.expit(pred[n, 0] + np.einsum("ij,ij->i", query, pred[n, 1:4]) + pred[n, 4] * centered)
                    p = pool(w * q)
                    if key == "win":
                        base = f[split + "_team_count"]
                        if name == "base":
                            np.testing.assert_allclose(p, base, atol=1e-6)
                        overlay = f[split + "_team_scaled"] + pool((w - unif) * q)
                        costs.append(losses(y, overlay))
                    costs.append(losses(y, p))
                prob = pool((unif if name == "base" else w) * actual)
                vals[name] = np.column_stack([*costs, (prob - hit) ** 2])
                if name == "real":
                    for cut in (0.15, 0.3, 0.5, 0.7):
                        ix = first(r, t, prob >= cut, prob)
                        hits = ix[hit[ix]]
                        lag = b["lag"][hits, carrier[hits].argmax(1)]
                        calls.append(
                            dict(
                                split=split,
                                cut=cut,
                                calls=len(ix),
                                mean=prob[ix].mean(),
                                hits=len(hits),
                                false=len(ix) - len(hits),
                                lead_ms=np.median(lag) * 1000 / 64,
                            )
                        )
                        if split == "strict" and cut == 0.5:
                            for h in [hits[0], ix[~hit[ix]][0]]:
                                j = carrier[h].argmax()
                                print(ids[r[h]], t[h], j, prob[h], b["lag"][h, j])
            score(
                rows,
                d,
                {"all": plan["all"]},
                split,
                "loss",
                vals,
                ["overlay", "overlay_log", "win", "win_log", "plant", "plant_log", "death"],
                "base",
            )
            print(split)
    for key, table in [("loss", rows), ("risk", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasegale" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
