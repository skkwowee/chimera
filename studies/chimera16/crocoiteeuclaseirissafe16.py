"""Does pricing a two-second pickup with survival improve casualty-only odds?"""

import numpy as np
import pandas as pd
from crocoiteeuclasegalenet16 import target
from crocoiteeuclaseirisclock16 import FILE, OUT, SPLITS, data
from crocoiteeuclasejadeeval16 import BITS, MASK, losses, m, rotate, score, terms
from crocoitefeedscore16 import first, units


def main():
    b, z, d, active, path = data()
    rows = []
    calls = []
    with np.load(FILE) as f, np.load(MASK) as law:
        ix = f["ix"]
        ids0 = np.flatnonzero(active)[ix]
        s = b["s"][ids0]
        live = b["alive"][ids0]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        t = z["t"][s]
        lag = path["lag"][ix]
        plan = units(dict(r=ids), r, dict(all=r >= 0))
        claim = f["y"][:, :, :2].any(2)
        dead = b["y"][ids0].any(2)
        safe = claim & ~dead[:, :5]
        print("claim, safe", claim.sum(), safe.sum())
        prev = np.full(len(b["win"]), -1)
        prev[ids0] = np.arange(len(ix))
        keep = prev[law["n"]] >= 0
        n = prev[law["n"][keep]]
        mask = law["m"][keep]
        survivors = (BITS[mask, :5] == 0) & live[n, :5]
        size = live.reshape(-1, 2, 5).sum(2)
        counts = dead.reshape(-1, 2, 5).sum(2)
        clock = b["state"][ids0, 0]
        c = terms(size, counts, clock, "count")
        query = terms(size[n], BITS[mask].reshape(-1, 2, 5).sum(2), clock[n], "count")
        near = np.exp(-path["route"][ix, 4] / 750) * live
        static = np.c_[
            near[:, :5].max(1),
            near[:, 5:].max(1),
            near[:, :5].sum(1),
            near[:, 5:].sum(1),
            np.exp(-path["age"][ix] / 320),
        ]
        for split in SPLITS:
            k = split + "_"
            w = law[k + "instant"][keep]

            def pool(p, w=w):
                return np.bincount(n, weights=p * w, minlength=len(ix))

            np.testing.assert_allclose(pool(1), 1, atol=1e-7)
            surv = np.stack([pool(x) for x in survivors.T], 1)
            p = f[k + "free"][:, :, :2].sum(2)
            wrong = rotate(live)[:, :5]
            probs = dict(
                product=p * surv,
                raw=p,
                wrong=p * np.take_along_axis(surv, wrong, axis=1),
                uniform=p * surv.sum(1, keepdims=True) / size[:, :1],
                half=p * (1 + surv) / 2,
            )
            costs = {j: np.c_[((v - safe) ** 2).sum(1), (v.sum(1) - safe.any(1)) ** 2] for j, v in probs.items()}
            score(rows, d, plan, split, "safe", costs, ["actor", "any"], "product")
            for mode in ("product", "raw"):
                u = probs[mode]
                risk = u.max(1)
                who = u.argmax(1)
                for cut in (0.2, 0.35, 0.5):
                    call = first(r, t, risk >= cut, risk)
                    hits = call[safe[call, who[call]]]
                    calls.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            calls=len(call),
                            hits=len(hits),
                            mean=risk[call].mean(),
                            picked=claim[call, who[call]].sum(),
                            lead_ms=np.median(lag[hits]) * 1000 / 64 if len(hits) else np.nan,
                        )
                    )
            for endpoint, truth in (("win", b["win"]), ("plant", target(b, z).astype(float))):
                y = truth[ids0]
                vals = {}
                for key, label in dict(base=np.zeros(len(ix)), claim=claim.any(1), safe=safe.any(1)).items():
                    pred = np.zeros((len(ix), 5))
                    for tr, te in zip(b[k + "tr"][:, ids0], b[k + "te"][:, ids0], strict=True):
                        xx, st = m.transform(b["state"][ids0], tr)
                        mat = np.c_[xx, 4 * static[tr], 4 * c[tr], 4 * label[tr]]
                        beta = m.logistic(mat, y[tr], penalty=120)
                        pred[te, 0] = np.c_[st(b["state"][ids0[te]]), 4 * static[te]] @ beta[:-4]
                        pred[te, 1:] = 4 * beta[-4:]
                    logit = pred[n, 0] + np.einsum("ij,ij->i", query, pred[n, 1:4])
                    low = m.expit(logit)
                    delta = m.expit(logit + pred[n, 4]) - low
                    branch = np.einsum("ij,ij->i", survivors, p[n]) if key == "safe" else p.sum(1)[n]
                    vals[key] = losses(y, pool(low + delta * branch))
                score(rows, d, plan, split, "price", vals, [endpoint, endpoint + "_log"], "base")
            print(split)
    for key, table in [("safe", rows), ("warning", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseiris" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
