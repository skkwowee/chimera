"""Predict ANY supporting hit from candidate probabilities. The product
is a working conditional independence assumption. Compare max, capped
sum and the joint support model on identical rows including zero allies.
"""

import numpy as np
import pandas as pd
from crocoitepulseally16 import development, g, m, prepare, sample
from crocoitepulsepathscore16 import FILE, delay
from crocoitepulsescore16 import e, setup, slot


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    arms, masks, outcome = prepare(z)
    r, u = np.where(masks["all"])
    y = outcome[r, u]
    lead = delay(z, use) - 16
    obs = lead <= 112
    np.testing.assert_array_equal(obs, (outcome * masks["all"]).any(1)[use])
    rows = []
    with np.load(FILE) as f:
        for k in b:
            np.testing.assert_array_equal(b[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ps = {"joint": f[split + "_full"][:, 1], "direct": f[split + "_direct"][:, 1]}
            for name in ("full", "stale", "wrong", "mute"):
                if split != "strict" and name != "full":
                    continue
                x = arms[name]
                p = np.zeros_like(outcome)
                for tr, te in zip(*cv, strict=True):
                    train, test = tr[r], te[r]
                    a, st = m.transform(x, train)
                    p[r[test], u[test]] = m.expit(st(x[test]) @ m.logistic(a, y[train], penalty=65))
                p = p[use]
                ps[name] = 1 - np.prod(1 - p, 1)
                if name == "full":
                    top = p.argmax(1)
                    ps["max"] = p.max(1)
                    ps["sum"] = p.sum(1).clip(0, 1)
            for scope, (rr, reduce) in units.items():
                meta = d.iloc[rr].reset_index(drop=True)
                err = {k: reduce(((h - obs) ** 2)[:, None]) for k, h in ps.items()}
                for k, v in err.items():
                    if k != "full":
                        g.summarize(rows, meta, "support", split, scope, k + "_vs_full", ["brier"], v, err["full"])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
            p = ps["full"]
            for cut in (0.3, 0.5, 0.7, 0.8):
                sel = e.first_crossing(b, p, cut)
                if not len(sel):
                    continue
                good = sel[obs[sel]]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design="full",
                        cut=cut,
                        n=len(sel),
                        eligible=len(units["round"][0]),
                        hits=len(good),
                        useful=(lead[good] >= 16).sum(),
                        forecast=p[sel].mean(),
                        observed=obs[sel].mean(),
                        lead=np.median(lead[good]) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and cut == 0.7:
                    for ids in (good[lead[good] >= 16], sel[~obs[sel]]):
                        if len(ids):
                            a = ids[np.argmax(p[ids])]
                            h = d.iloc[b["r"][a]]
                            print(
                                h.demo,
                                h["round"],
                                b["t"][a],
                                slot(b["i"][a]),
                                slot(b["j"][a]),
                                slot(top[a]),
                                p[a],
                                lead[a],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulseunion.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
