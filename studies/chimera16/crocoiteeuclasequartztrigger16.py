"""At confirmed incoming damage retrieve the most recent eligible forecast
at least 16 ticks old. Never use future responses for selection."""

import numpy as np
import pandas as pd
from crocoiteeuclasequartzpathscore16 import FILE, LABEL, OUT, SPLITS, load
from crocoiteeuclasequartzteam16 import FILE as TEAM
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    with np.load(LABEL) as f:
        n, i, k = np.where(f["late"])
        v = {name: f[name][n, i, k] for name in f.files}
    lag = b["give"][n, i, k]
    t = ticks[n] + lag
    identity = np.stack([r[n], t, i, k], 1)
    _, g = np.unique(identity, axis=0, return_inverse=True)
    keep = first(g, -ticks[n].astype(float), np.ones(len(n), bool), np.zeros(len(n)))
    unique = np.zeros(len(n), bool)
    unique[keep] = True
    print(len(n), len(keep), len(np.unique(r[n])))
    _, group = np.unique(d.series.to_numpy()[ids][r[n]], return_inverse=True)
    m = group.max() + 1
    counts = np.random.default_rng(1345).multinomial(m, np.ones(m) / m, size=3000)

    def draw(ix):
        return counts @ np.bincount(group[ix], minlength=m)

    rows = []
    with np.load(FILE) as a, np.load(TEAM) as c:
        for split in SPLITS:
            bank = {}
            for name in ("factor", "pool", "chain", "pad", "react", "ready", "move", "wrong", "actor"):
                src = a if name in ("factor", "pool", "chain") else c
                p = src[split + "_" + name][n, i, k]
                bank[name] = p[:, 1:] / p[:, :1].clip(min=1e-12)
            for target, col, cuts in (
                ("help", 2, (0, 0.15, 0.25, 0.4)),
                ("reply", 1, (0, 0.3, 0.5)),
                ("traded", 5, (0, 0.05, 0.1)),
            ):
                for cohort, valid in dict(
                    all=unique, fresh=unique & ~v["prior"], standing=unique & ~v["immediate"]
                ).items():
                    for cut in cuts:
                        for name, p in bank.items():
                            q = p[:, col]
                            ix = first(r[n], t, valid & (q >= cut), q)
                            if not len(ix):
                                continue
                            h = ix[v[target][ix]]
                            miss = ix[~v[target][ix]]
                            den = draw(ix)
                            lo, hi = np.quantile(draw(h)[den > 0] / den[den > 0], [0.025, 0.975])
                            wait = v[{"reply": "ownlag", "help": "allylag", "traded": "lost"}[target]]
                            rows.append(
                                dict(
                                    split=split,
                                    target=target,
                                    mode=name,
                                    cohort=cohort,
                                    cut=cut,
                                    n=len(ix),
                                    coverage=len(ix) / len(ids),
                                    mean=q[ix].mean(),
                                    hits=len(h),
                                    false=len(miss),
                                    precision=len(h) / len(ix),
                                    low=lo,
                                    high=hi,
                                    age=np.median(lag[ix]) / 64,
                                    follow=np.median(wait[h]) / 64 if len(h) else np.nan,
                                    **{
                                        key: v[key][h].sum()
                                        for key in ("prior", "before", "after", "tie", "direct", "immediate", "traded")
                                    },
                                )
                            )
                            if (
                                split == "strict"
                                and cohort == "fresh"
                                and name in ("react", "pool")
                                and target == "help"
                                and cut == 0.25
                            ):
                                for j in np.r_[
                                    h[v["before"][h]][:1], h[v["traded"][h]][:1], h[v["after"][h]][:1], miss[:1]
                                ]:
                                    print(
                                        name,
                                        n[j],
                                        5 * i[j] + k[j],
                                        q[j],
                                        lag[j],
                                        *[
                                            v[key][j]
                                            for key in ("allylag", "death", "lost", "direct", "traded", "firstmate")
                                        ],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartztrigger.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
