"""Fixed-horizon delayed calls and timing-aware victim-only probability."""

import numpy as np
import pandas as pd
from crocoitepulsenet16 import FILE, at, development, eligible, g, sample, timing
from crocoiterolealert16 import e, m, plans, slot
from crocoiteroleclock16 import FILE as OLD


def setup(z):
    use = eligible(z)
    b = {k: z[k][use] for k in ("r", "t", "i", "j")}
    full = np.ones(len(b["r"]), bool)
    units = plans(b, full)
    same = (at(z, 16)[use, :, 5] > 0) == z["live"][use]
    units["intact"] = plans(b, same.all(1))["round"]
    prior = at(z, -1)[use, :, 5].copy()
    prior[np.arange(len(full)), b["j"]] -= z["dmg"][use]
    units["quiet"] = plans(b, (prior == at(z, 16)[use, :, 5]).all(1))["round"]
    return b, use, units


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    s, v = (h[use] for h in timing(z))
    hit = (s > 128) & (v <= 128)
    rows = []
    with np.load(FILE) as f, np.load(OLD) as old:
        for key in b:
            np.testing.assert_array_equal(b[key], f[key])
            np.testing.assert_array_equal(z[key], old[key])
        for split in ("strict", "teams", "maps"):
            base = old[split + "_track"][use]
            ps = {"conditioned": (base[:, 8] + base[:, 11]) / (base[:, 0] + base[:, 7:].sum(1))}
            for key in f.files:
                if key.startswith(split + "_"):
                    p = f[key]
                    ps[key.removeprefix(split + "_")] = p[:, 1] if p.shape[1] == 2 else p[:, 8] + p[:, 11]
            for scope, (r, reduce) in units.items():
                err = {k: reduce(((w - hit) ** 2)[:, None]) for k, w in ps.items()}
                for k, a in err.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "duel",
                            split,
                            scope,
                            k + "_vs_full",
                            ["brier"],
                            a,
                            err["full"],
                        )
                if scope == "round":
                    print(split, {k: round(float(a.mean()), 6) for k, a in err.items()})
            for k, p in ps.items():
                for cut in (0.5, 0.6, 0.7, 0.8):
                    sel = e.first_crossing(b, p, cut)
                    if not len(sel):
                        continue
                    good = sel[hit[sel]]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="first",
                            design=k,
                            cut=cut,
                            n=len(sel),
                            eligible=len(units["round"][0]),
                            hits=len(good),
                            late=((v[good] - 16) < 16).sum(),
                            forecast=p[sel].mean(),
                            observed=hit[sel].mean(),
                            lead=np.median(v[good] - 16) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and k == "full" and cut == 0.7:
                        for ids in (good[v[good] > 32], sel[~hit[sel]]):
                            if len(ids):
                                j = ids[np.argmax(p[ids])]
                                h = d.iloc[b["r"][j]]
                                print(h.demo, h["round"], b["t"][j], slot(b["i"][j]), slot(b["j"][j]), p[j], s[j], v[j])
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulsescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
