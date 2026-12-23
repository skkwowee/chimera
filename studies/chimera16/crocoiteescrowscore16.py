"""Chronological first crossing before responder fire and holder loss."""

import numpy as np
import pandas as pd
from crocoiteescrownet16 import FILE, NAMES, OUT, development, g, sample
from crocoiteonairpair16 import score, units
from crocoitereliefearly16 import FILE as LEGACY


def first(a, z, p, mask, cut):
    sel = np.flatnonzero(mask & (p >= cut))
    r = a["r"][sel]
    rr = z["r"][r]
    time = z["t"][r] + a["h"][sel]
    order = np.lexsort((a["v"][sel], r, -p[sel], time, rr))
    return sel[order[np.unique(rr[order], return_index=True)[1]]]


def read():
    with np.load(FILE) as f:
        return {k: f[k] for k in f.files}


def main():
    a = read()
    z = sample()
    d = development()[0]
    rows = []
    r, h, v, i, u, y = [a[k] for k in ("r", "h", "v", "i", "u", "y")]
    ids, rid = np.unique(z["r"][r], return_inverse=True)
    seen = z["view"][r, np.searchsorted(z["hs"], h), v, i]
    win = d.win.to_numpy()[z["r"][r]] == (v < 5)
    masks = dict(all=h >= 0, onset=h == 0, early=h <= 16, choice=a["choice"], quiet=a["quiet"], line=seen, screen=~seen)
    plan = units(dict(r=ids), rid, masks)
    with np.load(LEGACY) as f:
        for key in ("r", "h", "u", "i", "v"):
            np.testing.assert_array_equal(a[key], f[key][a["index"]])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): a[k].astype(float) for k in a if k.startswith(split + "_")}
            direct = bank.pop("direct")
            loss = {k: (p - y) ** 2 for k, p in bank.items()}
            score(rows, d, plan, split, "joint", loss, NAMES, "full")
            legacy = f[split + "_full"][a["index"], 2]
            scores = {k: p[:, 2] for k, p in bank.items()}
            scores.update(direct=direct[:, 0], legacy=legacy)
            score(
                rows,
                d,
                plan,
                split,
                "trade",
                {k: ((p - y[:, 2]) ** 2)[:, None] for k, p in scores.items()},
                ["trade"],
                "full",
            )
            for name, p in scores.items():
                for scope, mask in masks.items():
                    if scope != "all" and name != "full":
                        continue
                    for cut in (0.05, 0.1, 0.15, 0.2, 0.3):
                        j = first(a, z, p, mask, cut)
                        if not len(j):
                            continue
                        good = j[y[j, 2] > 0]
                        missed = j[y[j, 2] == 0]
                        falls = a["fall"][good]
                        rows.append(
                            dict(
                                panel="call",
                                split=split,
                                design=name,
                                scope=scope,
                                cut=cut,
                                n=len(j),
                                possible=len(np.unique(rid[mask])),
                                forecast=p[j].mean(),
                                actual=y[j, 2].mean(),
                                trades=len(good),
                                fall=np.median(falls) if len(good) else np.nan,
                                lead=np.median(a["kill"][good]) if len(good) else np.nan,
                                long=(falls >= 16).sum(),
                                wins=win[j].sum(),
                                trade_wins=win[good].sum(),
                                miss_wins=win[missed].sum(),
                                visible=seen[j].sum(),
                                **dict(zip(NAMES, y[j].sum(0), strict=True)),
                            )
                        )
                        if split == "strict" and scope == "all" and name == "full" and cut == 0.1:
                            for subset in (good[falls >= 16], missed[y[missed, 6] > 0], missed[y[missed, 3] > 0]):
                                for b in subset[:2]:
                                    print(
                                        d.iloc[z["r"][r[b]]][["demo", "round"]].tolist(),
                                        z["t"][r[b]] + h[b],
                                        h[b],
                                        i[b],
                                        u[b],
                                        v[b],
                                        p[b],
                                        y[b],
                                        a["fall"][b],
                                        a["kill"][b],
                                        seen[b],
                                        win[b],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
