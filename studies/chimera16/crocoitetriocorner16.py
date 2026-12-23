"""Conditional returner diagnostics and live first alerts, with
hypothetical geometry generated from the forecast frame alone."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, development, first, g, read, sample
from crocoitetriobase16 import K, R, V
from crocoitetriopeek16 import FILE, LINES
from crocoitetrioscore16 import EDGE, lift, metrics, score, units


def main():
    a = read()
    z = sample()
    d = development()[0]
    rows = []
    with np.load(EDGE) as f, np.load(FILE) as b, np.load(LINES) as cache:
        s, h, pair, slot, trade, live = [f[k] for k in ("s", "h", "pair", "slot", "trade", "live")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        line = cache["out"]
        ix = np.arange(len(s))
        y = pair.clip(max=49)
        allowed = live[ix[:, None], R[y]]
        multiple = allowed.sum(1) > 1
        seen = z["view"][s[:, None], np.searchsorted(z["hs"], h)[:, None], R[y], K[y, None]]
        clear = (seen & allowed).any(1)
        room = line[ix[:, None], R[y], K[y, None], 1:5].any(2) & allowed
        distinct = room.any(1) & (room.sum(1) < allowed.sum(1))
        plan = units(dict(r=ids), r, dict(all=ix >= 0, onset=h == 0, late=h == 32))
        valid = multiple & trade
        cond = units(
            dict(r=ids),
            r,
            dict(choice=valid, none=valid & ~clear, contrast=valid & ~clear & distinct, clear=valid & clear),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            base, identity = {}, {}
            for mode in ("peek", "zero", "wrong", "ally", "side", "reverse"):
                if split != "strict" and mode in ("ally", "side", "reverse"):
                    continue
                p = lift(f, b, split, mode, "full")
                base[mode], identity[mode] = metrics(p, pair, slot, trade)
                top = p.reshape(len(s), -1).argmax(1)
                j = top // 4
                w = R[j, top % 4]
                prob = p[ix, j, top % 4]
                visible = z["view"][s, np.searchsorted(z["hs"], h), w, K[j]]
                possible = line[ix, w, K[j], 1:5].any(1)
                correct = (pair == j) & (top % 4 == slot) & trade
                for cut in (0.05, 0.1, 0.15, 0.2):
                    pick = first(a, z, prob, cut, ix >= 0)
                    for scope, mask in dict(
                        all=ix >= 0, visible=visible, opens=~visible & possible, blocked=~visible & ~possible
                    ).items():
                        selected = pick[mask[pick]]
                        if not len(selected):
                            continue
                        good = selected[correct[selected]]
                        rows.append(
                            dict(
                                panel="clip",
                                design=mode,
                                scope=scope,
                                split=split,
                                n=len(selected),
                                cut=cut,
                                expected=prob[selected].mean(),
                                exact=len(good),
                                miss=len(selected) - len(good),
                                other=(trade[selected] & ~correct[selected]).sum(),
                                lead=np.median(a["first"][good]) if len(good) else np.nan,
                                reply=np.median(a["reply"][good]) if len(good) else np.nan,
                            )
                        )
                        if scope == "opens" and mode == "peek" and split == "strict" and cut == 0.1:
                            for subset in (good[a["first"][good] >= 16], selected[~trade[selected]]):
                                for t in subset[:2]:
                                    print(
                                        d.iloc[z["r"][s[t]]][["demo", "round"]].tolist(),
                                        z["t"][s[t]] + h[t],
                                        K[j[t]],
                                        V[j[t]],
                                        w[t],
                                        prob[t],
                                        a["first"][t],
                                        a["reply"][t],
                                        a["path"][t],
                                        line[t, w[t], K[j[t]]],
                                    )
            score(rows, d, plan, split, "risk", base, ["log", "binary", "brier", "trade"], "peek")
            score(
                rows,
                d,
                cond,
                split,
                "identity",
                identity,
                ["log", "return_log", "triple_error", "pair_error", "return_error"],
                "peek",
            )
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetriocorner.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
