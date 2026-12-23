"""First forecast per round on a chronological merged stream of updates.
No requirement that the original holder die or that the target remain visible."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT, score, units
from crocoitereliefearly16 import FILE, NAMES, development, g, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        r, h, v, i, u, down, y, prior, dmg, kill = [
            f[k] for k in ("r", "h", "v", "i", "u", "down", "y", "prior", "dmg", "kill")
        ]
        ids, rid = np.unique(z["r"][r], return_inverse=True)
        time = z["t"][r] + h
        seen = z["view"][r, np.searchsorted(z["hs"], h), v, i]
        masks = dict(all=r >= 0, onset=h == 0, early=h <= 16, late=h == 32, screen=~seen, seen=seen, down=down)
        plan = units(dict(r=ids), rid, masks)
        win = d.win.to_numpy()[z["r"][r]] == (v < 5)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            loss = {k: (p - y) ** 2 for k, p in bank.items() if k != "direct"}
            score(rows, d, plan, split, "reply", loss, NAMES, "full")
            if "direct" in bank:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "hit",
                    dict(full=loss["full"][:, :1], direct=(bank["direct"] - y[:, :1]) ** 2),
                    ["hit"],
                    "full",
                )
            for name in ("full", "current", "peer"):
                for target, j in (("hit", 0), ("trade", 2)):
                    p = bank[name][:, j]
                    lead = dmg if j == 0 else kill
                    for scope, eligible in dict(
                        all=~prior, early=(h <= 16) & ~prior, down=down & ~prior, screen=~seen & ~prior
                    ).items():
                        for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                            sel = np.flatnonzero(eligible & (p >= cut))
                            if not len(sel):
                                continue
                            order = sel[np.lexsort((v[sel], r[sel], -p[sel], time[sel], rid[sel]))]
                            pick = order[np.unique(rid[order], return_index=True)[1]]
                            ok = y[pick, j] > 0
                            good = pick[ok]
                            rows.append(
                                dict(
                                    panel="alert",
                                    design=name,
                                    endpoint=target,
                                    scope=scope,
                                    split=split,
                                    n=len(pick),
                                    total=len(np.unique(rid[eligible])),
                                    cut=cut,
                                    expected=p[pick].mean(),
                                    actual=ok.mean(),
                                    hits=len(good),
                                    lead=np.median(lead[good]) if len(good) else np.nan,
                                    long=(lead[good] >= 16).sum(),
                                    reply=y[pick, 0].sum(),
                                    trade=y[pick, 2].sum(),
                                    dead=y[pick, 3].sum(),
                                    wins=win[pick].sum(),
                                    visible=seen[pick].sum(),
                                )
                            )
                            if (
                                split == "strict"
                                and name == "full"
                                and scope == "early"
                                and cut == 0.3
                                and target == "trade"
                            ):
                                for sel2 in (good[lead[good] >= 16], pick[~ok]):
                                    for a in sel2[:2]:
                                        print(
                                            d.iloc[z["r"][r[a]]][["demo", "round"]].tolist(),
                                            time[a],
                                            h[a],
                                            i[a],
                                            u[a],
                                            v[a],
                                            p[a],
                                            y[a],
                                            lead[a],
                                            seen[a],
                                            down[a],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
