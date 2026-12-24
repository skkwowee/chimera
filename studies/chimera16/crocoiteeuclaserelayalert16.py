"""First offline bookmark per round for an off-angle turn, directed hit, or loss."""

import numpy as np
import pandas as pd
from crocoiteeuclaserelayread16 import OUT, SPLITS, scopes, store


def main():
    rows = []
    with (
        np.load(store("grid")) as n,
        np.load(store("pair")) as a,
        np.load(store("net")) as net,
        np.load(store("exchange")) as e,
        np.load(store("roster")) as f,
    ):
        groups = scopes(a)
        for split in SPLITS:
            k = split + "_"
            for name in ("step", "shot", "align", "damage", "ctLoss", "tLoss"):
                if name.endswith("Loss"):
                    i = np.arange(len(n["r"]))
                    c = int(name == "ctLoss")
                    delay = f["delay"].reshape(-1, 2, 5)[:, c].min(1)
                    prob = e[k + "cue"][:, 1 + 2**c] + e[k + "cue"][:, 4]
                    mask = i >= 0
                    cuts = (0.3, 0.45, 0.6, 0.75)
                    hit = delay <= 128
                else:
                    i = a["i"]
                    mask = groups[name] if name in ("step", "shot") else groups["quiet"] & (a["step"] | a["fire"])
                    col = {"align": 0, "step": 1, "shot": 1, "damage": 2}[name]
                    prob = net[k + "sound"][:, col]
                    delay = a[("align", "turn", "hit")[col]]
                    hit = net["y"][:, col] > 0
                    cuts = (0.05, 0.1, 0.2) if col == 2 else (0.2, 0.3, 0.4, 0.5, 0.6)
                r = n["r"][i]
                tick = n["tick"][i]
                for cut in cuts:
                    sel = np.flatnonzero(mask & (prob >= cut))
                    if not len(sel):
                        continue
                    sel = sel[np.lexsort((sel, -prob[sel], tick[sel], r[sel]))]
                    h = sel[np.unique(r[sel], return_index=True)[1]]
                    yes = h[hit[h]]
                    lead = delay[yes] / 64
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            cut=cut,
                            eligible=len(np.unique(r[mask])),
                            n=len(h),
                            positive=len(yes),
                            miss=len(h) - len(yes),
                            predicted=prob[h].mean(),
                            observed=hit[h].mean(),
                            median=np.median(lead) if len(yes) else np.nan,
                            early=(lead >= 0.5).sum(),
                        )
                    )
                    if split == "strict" and cut == 0.4 and name in ("step", "shot"):
                        for bucket in (yes, h[~hit[h]]):
                            for u in bucket[:4]:
                                print(
                                    name,
                                    r[u],
                                    tick[u],
                                    a["j"][u],
                                    a["h"][u],
                                    round(prob[u], 3),
                                    delay[u],
                                    a["hit"][u],
                                    round(a["dist"][u]),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelayalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
