"""Spectator bookmarks. Each selected pair may be correct on a tie."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitekyanitenet16 import FILE, LABEL
from crocoitekyanitereact16 import FILE as REACT


def main():
    rows = []
    with np.load(FILE) as a, np.load(REACT) as b, np.load(LABEL) as c:
        y = a["target"]
        i = np.arange(len(y))
        visible = a["visible"].reshape(-1, 40)
        for split in ("strict", "teams", "maps"):
            for mode in ("event", "mute", "base"):
                p = (b if mode == "event" else a)[split + "_" + mode]
                for scope, mask in (("all", ~np.zeros_like(visible)), ("hidden", ~visible)):
                    for outcome, j in (("next", None), ("safe", 0), ("trade", 1)):
                        prob = p.sum(2) if j is None else p[:, :, j]
                        truth = y.sum(2) if j is None else y[:, :, j]
                        pick = np.where(mask, prob, -1).argmax(1)
                        peak = prob[i, pick]
                        right = truth[i, pick] > 0
                        lag = (a["time"][i, pick] - 32) / 64
                        contact = (np.minimum(c["hit"], c["back"]).reshape(-1, 40)[i, pick] - 32) / 64
                        for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65):
                            use = peak >= cut
                            if not use.any():
                                continue
                            hit = use & right
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    scope=scope,
                                    event=outcome,
                                    cut=cut,
                                    alerts=use.sum(),
                                    coverage=use.mean(),
                                    predicted=peak[use].mean(),
                                    actual=truth[i, pick][use].mean(),
                                    correct=hit.sum(),
                                    false_alarms=(use & ~right).sum(),
                                    lead=np.median(lag[hit]) if hit.any() else np.nan,
                                    half=(hit & (lag >= 0.5)).sum(),
                                    prior=(hit & (contact >= 0.5) & (contact <= lag)).sum(),
                                    contact=np.median(contact[hit & (contact <= lag)])
                                    if (hit & (contact <= lag)).any()
                                    else np.nan,
                                )
                            )
                            if (split, mode, scope, outcome, cut) == ("strict", "event", "hidden", "next", 0.3):
                                for t in [*i[hit & (lag >= 0.5)][:3], *i[use & ~right][:3]]:
                                    k = t * 40 + pick[t]
                                    print(
                                        t,
                                        peak[t],
                                        c["off"][c["look"][k]],
                                        c["hit"][k],
                                        c["kill"][k],
                                        c["trade"][k],
                                        a["time"][t].min(),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekyanitereview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
