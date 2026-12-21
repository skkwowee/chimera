"""First recovery calls, influence and timing. Spectator development only.

Held predictions are fixed for series resampling. Very quick pickups
contribute to Brier, but offer little lead time. For evaluating the
effect on longer calls, also re-score the unmodified forecast for
pickups 0.5–2s ahead, counting very quick pickups as negatives.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "recovergrid-local.npz") as z:
        r, clock, tick, wait, who, picker, x = [z[k] for k in ("r", "clock", "tick", "wait", "who", "picker", "x")]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        elapsed = wait[use] / 64
        target = (elapsed > 0) & (elapsed <= 2)
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[idx]
        choices = (x[use, -1, :5, 5] > 0).sum(1) >= 2
        first = np.zeros(len(idx), bool)
        first[choose(rd, clock[use], idx >= 0)] = True
        with np.load(OUT / f"recoveraim-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            np.testing.assert_array_equal(z["tick"], tick[use])
            p = {k: 1 - z[k + "2"][:, 0] for k in ("origin", "old", "facing", "wall")}
            role = z["facing2"][:, 1:].argmax(1)
        masks = dict(
            all=idx >= 0, first=first, multiple=choices, other=d["map"].to_numpy()[idx] != "nuke", late_target=idx >= 0
        )
        for scope, ok in masks.items():
            y = target & (elapsed > 0.5) if scope == "late_target" else target
            diff = setup(d, idx[ok])
            loss = {k: (y[ok] - v[ok]) ** 2 for k, v in p.items()}
            series = pd.factorize(d.series.iloc[idx[ok]])[0]
            for k, v in p.items():
                net = loss["origin"] - loss[k]
                omit = np.argsort(np.bincount(series, net))[-2:]
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=ok.sum(),
                    events=y[ok].sum(),
                    rate=y[ok].mean(),
                    forecast=v[ok].mean(),
                    brier=loss[k].mean(),
                    **diff(net),
                    omit_best_two=net[~np.isin(series, omit)].mean(),
                )
                row.update({"old_" + a: b for a, b in diff(loss["old"] - loss[k]).items()})
                rows.append(row)
        for k, v in p.items():
            for cutoff in (0.25, 0.4, 0.5):
                call = choose(rd, clock[use], v >= cutoff)
                if not len(call):
                    continue
                hit = call[target[call]]
                rows.append(
                    dict(
                        split=split,
                        scope="alert",
                        model=k,
                        n=len(call),
                        cutoff=cutoff,
                        events=len(hit),
                        rate=len(hit) / len(call),
                        forecast=v[call].mean(),
                        miss=len(call) - len(hit),
                        lead=np.median(elapsed[hit]) if len(hit) else np.nan,
                        coverage=len(hit) / np.unique(rd[target]).size,
                        timely=(elapsed[hit] > 0.5).sum(),
                        named=(role[hit] == picker[use][hit]).sum() if k == "facing" else np.nan,
                    )
                )
                if k == "facing" and cutoff == 0.4 and split == "maps":
                    for wanted in (True, False):
                        options = call[(target[call] == wanted) & (elapsed[call] > 0.5 if wanted else True)]
                        for m in options[np.argsort(-v[options])[:2]]:
                            z = np.flatnonzero(use)[m]
                            print(
                                d.iloc[idx[m]][["demo", "round", "win"]].tolist(),
                                tick[z],
                                clock[z],
                                who[z],
                                role[m],
                                v[m],
                                p["origin"][m],
                                elapsed[m],
                                picker[z],
                            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recovercheck.csv", index=False)
    print(out.query("model=='facing' and (scope=='all' or cutoff==.4)").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
