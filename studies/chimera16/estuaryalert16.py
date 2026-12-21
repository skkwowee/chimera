"""Which other live player is next at risk? Development spectator alerts.

At a firearm injury omit both combatants and consider all remaining
live players. Score the maximum predicted player-risk per task. First
crossings apply within round. Report a separate top-100 ranking on
the first eligible injury per round. Paired comparisons score competing
forecasts on identical players, with one vote per injury. The outcome
can be true of several players. Trade requires returning any teammate's
recent gun loss. Clean requires a gun kill and surviving the two seconds.
Timing is time to that actor's first qualifying event. A death before
the warning window counts against late. Round records are associations.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import labels
from estuarynet16 import TARGETS, file
from history16 import OUT, development
from leanwarn16 import bounds, first
from order16 import weights


def main():
    d = development()[0]
    z = read()
    r = z["r"]
    a = z["i"]
    v = z["j"]
    away = z["live"] & (a[:, None] != np.arange(10)) & (v[:, None] != np.arange(10))
    assert away.any(1).all()
    frame = d.iloc[r]
    w = weights(frame)
    y = labels(z)[:, :, [0, 1, 2, 3, 7, 8]]
    with np.load(OUT / "deltarisk-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        linear = f["cover"][:, :, [0, 1, 2, 3, 7, 8]]
    with np.load(OUT / "deltatrade-local.npz") as f:
        np.testing.assert_array_equal(f["tick"], z["tick"])
        linear[:, :, 2] = f["current"][:, :, 0]
        traded = f["lag"]
    pred = dict(linear=linear)
    for key in ["mechanics", "family", "peer", "blank", "joint", "solo", "rotate"]:
        with np.load(file("strict", key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["tick"], z["tick"])
            pred[key] = f["player224"]
    death = z["died"]
    hits = np.full_like(death, 999)
    i, j = np.where((z["killer"] >= 0) & (death <= 128))
    np.minimum.at(hits, (i, z["killer"][i, j]), death[i, j])
    np.testing.assert_array_equal(hits <= 128, y[:, :, 1])
    firstcase = first(r >= 0, r, z["tick"])
    rows = []
    for k, task in enumerate(TARGETS[:5]):
        t = [death, hits, traded, death, hits][k]
        cut = [0.5, 0.5, 0.3, 0.2, 0.4][k]
        loss = {key: (((p[:, :, k] - y[:, :, k]) ** 2) * away).sum(1) / away.sum(1) for key, p in pred.items()}
        for ref, x in loss.items():
            if ref == "mechanics":
                continue
            diff = x - loss["mechanics"]
            rows.append(
                dict(
                    scope="score",
                    task=task,
                    model=ref,
                    n=len(r),
                    base=w @ x,
                    mechanics=w @ loss["mechanics"],
                    gain=w @ diff,
                    **compare(frame, diff, w),
                )
            )
        for model, p in pred.items():
            probability = np.where(away, p[:, :, k], -1)
            value = probability.max(1)
            actor = probability.argmax(1)
            one = firstcase[np.argsort(-value[firstcase], kind="stable")[:100]]
            sel = first(value >= cut, r, z["tick"])
            for scope, ids in [("top", one), ("alert", sel)]:
                if len(ids) == 0:
                    continue
                who = actor[ids]
                target = y[ids, who, k]
                lag = t[ids, who][target]
                low, high = bounds(target, frame.series.to_numpy()[ids])
                success = d.win.to_numpy()[r[ids]] == (who < 5)
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=model,
                        n=len(ids),
                        threshold=cut if scope == "alert" else None,
                        hits=target.sum(),
                        false=(~target).sum(),
                        forecast=value[ids].mean(),
                        rate=target.mean(),
                        lo=low,
                        hi=high,
                        half=(lag >= 32).sum(),
                        early=(lag >= 64).sum(),
                        median=np.median(lag) / 64 if len(lag) else None,
                        won_hit=success[target].mean() if target.any() else None,
                        won_miss=success[~target].mean() if not target.all() else None,
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "estuaryalert.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            (tab.scope == "score") & tab.model.isin(["linear", "family", "peer"]),
            ["task", "model", "base", "mechanics", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )
    print(
        tab.loc[
            tab.model == "mechanics", ["scope", "task", "n", "hits", "forecast", "rate", "half", "early", "median"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
