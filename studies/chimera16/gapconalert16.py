"""Chronological spectator calls for a pair kill without a two-second trade.

Threshold each model independently at the first eligible snapshot per
round. A comparison on the original revised-camera picks holds selection
fixed. Count the kill first, including when either side could get it.
The lead clock starts at the forecast and ends at the kill, not the shot.
"""

import numpy as np
import pandas as pd
from gapconsequence16 import labels
from gaplanes16 import calls
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    live = h[:, -1, :, 5] > 0
    rows = []
    for split in ("teams", "maps", "extra"):
        z = np.load(OUT / f"gapconsequence-{split}-local.npz")
        camera = np.load(OUT / f"gaplanehold-{split}-local.npz")
        for k in ("r", "i", "j", "quiet"):
            np.testing.assert_array_equal(z[k], camera[k])
        r, i, j, q = [z[k] for k in ("r", "i", "j", "quiet")]
        assert ((r >= n) == (split == "extra")).all()
        rounds = rd[r]
        time = d.seconds.to_numpy()[r]
        y, trade, lead = labels(r, i, j, live)
        target = (y > 0) & ~trade
        ids = pd.factorize(d.series.iloc[r])[0]
        count = ids.max() + 1
        boot = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
        old = calls(rounds, time, camera["both"], q, 0.5)
        for key in ["net_personal", "net_near", "net_angles", "net_chain"]:
            p = z[key]
            prob = 1 - p[:, 0]
            direction = 1 + p[:, 1:].argmax(1)
            for policy in ("camera", "either", "named"):
                score = p[:, 1:].max(1) if policy == "named" else prob
                ok = target & ((direction == y) if policy == "named" else True)
                for level in [0.5] if policy == "camera" else [0.3, 0.4, 0.5, 0.6]:
                    pick = old if policy == "camera" else calls(rounds, time, score, q, level)
                    if not len(pick):
                        continue
                    hits = pick[ok[pick]]
                    g = ids[pick]
                    draw = boot @ np.bincount(g, ok[pick], minlength=count)
                    mass = boot @ np.bincount(g, minlength=count)
                    lo, hi = np.quantile(draw[mass > 0] / mass[mass > 0], [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            policy=policy,
                            level=level,
                            calls=len(pick),
                            correct=len(hits),
                            no_kill=(y[pick] == 0).sum(),
                            traded=trade[pick].sum(),
                            wrong_side=(target[pick] & ~ok[pick]).sum(),
                            rate=ok[pick].mean(),
                            low=lo,
                            high=hi,
                            expected=score[pick].mean(),
                            one_second=(lead[hits] >= 64).sum(),
                            median_s=np.median(lead[hits]) / 64 if len(hits) else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.calls == out.correct + out.no_kill + out.traded + out.wrong_side).all()
    out.to_csv(OUT / "gapconalert.csv", index=False)
    print(out.query("model=='net_angles' and level==0.5").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
