"""Andradite. Does predicting the kill or predicting contact work better?

At each injury, sum squared error over the 50 directed pairs and the
two fatal first-hit intervals. Compare Kill with Hit and Direct. Also
measure a fatal first hit at either time followed by a teammate trade.
Simple assumes first-hit conversion among all kills transfers unchanged
to traded kills. Clip constrains the returned mass to the mass of the
opening. Conditional diagnostics divide by the predicted kill or hit
probability and score only on observed kills or hits, respectively,
using that pair regardless of time. Score per-clock sums across the
entire panel, including zeros for clocks without an applicable pair.
Development only, resample series with the probabilities held fixed.
"""

import numpy as np
import pandas as pd
from andraditefirst16 import OUT, TEST, labels, path
from prehnitescore16 import SPLIT, boot, data, scopes


def panel(z, s, k):
    with np.load(path(s, k)) as f:
        p = dict(f)
    np.testing.assert_array_equal(p["e"], z["t"]["e"])
    return p


def score(z, l, p, key):
    dt, killed, fatal, y = l
    pred = p[key].astype(float)
    v = pred.sum(2)
    diff = pred - y
    out = dict(
        interval=(diff**2).sum((1, 2)),
        any=((v - fatal) ** 2).sum(1),
        early=(diff[:, :, 0] ** 2).sum(1),
        late=(diff[:, :, 1] ** 2).sum(1),
        person=(diff.reshape(len(y), 10, 5, 2).sum((2, 3)) ** 2).sum(1),
    )
    if key == "kill":
        obs = z["labels"]["returned"] & fatal
        trade = p["trade"].astype(float)
        clipped = np.minimum(trade, v)
        both = trade - v
        out.update(
            trade=((trade - obs) ** 2).sum(1),
            excess=both.clip(0).sum(1),
            given_kill=(((v / p["gun"].clip(1.0e-12) - fatal) ** 2) * killed).sum(1),
        )
        other = dict(trade=((p["simple"] - obs) ** 2).sum(1))
        cap = dict(trade=((clipped - obs) ** 2).sum(1))
        q = p["hit"].sum(2) / p["damage"].clip(1.0e-12)
        out.update(given_hit=(((q - fatal) ** 2) * (dt <= 128)).sum(1))
        return out, other, cap
    return out


def main():
    z = data()
    l = labels(z["t"])
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        p = panel(z, s, "joint")
        primary, other, cap = score(z, l, p, "kill")
        against = dict(hit=score(z, l, p, "hit"), direct=score(z, l, p, "direct"), simple=other, clip=cap)
        if s == "strict":
            for k in TEST:
                a = panel(z, s, k)
                against[k] = score(z, l, a, "kill")[0]
        for name, ref in against.items():
            for task, v in ref.items():
                for tag, i in masks.items():
                    u, w = primary[task][i], v[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            ref=name,
                            task=task,
                            n=len(i),
                            score=u.mean(),
                            base=w.mean(),
                            **stats[tag](w - u),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "andraditepair.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='hit' and task=='interval'").to_string(index=False))


if __name__ == "__main__":
    main()
