"""Sugilite. Timing and site of a later plant, preplant clocks only.

Three-class summed Brier including no plant. Win uses T side and
integrates over all three next outcomes. Primary first decision.
No plant labels are available to the forecasts. Development only.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks, stats
from iolitenet16 import data
from sugiliteplant16 import OUT, SPLIT, TEST, add, locations, path


def read(u, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["u"], u)
        return f["pred"].astype(float)


def main():
    z = add(data())
    u, _, label, y = locations(z)
    obs = np.eye(3)[label]
    frame = z["frame"].iloc[u]

    def loss(q):
        return dict(
            site=((q[:, :3] - obs) ** 2).sum(1),
            alternative=(q[:, 1] - obs[:, 1]) ** 2,
            plant=(q[:, 2] - obs[:, 2]) ** 2,
            win=(q[:, 3:6].sum(1) - y) ** 2,
        )

    use = dict(all=np.ones(len(u), bool), first=masks(z)["first"][u])
    rows = []
    for s in SPLIT:
        q = read(u, s, "choice")
        score = loss(q)
        tests = dict(head=dict(win=(q[:, 6] - y) ** 2))
        for k in ("freeze", "shift") + (TEST if s == "strict" else ()):
            a = read(u, s, k)
            tests[k] = loss(a) if k != "direct" else dict(win=(a[:, 6] - y) ** 2)
        for k, ref in tests.items():
            for tag, mask in use.items():
                for key, v in ref.items():
                    a, b = score[key][mask], v[mask]
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            task=key,
                            ref=k,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            gain=(b - a).mean(),
                            **stats(frame[mask], b - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sugiliteplan.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='site' and ref=='freeze'").to_string(index=False))


if __name__ == "__main__":
    main()
