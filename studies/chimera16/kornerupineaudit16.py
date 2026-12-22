"""Kornerupine. Who benefits from estimating the path to a plant?

After seeing only T support calls at 65%, disaggregate the ten-player
score by current side and C4 at the trigger half a second earlier.
Contribution sums squared errors over slots within a role, using all
first preplant reads as denominator. Compare the direct head and a
live within-role cycle that preserves holder, team and summed forecast.
Unmatched players stay in place. Exploratory development only.
"""

import numpy as np
import pandas as pd
from kornerupinescore16 import OUT, SPLIT, TASK, read, rotate, setup, stats


def main():
    z, b, u, fr, use = setup()
    first = use["first"]
    row = np.arange(len(u))[:, None]
    alive = b["at_read"]
    holder = z["items"][u, :, 0][row, z["order"][u]].astype(bool) & alive
    assert not holder[:, 5:].any()
    roles = dict(carrier=holder, ally=alive & ~holder & (np.arange(10) < 5), ct=alive & (np.arange(10) >= 5))
    assert np.array_equal(sum(roles.values()), alive)
    rows = []
    for s in SPLIT:
        q = read(u, s, "role")[:, 7:].reshape(-1, 2, 10, 7)
        p, d = q[:, 0], q[:, 1]
        for key, mask in roles.items():
            alt = np.where(mask, rotate(mask), np.arange(10))
            cycled = p[row, alt]
            np.testing.assert_allclose(cycled.sum(1), p.sum(1))
            for k, r in [("head", d), ("cycle", cycled)]:

                def err(x, mask=mask):
                    return (((x - b["roles"]) ** 2) * mask[..., None]).sum(1)[first]

                a, c = err(p), err(r)
                for i, name in enumerate(TASK):
                    diff = c[:, i] - a[:, i]
                    rows.append(
                        dict(
                            split=s,
                            role=key,
                            task=name,
                            ref=k,
                            n=len(diff),
                            players=mask[first].sum(),
                            events=(mask & b["roles"][:, :, i])[first].sum(),
                            score=a[:, i].mean(),
                            base=c[:, i].mean(),
                            gain=diff.mean(),
                            **stats(fr[first], diff),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kornerupineaudit.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='support' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
