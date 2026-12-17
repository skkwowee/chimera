"""After a switch D to E, compare D dealing damage with E taking damage.
Both rankings and coverage use the roster live at the forecast. Omit tied
strongest angles. Same-tick damage ties and neither event remain separate.
"""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    assert not (live & (h[:n, -2, :, 5] <= 0)).any()
    ids = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)

    def ranking(t):
        _, aim = angles(h[:n, t])
        aim = np.where(valid, aim, 0)
        best = aim.max(2)
        unique = (aim == best[:, :, None]).sum(2) == 1
        return aim, aim.argmax(2), (best > 0.1) & unique

    before, old, x = ranking(-2)
    after, new, y = ranking(-1)
    r, a = np.where(x & y & (old != new))
    left = old[r, a]
    right = new[r, a]
    assert (valid[r, a, left] & valid[r, a, right]).all()
    allies = live[r] & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    keep = ((after[r, :, left] > 0.1) & allies).any(1)
    prior = ((before[r, :, right] > 0.1) & allies).any(1)
    with np.load(OUT / "outcomes-local.npz") as data:
        damage = data["damage"][:n]
    tick = np.where(valid & (damage > 0) & (damage <= 64), damage, 999)
    outgoing = tick[r, left, :].min(1)
    incoming = tick[r, :, right].min(1)
    rows = []
    for cohort, eligible in (("all", np.ones(len(r), bool)), ("teammate", allies.any(1))):
        for current, c in (("any", eligible), ("yes", eligible & keep), ("no", eligible & ~keep)):
            for previous, mask in (("any", c), ("yes", c & prior), ("no", c & ~prior)):
                u, v = outgoing[mask], incoming[mask]
                outcomes = [u < v, v < u, (u == v) & (u <= 64), (u == v) & (u == 999)]
                assert np.all(np.sum(outcomes, axis=0) == 1) and len(u)
                rows.append(
                    dict(
                        cohort=cohort,
                        D_covered=current,
                        E_precovered=previous,
                        switches=len(u),
                        windows=np.unique(r[mask]).size,
                        series=dev.series.iloc[r[mask]].nunique(),
                        D_first=(u < v).sum(),
                        E_first=(v < u).sum(),
                        ties=outcomes[2].sum(),
                        neither=outcomes[3].sum(),
                        D_rate=(u < v).mean(),
                        E_rate=(v < u).mean(),
                        D_hit=(u <= 64).sum(),
                        E_hit=(v <= 64).sum(),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    t.to_csv(OUT / "coverclock.csv", index=False)


if __name__ == "__main__":
    main()
