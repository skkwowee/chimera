"""Spaced development calls. Nominal lead from injury to first damage.

A correct named helper must win the helper race against incoming damage.
The injured victim must hit their shooter before being hit again for
return_first_aim. Each threshold uses all calls, including wrong names
and correct but late outcomes. Gate probabilities are event-level.
No allowance for computation, delivery, perception or reaction latency.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    z = np.load(OUT / "alltrain-local.npz")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"allspace-{split}-local.npz")
        ev, k, start, rev, keep = [p[key] for key in ("ev", "k", "start", "rev", "keep")]
        r = z["r"][ev]
        assert r.max() < len(d) and keep.sum() == 4434
        out = z["reply"][ev[rev], k]
        first = np.minimum.reduceat(out, start)
        response = first < np.minimum.reduceat(z["incoming"][ev[rev], k], start)
        assert response[keep].sum() == 176
        models = []
        for profile in ("allgate", "allgateextra"):
            gate = np.load(OUT / f"{profile}-{split}-local.npz")
            for key in ("ev", "keep"):
                np.testing.assert_array_equal(gate[key], p[key])
            best = gate["best"]
            np.testing.assert_array_equal(rev[best], np.arange(len(ev)))
            correct = response & (out[best] == first)
            check = pd.read_csv(OUT / f"{profile}.csv")
            for key in ("cal", "event", "history"):
                for level in (0.2, 0.4):
                    calls = keep & (gate[key] >= level)
                    target = check[(check.split == split) & (check.model == key) & (check.level == level)]
                    if calls.any():
                        ref = target.iloc[0]
                        assert (calls.sum(), correct[calls].sum()) == (ref.calls, ref.named)
                models.append((profile, key, keep, gate[key], response, correct, first))
        q = np.load(OUT / f"allcompete-{split}-local.npz")
        for key in ("ev", "keep"):
            np.testing.assert_array_equal(q[key], p[key])
        j = z["j"][ev]
        back = z["reply"][ev, j]
        y = back < z["incoming"][ev, j]
        alive = keep & (np.load(OUT / "allseverity-local.npy")[ev, 0] > 0)
        assert alive.sum() == 3211 and y[alive].sum() == 736
        models.append(("allcompete", "return_first_aim", alive, q["return_first_aim"], y, y, back))
        models.append(("allcompete", "ally_aim", keep, q["ally_aim"], response, response, first))
        for profile, key, eligible, prob, truth, good, lag in models:
            for level in (0.2, 0.4):
                use = eligible & (prob >= level)
                if not use.any():
                    continue
                for ms in (200, 300):
                    ticks = int(np.ceil(ms * 64 / 1000))
                    ontime = use & good & (lag >= ticks)
                    late = use & good & (lag < ticks)
                    wrong = use & ~good
                    assert (ontime | late | wrong).sum() == use.sum()
                    rows.append(
                        dict(
                            split=split,
                            profile=profile,
                            model=key,
                            threshold=level,
                            ms=ms,
                            ticks=ticks,
                            eligible=eligible.sum(),
                            calls=use.sum(),
                            rounds=np.unique(r[use]).size,
                            series=d.series.iloc[r[use]].nunique(),
                            event_forecast=prob[use].mean(),
                            events=truth[use].sum(),
                            correct=good[use].sum(),
                            wrong=wrong.sum(),
                            late=late.sum(),
                            timely=ontime.sum(),
                            timely_per_call=ontime.sum() / use.sum(),
                            timely_events_available=(truth & eligible & (lag >= ticks)).sum(),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "alllead.csv", index=False)
    print(
        table.query("(profile=='allgateextra' and model=='cal') or (model=='return_first_aim' and threshold==.4)")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
