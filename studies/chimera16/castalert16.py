"""Held-out development HE callouts. Choose one owner and opponent per window.

Thresholds can be evaluated at the cutoff. Equal-volume rankings across
windows are retrospective benchmarks only. Lead filter uses remaining nominal
104-tick lifetime, not observed impact. Ties at first damage count as correct
for each named pair and also get fractional scores. No calls depend on outcomes.
"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    n = len(d)
    age = np.load(OUT / "flight-local.npy", mmap_mode="r")[:n, I, 0]
    labels = np.load(OUT / "blastlabels-local.npy", mmap_mode="r")[:n, I, J]
    lag = labels[:, :, 2]
    assert ((lag >= 0) & (lag <= 128)).all()
    first = np.where(lag > 0, lag, 999).min(1)
    ties = (lag == first[:, None]).sum(1)
    assert (ties > 0).sum() == 346
    rows = []
    ix = np.arange(n)
    for split in ("teams", "maps"):
        data = np.load(OUT / f"flightrace-{split}-local.npz")
        for lead in (0, 32, 64):
            live = (age > 0) & (105 - age >= lead)
            eligible = live.any(1)
            pred = {}
            for key in ("full", "time", "now", "bounce"):
                p = data[key]
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                score = np.where(live, p[:, :50], -1)
                winner = score.argmax(1)
                pred[key] = (winner, score[ix, winner])
            for rule in ("p50", "p70", "top50", "top100"):
                for mode in ("own", "same_windows"):
                    for key, (pair, prob) in pred.items():
                        if mode == "same_windows" and key == "full":
                            continue
                        rank = prob if mode == "own" else pred["full"][1]
                        if rule.startswith("p"):
                            use = np.flatnonzero(eligible & (rank >= int(rule[1:]) / 100))
                        else:
                            use = np.argsort(-rank, kind="stable")[: int(rule[3:])]
                            assert eligible[use].all()
                        r = use
                        e = pair[r]
                        assert live[r, e].all()
                        dt = lag[r, e]
                        correct = dt == first[r]
                        sec = dt[correct] / 64
                        total = len(r)
                        f = d.iloc[r]
                        rows.append(
                            dict(
                                split=split,
                                min_nominal_ticks=lead,
                                rule=rule,
                                selection=mode,
                                model=key,
                                eligible=eligible.sum(),
                                calls=total,
                                series=f.series.nunique(),
                                rounds=len(f.drop_duplicates(["series", "demo", "round"])),
                                hits=correct.sum(),
                                first_tied=(correct & (ties[r] > 1)).sum(),
                                any_hit=(dt > 0).sum(),
                                precision=correct.mean() if total else np.nan,
                                fractional=(correct / ties[r].clip(min=1)).mean() if total else np.nan,
                                mean_probability=prob[r].mean() if total else np.nan,
                                median_seconds=np.median(sec) if len(sec) else np.nan,
                                hits_500ms=(sec >= 0.5).sum(),
                                hits_1s=(sec >= 1).sum(),
                                mean_hp=labels[r, e, 0].mean() if total else np.nan,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "castalert.csv", index=False)


if __name__ == "__main__":
    main()
