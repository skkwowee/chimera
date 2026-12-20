"""First eligible directional alert per round. Thresholds fixed for this development pass.
An alert names the side favored by a change in the T minus CT damage score.
A change is not a probability. Score the corresponding side's forward probability.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def choose(rd, seconds, mask):
    eligible = np.flatnonzero(mask)
    order = eligible[np.argsort(seconds[eligible], kind="stable")]
    calls = order[np.unique(rd[order], return_index=True)[1]]
    assert len(calls) == len(np.unique(rd[mask]))
    return calls


def line(team):
    return f"The {team} may land the next hit."


def main():
    dev = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        d = dev.iloc[r].reset_index(drop=True)
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        seconds = d.seconds.to_numpy()
        total = np.unique(rd).size
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        tick = np.where((gun > 0) & (gun <= 192), gun, 193).reshape(len(r), 2, -1).min(2)
        outcome = tick < tick[:, ::-1]
        p = z["forward"]
        state = z["state"]
        delta = p - state
        shift = delta[:, 0] - delta[:, 1]
        favored = (shift < 0).astype(int)
        idx = np.arange(len(r))
        for threshold in (0.10, 0.15, 0.20):
            select = abs(shift) >= threshold
            calls = choose(rd, seconds, select)
            for policy, a, score, side in [
                ("change", calls, p, favored),
                ("state_same", calls, state, state.argmax(1)),
                ("forward_same", calls, p, p.argmax(1)),
                ("reverse_same", calls, z["reverse"], z["reverse"].argmax(1)),
                ("agree", choose(rd, seconds, select & (p.argmax(1) == favored)), p, favored),
                ("confident", choose(rd, seconds, select & (p[idx, favored] >= 0.5)), p, favored),
                ("state_half", choose(rd, seconds, state.max(1) >= 0.5), state, state.argmax(1)),
                ("forward_half", choose(rd, seconds, p.max(1) >= 0.5), p, p.argmax(1)),
            ]:
                if not len(a):
                    continue
                pick = side[a]
                correct = outcome[a, pick]
                baseline = outcome[a, state[a].argmax(1)]
                delay = tick[a, pick][correct] / 64
                prob = score[a, pick]
                by = (
                    pd.DataFrame(dict(hit=correct.astype(float), delta=correct.astype(float) - baseline, n=1))
                    .groupby(d.series.to_numpy()[a])
                    .sum()
                )
                sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                lo, hi = np.quantile(sums[:, 1] / sums[:, 2], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        threshold=threshold,
                        policy=policy,
                        eligible=total,
                        calls=len(a),
                        coverage=len(a) / total,
                        series=len(by),
                        hits=correct.sum(),
                        false_alarms=(~correct).sum(),
                        opposite=outcome[a, 1 - pick].sum(),
                        rate=correct.mean(),
                        forecast=prob.mean(),
                        brier=np.mean((prob - correct) ** 2),
                        lead=np.median(delay),
                        half=(delay >= 0.5).sum(),
                        one=(delay >= 1).sum(),
                        gain=correct.mean() - baseline.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
                if split == "maps" and threshold == 0.15 and policy == "change":
                    for k in sorted(a)[:3]:
                        s = side[k]
                        print(seconds[k], line(["Ts", "CTs"][s]), shift[k], p[k], state[k], tick[k])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcall.csv", index=False)
    print(out.query("threshold==.15").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
