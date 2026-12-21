"""Sensitivity of preplant forecasts to phase, time and unavailable carriers.

Evaluate on all active preplant clocks, giving each equal weight, then
give each round one vote. Also isolate the earliest eligible death, a
full 5v4 and clocks with no two-region history. First threshold crossing
per round is prospective. Outcomes do not determine alert eligibility.
Development only. Series bootstrap keeps predictions and cutoffs fixed.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapmarch16 import design, labels
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    t = timeline(h)
    r, _, info = design(d, t)
    n = len(load_forecasts()[0])
    delay, y = labels(d, r, t)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    with np.load(OUT / "gapsitegrid-local.npz") as grid:
        a = np.searchsorted(grid["r"], r)
        np.testing.assert_array_equal(grid["r"][a], r)
        unsupported = grid["source"][a] == 0
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        rd = rounds[use]
        clock = info["clock"][use]
        g = pd.factorize(d.series.iloc[idx])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        first = np.zeros(len(idx), bool)
        first[choose(rd, clock, np.ones(len(idx), bool))] = True
        known = info["known"][use]
        outside = known & ~info["zone"][use]
        scopes = dict(
            all=np.ones(len(idx)),
            rounds=1 / np.bincount(rd)[rd],
            first=first,
            five_four=info["first"][use],
            held=known,
            unheld=~known,
            outside=outside,
            unsupported=unsupported[use],
            no_history=unsupported[use] & known,
            clock90=clock >= 90,
        )
        with np.load(OUT / f"gapmarchvalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            scores = {k: z[k] for k in z.files if k.startswith(("win_", "plant_"))}
        with np.load(OUT / f"gapmarch-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            for k in ("earlier", "move", "straight", "opposite", "wrong", "status"):
                scores["plant_" + k] = z[k][:, 0]
        for metric, label, ref, variants in [
            ("plant", delay[use] <= 20, "roster", ["route_next", "route", "move", "team", "status"]),
            ("plant", delay[use] <= 20, "route", ["route_next", "earlier", "straight", "opposite", "wrong"]),
            (
                "plant",
                delay[use] <= 20,
                "route_next",
                ["control_same", "control_neutral", "control_motion", "control_walls"],
            ),
            ("win", y[use], "previous", ["pressure_next", "pressure_joint", "route_joint", "route_next", "team"]),
            ("win", y[use], "route", ["route_next", "route_joint", "pressure_joint"]),
        ]:
            for scope, mask in scopes.items():
                den = w @ np.bincount(g, mask, minlength=m)
                baseline = scores[metric + "_" + ref]
                for key in variants:
                    p = scores[metric + "_" + key]
                    loss = (label - p) ** 2
                    net = mask * ((label - baseline) ** 2 - loss)
                    change = np.bincount(g, net, minlength=m)
                    lo, hi = np.quantile((w @ change)[den > 0] / den[den > 0], [0.025, 0.975])
                    bins = np.minimum(9, (p * 10).astype(int))
                    ece = np.abs(np.bincount(bins, (p - label) * mask)).sum() / mask.sum()
                    rows.append(
                        dict(
                            split=split,
                            metric=metric,
                            model=key,
                            scope=scope,
                            ref=ref,
                            n=(mask > 0).sum(),
                            weight=mask.sum(),
                            brier=np.average(loss, weights=mask),
                            gain=net.sum() / mask.sum(),
                            low=lo,
                            high=hi,
                            improved=(change > 0).sum(),
                            ece=ece,
                            forecast=np.average(p, weights=mask),
                            rate=np.average(label, weights=mask),
                        )
                    )
        for key in ("roster", "route", "route_next", "control_neutral"):
            p = scores["plant_" + key]
            for scope, eligible in dict(all=clock > 0, outside=outside, unheld=~known).items():
                for cutoff in (0.4, 0.6, 0.75):
                    calls = choose(rd, clock, eligible & (p >= cutoff))
                    if not len(calls):
                        continue
                    hit = calls[delay[use][calls] <= 20]
                    events = len(np.unique(rd[eligible & (delay[use] <= 20)]))
                    rows.append(
                        dict(
                            split=split,
                            metric="alert",
                            model=key,
                            scope=scope,
                            n=len(calls),
                            cutoff=cutoff,
                            forecast=p[calls].mean(),
                            rate=len(hit) / len(calls),
                            hits=len(hit),
                            miss=len(calls) - len(hit),
                            eligible_rounds=events,
                            coverage=len(hit) / events,
                            timely=(delay[use][hit] >= 5).sum(),
                            lead_s=np.median(delay[use][hit]) if len(hit) else None,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapmarchcheck.csv", index=False)
    f = out.query("model=='route_next' and metric=='plant' and ref=='roster' and split=='maps'")
    print(f.round(5).iloc[:, :15].to_string(index=False))


if __name__ == "__main__":
    main()
