"""Check one-to-two-second camera choices from timed pair probabilities.

Development. Forecasts see only the opening tick and prior history.
Keep identical clocks to the previous spectator browser, then let
each method choose its first alert in each round at fixed thresholds
and matched offline budgets. Score early follow-ups as misses.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcornerfit16 import aggregate
from gaplatecam16 import budget
from gapreplytiming16 import timeline
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    t = timeline(h)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    records = []
    for split in ("maps", "teams", "extra"):
        with np.load(OUT / f"gapracetime-{split}-local.npz") as z:
            idx, e, a = z["r"], z["e"], z["a"]
            pred = {
                k: aggregate(idx, e, a, z[k][:, 2], 10)[:, 1:]
                for k in ["role", "walls", "cues", "hazard", "anchored", "clock", "reverse", "peer"]
            }
        with np.load(OUT / f"gaplatecam-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            pred.update(forward=z["forward"], shrink=z["shrink"])
        clock = d.seconds.to_numpy()[idx] + t["first_tick"][idx] / 64
        rd = rounds[idx]
        actor = t["second_killer"][idx]
        lag = t["second_tick"][idx] - t["first_tick"][idx]
        late = lag >= 64
        early = (lag > 0) & ~late
        np.testing.assert_array_equal(actor >= 0, late | early)
        groups = pd.factorize(d.series.iloc[idx])[0]
        m = groups.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        matched = budget(rd, clock, pred["forward"].max(1), 100)
        for key, p in pred.items():
            pick = p.argmax(1)
            score = p.max(1)
            success = (pick == actor) & late
            bins = np.minimum(19, (score * 20).astype(int))
            err = abs(np.bincount(bins, score - success)).sum() / len(idx)
            for name, sel in dict(
                browser=matched,
                best100=budget(rd, clock, score, 100),
                best200=budget(rd, clock, score, 200),
                first10=choose(rd, clock, score >= 0.10),
                first15=choose(rd, clock, score >= 0.15),
                first20=choose(rd, clock, score >= 0.20),
            ).items():
                if len(sel) == 0:
                    continue
                hit = sel[success[sel]]
                after = t["gun_tick"][idx[hit]] - t["first_tick"][idx[hit]]
                numer = boot @ np.bincount(groups[hit], minlength=m)
                den = boot @ np.bincount(groups[sel], minlength=m)
                lo, hi = np.quantile(numer[den > 0] / den[den > 0], [0.025, 0.975])
                counts = [len(hit), late[sel].sum() - len(hit), early[sel].sum(), (actor[sel] < 0).sum()]
                assert sum(counts) == len(sel)
                records.append(
                    dict(
                        split=split,
                        model=key,
                        scope=name,
                        n=len(sel),
                        hits=len(hit),
                        wrong=counts[1],
                        early=counts[2],
                        none=counts[3],
                        forecast=score[sel].mean(),
                        precision=success[sel].mean(),
                        low=lo,
                        high=hi,
                        coverage=len(hit) / late.sum(),
                        lead_s=np.median(lag[hit]) / 64 if len(hit) else None,
                        damage_late=(after >= 64).sum(),
                        all_ece=err,
                    )
                )
        np.savez_compressed(OUT / f"gapracecam-{split}-local.npz", r=idx, **pred)
    out = pd.DataFrame(records)
    out.to_csv(OUT / "gapracecam.csv", index=False)
    print(out.query("split=='maps' and scope=='best100'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
