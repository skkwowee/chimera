"""Compare the race and individual models on identical candidate sets.
Only one name per alert. Decompose errors including competing casualties."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitetakeaim16 import FILE as AIM
from crocoitetakenet16 import FILE as PLAY
from crocoitetakenet16 import events
from crocoitetakerace16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(AIM) as h, np.load(PLAY) as b:
        q, s, ix, r, w, live, y, anchor = [f[k] for k in ("q", "s", "ix", "r", "w", "live", "y", "anchor")]
        v, p, slot, time, labels = [b[k][ix] for k in ("v", "p", "w", "time", "y")]
        target = y[r, w, 0].astype(float)
        np.testing.assert_array_equal(q[r], b["q"][ix])
        np.testing.assert_array_equal(s[r], b["s"][ix])
        np.testing.assert_array_equal(target, np.where(anchor, labels[:, 15], labels[:, 18]))
        ids, rr = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            rr[r],
            dict(all=r >= 0, original=anchor, relief=~anchor, multiple=~anchor & (live.sum(1)[r] >= 3)),
        )
        group = units(dict(r=ids), rr, dict(all=s >= 0, multiple=live.sum(1) >= 3))
        death = events(z)
        ss = s[r]
        end = np.minimum(64, np.minimum(z["remaining"][ss], z["plant"][ss] - z["t"][ss] - 1))

        def loss(k):
            return death("dead", 32, end, (100 * z["r"][ss].astype(np.int64) + k) * 10**7 + z["t"][ss]) > 0

        casualty = loss(slot) | loss(v) | loss(p)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key][r, w].astype(float)
                for key in f.files
                if key.startswith(split + "_")
            }
            for k, file, mode in (("point", b, "full"), ("field", h, "edge"), ("response", h, "full")):
                pred = file[split + "_" + mode][ix]
                bank[k] = np.where(anchor, pred[:, 15], pred[:, 18])
            score(
                rows,
                d,
                plan,
                split,
                "candidate",
                {k: ((a - target) ** 2)[:, None] for k, a in bank.items()},
                ["brier"],
                "edge",
            )

            def pack(a):
                slots = np.zeros(live.shape)
                slots[r, w] = a
                return slots

            costs = {}
            for mode, a in bank.items():
                chosen = pack(a).argmax(1)
                best = chosen[r] == w
                assert best.sum() == len(q)
                costs[mode] = np.c_[
                    pack((a - target) ** 2).sum(1),
                    1 - pack(target * best).sum(1),
                    ((pack(a * ~anchor).sum(1).clip(0, 1) - pack(target * ~anchor).sum(1)) ** 2),
                ]
                for scope, mask in dict(relief=~anchor, original=anchor, winner=best).items():
                    for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                        j = first(z, ss, 32, slot, a, mask, cut)
                        if not len(j):
                            continue
                        hit = j[target[j] > 0]
                        miss = j[target[j] == 0]
                        other = miss[time[miss] < 999]
                        blank = miss[time[miss] == 999]
                        rows.append(
                            dict(
                                panel="first",
                                scope=scope,
                                split=split,
                                design=mode,
                                cut=cut,
                                n=len(j),
                                possible=len(np.unique(rr[r[mask]])),
                                forecast=a[j].mean(),
                                hits=len(hit),
                                lead=np.median(time[hit] - 32) if len(hit) else np.nan,
                                also_open=len(other),
                                no_line=len(blank),
                                death=casualty[blank].sum(),
                                dealt=labels[hit, 16].sum(),
                                received=labels[hit, 17].sum(),
                                trades=labels[hit, 13].sum(),
                                own=labels[hit, 3].sum(),
                                opponent=labels[hit, 4].sum(),
                            )
                        )
                        if split == "strict" and scope == "relief" and mode == "edge" and cut == 0.3:
                            for subset in (hit[labels[hit, 16] > 0], hit[labels[hit, 17] > 0], other, blank):
                                for i in subset[:2]:
                                    print(
                                        d.iloc[z["r"][ss[i]]][["demo", "round"]].tolist(),
                                        z["t"][ss[i]] + 32,
                                        slot[i],
                                        v[i],
                                        p[i],
                                        a[i],
                                        time[i],
                                        labels[i].astype(int),
                                    )
            score(rows, d, group, split, "decision", costs, ["sum", "top_error", "any_relief"], "edge")
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakepick.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
