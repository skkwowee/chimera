"""Separate when an exposure will occur from which pair is involved.
No order statistics over future landmarks for the chronological table."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import load, score
from crocoiteeuclasespinelrepair16 import ANGLE, FILE, OUT, SPLITS
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    tick = z["t"][s]
    n = np.arange(len(s))
    rows = []
    review = []
    with np.load(ANGLE) as f:
        y = f["delayed"].reshape(len(s), 50)
        future = f["actual"].reshape(len(s), 50, 4)
        sustain = f["sustain"].reshape(len(s), 50)
        lethal = f["latekill"].reshape(len(s), 50)
        eligible = f["eligible"].reshape(len(s), 50)
    known = units(dict(r=ids), r, dict(delayed=y.any(1), fatal=lethal.any(1)))
    with np.load(FILE) as a:
        for split in SPLITS:

            def get(k, split=split):
                return a[split + "_" + k + "_aux"].reshape(len(s), 50).astype(float)

            late = get("delayed")
            anyrisk = get("open")
            total = late.sum(1, keepdims=True)
            shared = total * anyrisk / anyrisk.sum(1, keepdims=True).clip(1e-12)
            bank = dict(
                late=late,
                share=shared,
                half=(late + shared) * 0.5,
                mild=(late * 3 + shared) * 0.25,
                product=np.sqrt(late * shared),
                excess=late * np.minimum(1, late / anyrisk.clip(1e-12)),
            )
            val = {}
            ranks = {}
            for name, q in bank.items():
                q = q.clip(0, 1)
                assert not q[~eligible].any()
                val[name] = np.c_[((q - y) ** 2).sum(1), -np.log(np.where(y, q, 1 - q).clip(1e-12)).sum(1)]
                pick = q.argmax(1)
                right = y[n, pick]
                ranks[name] = np.c_[~right, ~lethal[n, pick]].astype(float)
                risk = q.max(1)
                for cut in (0.05, 0.1, 0.15, 0.2):
                    ix = first(r, tick, risk >= cut, risk)
                    hit = ix[right[ix]]
                    if not len(hit):
                        continue
                    lead = (1 + future[hit, pick[hit]].argmax(1)) / 8
                    review.append(
                        dict(
                            split=split,
                            mode=name,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(ids),
                            mean=risk[ix].mean(),
                            hits=len(hit),
                            precision=len(hit) / len(ix),
                            false=len(ix) - len(hit),
                            early=future[ix, pick[ix], 0].sum(),
                            sustain=sustain[hit, pick[hit]].sum(),
                            lethal=lethal[hit, pick[hit]].sum(),
                            lead=np.median(lead),
                        )
                    )
            score(rows, d, {"all": plan["all"]}, split, "proxy", val, ["brier", "log"], "late")
            for j, name in enumerate(("delayed", "fatal")):
                score(
                    rows,
                    d,
                    {name: known[name]},
                    split,
                    "given",
                    {k: v[:, j : j + 1] for k, v in ranks.items()},
                    ["miss"],
                    "late",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespinelaction.csv", index=False, float_format="%.10f")
    pd.DataFrame(review).to_csv(OUT / "crocoiteeuclasespinelreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
