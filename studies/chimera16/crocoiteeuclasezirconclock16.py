"""Correct spectator lead times for gun damage before an angle sample."""

import numpy as np
import pandas as pd
from crocoiteeuclasetopazcue16 import FILE as CUE
from crocoiteeuclasezirconscore16 import ANGLE, FILE, NET, OUT, SPLITS, load, outcomes
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    y = outcomes(b)
    n = np.arange(len(r))
    with np.load(ANGLE) as a:
        actual = a["actual"].reshape(len(r), 50, 4)
    with np.load(CUE) as c:
        gates = dict(
            base=1, joint=c["joint"][..., 5].reshape(len(r), 50), fresh=1 - c["joint"][..., 2].reshape(len(r), 50)
        )
    rows = []
    with np.load(FILE) as a, np.load(NET) as f:
        for split in SPLITS:
            for name, src in dict(strong=f, blank=a, cover=a, same=a, different=a, step=a).items():
                risk = src[split + "_" + name + "_aux"].reshape(len(r), 50, 4)[:, :, :3].sum(2)
                for gate, v in gates.items():
                    p = risk * v
                    pred = p.max(1)
                    pick = p.argmax(1)
                    pair = actual[n, pick]
                    onset = np.where(pair.any(1), 8 * (1 + pair.argmax(1)), 129)
                    give = b["give"][n, pick // 5, pick % 5]
                    take = b["take"][n, pick // 5, pick % 5]
                    yes = y[n, pick, :3].any(1)
                    direct = b["y"][n, pick // 5, pick % 5]
                    contact = np.minimum(give, take)
                    lead = np.minimum(contact, onset)
                    assert np.all(lead[yes] <= 32)
                    for cut in (0.25, 0.5, 0.75):
                        ix = first(r, ticks, pred >= cut, pred)
                        if not len(ix):
                            continue
                        h = ix[yes[ix]]
                        before = h[(onset[h] <= 32) & (contact[h] < onset[h])]
                        clean = h[lead[h] >= 16]
                        rows.append(
                            dict(
                                split=split,
                                mode=name,
                                gate=gate,
                                cut=cut,
                                n=len(ix),
                                coverage=len(ix) / len(ids),
                                mean=pred[ix].mean(),
                                hits=len(h),
                                precision=len(h) / len(ix),
                                false=len(ix) - len(h),
                                prior_damage=len(before),
                                median_lead=np.median(lead[h]) / 64 if len(h) else np.nan,
                                buffered=len(clean),
                                buffered_precision=len(clean) / len(ix),
                                direct=direct[clean].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezirconclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
