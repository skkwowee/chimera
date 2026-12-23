"""First replay alerts from range-scaled physical aim models.
Highest probability wins ties on a tick. Assess all eligible rounds.
A later response does not establish the player saw the interaction.
"""

import numpy as np
import pandas as pd
from crocoiteordercompare16 import NAMES, development, endpoints, g, labels, local, m, order, read
from crocoitepathaim16 import FILE
from crocoitepathready16 import FILE as PLANE
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]

    bins, _, a, h = labels(z, bank)
    gold = np.eye(10)[order(a, h)]
    actual = endpoints(gold)
    rows = []
    with np.load(PLANE) as old:
        for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[key], old[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            pred = {"aim": bank[split + "_full"], "base": bank[split + "_base"], "ready": old[split + "_ready"]}
            for name in pred:
                for j in (3, 4, 5, 6, 7):
                    prob = endpoints(pred[name])[:, j]
                    for cut in (0.25, 0.5, 0.65, 0.75):
                        i = e.first_crossing(b, prob, cut)
                        if not len(i):
                            continue
                        hits = i[actual[i, j] > 0]
                        miss = i[actual[i, j] == 0]
                        first = np.minimum(a, h)
                        complete = first if j in (3, 4) else np.maximum(a, h)
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=name,
                                endpoint=NAMES[j],
                                cut=cut,
                                n=len(i),
                                eligible=len(np.unique(b["r"])),
                                hits=len(hits),
                                false=len(miss),
                                forecast=prob[i].mean(),
                                observed=actual[i, j].mean(),
                                first_s=np.median(first[hits]) / 64 if len(hits) else np.nan,
                                complete_s=np.median(complete[hits]) / 64 if len(hits) else np.nan,
                            )
                        )
                        if split == "strict" and name == "aim" and (j, cut) in [(4, 0.75), (5, 0.5)]:
                            for q in list(hits[:1]) + list(miss[:1]):
                                row = d.iloc[b["r"][q]]
                                print(
                                    NAMES[j],
                                    row.demo,
                                    row["round"],
                                    b["t"][q],
                                    slot(bank["player"][q]),
                                    slot(bank["helper"][q]),
                                    slot(bank["rival"][q]),
                                    prob[q],
                                    a[q],
                                    h[q],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
