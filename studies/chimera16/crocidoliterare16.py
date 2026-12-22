"""Crocidolite. Are switch and reply forecasts beating base rates?

Compare to the held probability of death for this recipient
times the fraction of training gun deaths with a switch or fallen
finisher. Use the same lethal pair predictions for pair controls.
Zero never predicts the rare branch. No test-time conditioning
on an observed death. All arms use the Stage mortality estimate
except independent fits. Development only.
"""

import numpy as np
import pandas as pd
from akaganeiteprice16 import choose_rows, groups
from crocidolitescore16 import FILE, OUT, assess_one, development, pack, read, selected, targets, terms


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    select = choose_rows(z)
    truth = terms(pack(targets(z)[0]))
    m = z["dt"] == 16
    fr = frame.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        q = selected(FILE, z, s, m, ["stage", "flat", "independent"])
        models = {k: terms(v) for k, v in q.items()}
        for event, pair in (("switch", "switch_pair"), ("fallen", "fall_pair")):
            pool = np.full(len(m), np.nan)
            for tr, te in zip(*cv, strict=True):
                assert not (tr & te).any()
                pool[te] = truth[event][select & tr].sum() / truth["death"][select & tr].sum()
            assert np.isfinite(pool).all()
            for task, base in ((event, "death"), (pair, "killer")):
                b = truth[task][m]
                pred = {k: v[task] for k, v in models.items()}
                ref = models["stage"][base]
                pred.update(zero=np.zeros_like(b), pool=ref * pool[m].reshape(len(b), *([1] * (b.ndim - 1))))
                assess_one(rows, here, fr, s, np.ones(len(b), bool), "all", task, b, pred, "stage")
                if task == event:
                    print(s, task, b.sum(), pred["stage"].sum(), pred["pool"].sum(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocidoliterare.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
