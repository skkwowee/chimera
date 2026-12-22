"""Axinite. Does sharing change which live helper gets the call?

Forecast one helper on each wound with at least two candidates.
Score surviving trade or any return damage. Compare with using only
the personal reports through the pause in the location estimate. Later
personal sector and teammate features are retained across models.
Also report a single earliest opportunity per round with ties by row.
All opportunities count, including no successful candidates. Report
changed choices and paired success differences over whole series.
"""

import numpy as np
import pandas as pd
from axinitescore16 import OUT, SPLITS, load, read, tasks, truth
from history16 import development
from rotateroute16 import bootstrap


def main():
    z = load()
    d = development()[0]
    ally = z["live"] & (np.arange(5) != z["v"][:, None] % 5)
    target = tasks(truth(z))
    rows = []
    for s in SPLITS:
        bank = {k: read(z, s, k)[0] for k in ("buffer", "instant", "personal", "late")}
        for label, m in dict(
            quiet=z["quiet"], exact=ally & z["exact"][:, None], broad=ally & ~z["exact"][:, None]
        ).items():
            valid = np.flatnonzero(m.sum(1) > 1)
            order = np.lexsort((valid, z["tick"][valid], z["r"][valid]))
            a = valid[order]
            early = a[np.r_[True, np.diff(z["r"][a]) != 0]]
            for unit, idx in [("all", valid), ("first", early)]:
                stat = bootstrap(d, z["r"][idx])
                for task in ("hit", "safe", "trade"):
                    choices = {k: np.where(m[idx], p[task][idx], -1).argmax(1) for k, p in bank.items()}
                    for model, ref in [
                        ("buffer", "personal"),
                        ("buffer", "late"),
                        ("instant", "personal"),
                        ("instant", "buffer"),
                    ]:
                        i, j = choices[model], choices[ref]
                        new = target[task][idx, i]
                        old = target[task][idx, j]
                        diff = new - old
                        lag = z["finish" if task == "trade" else "hit"][idx, i] - np.where(z["exact"][idx], 38, 32)
                        assert (lag[new > 0] > 0).all()
                        rows.append(
                            dict(
                                split=s,
                                scope=label,
                                unit=unit,
                                task=task,
                                model=model,
                                ref=ref,
                                n=len(i),
                                hits=new.sum(),
                                base=old.sum(),
                                changed=(i != j).sum(),
                                better=(diff > 0).sum(),
                                worse=(diff < 0).sum(),
                                half=((new > 0) & (lag >= 32)).sum(),
                                second=((new > 0) & (lag >= 64)).sum(),
                                won=(new * z["win"][idx]).sum(),
                                expected=bank[model][task][idx, i].sum(),
                                **stat(diff),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axiniterank.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and model=='buffer' and ref=='personal' and task=='trade'").to_string(index=False))


if __name__ == "__main__":
    main()
