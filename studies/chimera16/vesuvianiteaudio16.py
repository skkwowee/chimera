"""Vesuvianite. Does the close gun sector add to map probes?

Primary strict comparison of damage by all live players versus
no extra reports. Refit the same model with counts alone and
additional directional controls. Evaluate all live players, those
eligible for a near report, and the subset also silent with no
current estimated opponent view. No selection on subsequent play.
A separate model without the new input dimensions is a sensitivity
check. Predictions and intervals are from spectator development.
"""

import numpy as np
import pandas as pd
from axiniteprice16 import OUT, actors, bootstrap, common, data, development, interactions, prices, read
from tourmaliniteprice16 import joint
from vesuvianiteear16 import BANK, MAIN, SPLITS, TEST, path
from vesuvianitewalk16 import path as old


def main():
    z = data()
    with np.load(BANK) as f:
        late = f["age"] == 32
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(z[k], f[k][late])
        present = f["near"][late, :, 1].any((2, 3))
    quiet = ~z["32_ten_events"][:, :, 0].any(2) & ~z["edge"][..., 13].any(2)
    d = development()[0]
    groups = dict(all=z["ten_live"], near=present, quiet=quiet & present)
    stat = {k: bootstrap(d, z["r"][np.where(m)[0]]) for k, m in groups.items()}
    whole = bootstrap(d, z["r"])
    rows = []
    for s in SPLITS:
        _, price = prices(z, s, common(z))
        bank = {}
        for k in MAIN + ("prior",) + (TEST if s == "strict" else ()):
            p = read(z, old(s, "fresh") if k == "prior" else path(s, k))
            rate = price(joint(z, p)[0])
            a = actors(p[:, :, :352])
            pair = interactions(z, p)
            error = (pair[..., 1] - z["edge_y"][..., 1]) ** 2 * z["valid"]
            pred = dict(pair=error.sum(2) / z["valid"].sum(2).clip(1), win=(rate - z["win"]) ** 2)
            for j, name in ((3, "shot"), (6, "damage"), (8, "safe"), (10, "trade"), (2, "death")):
                pred[name] = (a[..., j] - z["ten_y"][..., j]) ** 2
            bank[k] = pred
        main = bank.pop("nearby")
        for k, ref in bank.items():
            for task, loss in main.items():
                for label, mask in groups.items():
                    if task == "win" and label != "all":
                        continue
                    sel = mask if task != "win" else slice(None)
                    a, b = loss[sel], ref[task][sel]
                    compare = stat[label] if task != "win" else whole
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            task=task,
                            ref=k,
                            n=len(a),
                            base=b.mean(),
                            score=a.mean(),
                            **compare(b - a),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "vesuvianiteaudio.csv", index=False, float_format="%.10f")
    print(out.query("ref=='empty' and scope=='all' and task=='damage'").to_string(index=False))


if __name__ == "__main__":
    main()
