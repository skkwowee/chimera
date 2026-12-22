"""Arfvedsonite. Score each trajectory at the 250 ms reading.

Sum squared error over all ten players and the target classes
per reading. Evaluate both every opportunity and first per round.
Early hit requires both early fire and gun damage before the
deadline. They need not come from the same bullet. Split ties.
Fixed-prediction paired intervals at series level. Development only.
"""

import numpy as np
import pandas as pd
from arfvedsonitechain16 import FILE, MAIN, OUT, TEST, bank, development, local, read, records
from arfvedsonitelogit16 import FILE as FULL
from lepidocrocitescore16 import assess_one
from riebeckitetime16 import FILE as SAMPLE
from riebeckitetime16 import gun


def terms(q):
    fate = q.sum(2)
    p = fate[:, :, :15].reshape(len(q), 10, 5, 3)
    return dict(
        joint=q,
        timing=q.sum(3),
        fire=q[:, :, :2].sum((2, 3)),
        fate=fate,
        target=p.sum(3),
        finish=p[:, :, :, 1:].sum(3),
        safe=p[:, :, :, 1],
        fall=p[:, :, :, 2],
        early=q[:, :, :2, :15].reshape(len(q), 10, 2, 5, 3).sum((2, 4)),
    )


def models(file, z, m, s):
    with np.load(file) as f:
        for k in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[k], z[k][m])
        return {k[len(s) + 1 :]: f[k] for k in f.files if k.startswith(s + "_")}


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    allrows = np.ones(m.sum(), bool)
    actual = terms(records(z)[0][m])
    np.testing.assert_array_equal(actual["fire"], gun(z, m) < 999)
    slots = local(z)[m]
    live = z["state"][m][np.arange(len(fr))[:, None], slots, 5] > 0
    focus = slots == z["killer"][m, None]
    b = bank(z)

    def either(key, i, j):
        a = b[key][m]
        return np.concatenate([a[..., i], a[..., j].transpose(0, 2, 1)], 1).max(2) > 0

    line = either("base", 27, 53)
    step = either("cue", 0, 6)
    sound = either("cue", 3, 9)
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: terms(v) for k, v in models(FILE, z, m, s).items()}
        assert set(pred) == set(MAIN + (TEST if s == "strict" else ()))
        for k, y in actual.items():
            assess_one(rows, here, fr, s, allrows, "all", k, y, {name: p[k] for name, p in pred.items()}, "chain")
        arms = models(FULL, z, m, s)
        arms.update(sample=models(SAMPLE, z, m, s)["kit"], chain=pred["chain"]["fire"])
        for tag, h in (
            ("all", live),
            ("killer", focus),
            ("other", live & ~focus),
            ("line", live & line),
            ("step", live & step),
            ("sound", live & sound),
            ("hidden", live & ~line),
        ):
            if tag != "all" and s != "strict":
                continue
            assert h.any()
            assess_one(
                rows, here, fr, s, allrows, tag, "shot", actual["fire"] * h, {k: v * h for k, v in arms.items()}, "edge"
            )
        del pred
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "arfvedsonitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
