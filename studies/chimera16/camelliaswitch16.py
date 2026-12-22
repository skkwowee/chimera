"""Camellia. Does weighting by a rival's survival actually change the call?

Hold the player's overall delayed involvement fixed. Within each round
select the first clock where the best forecast outside player reaches
a threshold. Also evaluate first disagreements about the opponent and
the subset with neither named opponent in estimated sight either way.
Use all delayed, unique personal HP contacts, including early and absent
ones as misses. Exploratory development refits and fixed-prediction
series intervals. Positive change means more correct calls with Redirect.
"""

import numpy as np
import pandas as pd
from camelliascore16 import OUT, SPLITS, bootstrap, development, first, load, modify, outside, read


def main():
    d = development()[0]
    t, b, v = load()
    n = len(t["r"])
    rows = []
    ix = np.arange(n)
    for s in (*SPLITS, "clean"):
        p = read(t, s, "chain")
        x = p["late"]
        alt = modify(t, s, p, "redirect")
        total = x.sum((2, 3))
        np.testing.assert_allclose(total, alt.sum((2, 3)), atol=2e-7)
        src = (outside(t) * total).argmax(1)

        def choose(z, src=src):
            names = z[ix, src].reshape(-1, 2, 5, 6).sum((1, 3))
            k = names.argmax(1)
            return k + 5 * (1 - src // 5), names[ix, k]

        a, ref = choose(x)
        c, pred = choose(alt)
        late = v["late"][ix, src]
        rival = v["opp"][ix, src]
        lag = v["dt"][ix, src]
        now = (c == rival) & late
        was = (a == rival) & late
        changed = a != c
        eye = t["geom"][:, 3, :, :, 3].astype(bool)
        seen = eye[ix, src, a] | eye[ix, src, c] | eye[ix, a, src] | eye[ix, c, src]
        for cut in (0, 0.3, 0.4, 0.5):
            for kind, group in (("all", np.ones(n, bool)), ("new", changed), ("hidden", changed & ~seen)):
                prob = total[ix, src]
                ids = ix[group & (prob >= cut)]
                i = ids[first(t["r"][ids], t["clock"][ids], prob[ids])]
                if len(i) < 25:
                    continue
                score = bootstrap(d, t["r"][i])(now[i].astype(float) - was[i])
                yes = lag[i][now[i]]
                rows.append(
                    dict(
                        split=s,
                        cut=cut,
                        scope=kind,
                        n=len(i),
                        changed=changed[i].sum(),
                        base=was[i].sum(),
                        hits=len(yes),
                        early=(lag[i] < 64).sum(),
                        forecast=pred[i].mean(),
                        prior=ref[i].mean(),
                        rate=now[i].mean(),
                        median=np.median(yes) / 64 if len(yes) else None,
                        **score,
                    )
                )
                if s == "strict":
                    print(kind, cut, len(i), was[i].sum(), now[i].sum(), score["low"], score["high"])
    pd.DataFrame(rows).to_csv(OUT / "camelliaswitch.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
