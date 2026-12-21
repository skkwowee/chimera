"""Check whether teaching mostly shrinks preplant log odds.

Compare the half-label teacher to simple shrinkage of the existing
held probability, to refitting the same model with fourfold
regularization and to a direct half-label student on the same inputs.
No other models are tuned on the test fold. Report both development
pools separately under the strict refit and the core benchmark updates.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from anchorteach16 import next_state, soft, teach
from breachgrid16 import grid
from breachvalue16 import changes, verdict
from commitjoint16 import data, fitlog
from history16 import OUT, development, load_forecasts
from passageflow16 import ACCESS
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from scipy.special import expit, logit
from volleyfirst16 import folds


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    z = labels()
    t = read()
    r = t["r"]
    g, _ = data()
    b = grid()
    for obj in [g, b, z]:
        np.testing.assert_array_equal(r, obj["r"])
    impact = changes(g)
    x = t["base"]
    y = t["win"]
    train = np.c_[x, impact[np.arange(len(r)), b["code"]], ACCESS[b["state"]], 3 * z["plant"]]
    k = x.shape[1]
    j = k + impact.shape[2]
    teachers = next_state(d, z, t)
    fold = pd.factorize(d.series.iloc[r], sort=True)[0] % 3
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        ref = load("anchorteach", split, ix)
        p = load("breachgrid", split, ix)["pressure"][:, :, None] * load("breachflow", split, ix)["table"]
        late = load("passageflow", split, ix)["table"]
        prior = ref["previous"]
        pred = dict(
            state=ref["state"],
            previous=prior,
            half=ref["half"],
            damp=expit(0.9 * logit(prior)),
            mean=0.5 * (prior + ref["half"]),
            ridge=np.zeros(len(ix)),
            direct=np.zeros(len(ix)),
        )
        for it, (a, v) in enumerate(groups):
            loc = v[use]
            tr = a & (z["plant"] | z["cont"])
            target = teach(a, fold, teachers, z, y)
            alpha = soft(x[a], (target[a] + y[a]) / 2)
            pred["direct"][loc] = expit(x[v] @ alpha[:-1] + alpha[-1])
            m = fitlog(train[tr], y[tr], 0.01)
            beta = m.coef_[0]
            state = x[v] @ beta[:k] + m.intercept_[0]
            value = state[:, None, None] + (impact[v] @ beta[k:j])[:, :, None] + ACCESS @ beta[j:-1]
            outcome = (
                late[loc, :, :, 0] * expit(value)
                + late[loc, :, :, 1] * expit(value + 3 * beta[-1])
                + late[loc, :, :, 3]
            )
            pred["ridge"][loc] = (p[loc] * outcome).sum((1, 2))
            if it % 30 == 0:
                print(split, it, flush=True)
        np.savez(OUT / f"anchorshrink-{split}-local.npz", r=ix, **pred)
        pairs = [(k, "previous") for k in pred if k not in ("state", "previous")] + [
            ("half", k) for k in ["direct", "ridge", "damp"]
        ]
        pool = {"all": ix >= 0}
        if split == "strict":
            pool.update(core=ix < len(dev), extra=ix >= len(dev))
        for scope, mask in pool.items():
            for rec in score(d.iloc[ix[mask]], y[use][mask], {k: v[mask] for k, v in pred.items()}, pairs, split):
                rows.append(dict(scope=scope, **rec))
        if split in ["maps", "teams"]:
            for rec in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(scope="core", task="benchmark", **rec))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorshrink.csv", index=False)
    print(df.query("split=='strict' and ref=='previous'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
