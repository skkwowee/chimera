"""Kalmia. Compare forecasts of the first touch, identity and result.
All ongoing postplant development clocks with both sides alive and
nobody defusing. Primary held gun kills, secondary scheduled pauses.
Brier sums all categories, including no attempt. Individual outcome
scores use equal live-player weight per clock. Derived win estimates
sum all T-win paths, including no attempt after verifying labels.
The named finish requires completion of this initial hold, even when
a later attempt by the same player wins the round. Fixed-prediction
intervals resample series, ignoring selection and refitting uncertainty.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, brier, development, first
from kalmianet16 import MAIN, OUT, SPLITS, TEST, cohort, data, path


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        check = np.flatnonzero(z["test_" + s].any(1) & cohort(z))
        np.testing.assert_array_equal(i, check)
        np.testing.assert_array_equal(z["r"][i], f["r"])
        np.testing.assert_array_equal(z["tick"][i], f["tick"])
        raw = f["pred"].astype(float)
    dist = raw[:, :46]
    dist /= dist.sum(1, keepdims=True)
    p = dist[:, :45].reshape(-1, 5, 3, 3)
    return i, dict(
        dist=dist, p=p, act=raw[:, 46:96].reshape(-1, 10, 5), win=raw[:, 96], derived=1 - p[:, :, :, :2].sum((1, 2, 3))
    )


def rate(z, i, model):
    hit = z["code"][i]
    alive = z["live"][i]
    role = z["who"][i] - 5
    hold = z["finish"][i]
    yes = role < 5
    quick = z["lag"][i] <= 384
    win = z["win"][i]
    assert win[~yes].all()
    p = model["p"]

    def loss(q, y):
        q = q.reshape(len(i), -1)
        return brier(np.c_[q, 1 - q.sum(1)], y)

    profile = p.sum(3)
    tasks = ((model["act"] - z["targets"][i]) ** 2 * alive[:, :, None]).sum(1) / alive.sum(1)[:, None]
    return dict(
        full=brier(model["dist"], hit),
        start=loss(profile, hit // 3),
        time=loss(profile.sum(1), np.where(yes, (hit // 3) % 3, 3)),
        person=loss(profile.sum(2), role),
        soon=loss(profile[:, :, :2].sum(2), np.where(quick, role, 5)),
        any=(model["dist"][:, 45] - (~yes)) ** 2,
        hold=loss(p[:, :, :, 0].sum(2), np.where(hold, role, 5)),
        abort=loss(p[:, :, :, 1:].sum((2, 3)), np.where(yes & ~hold, role, 5)),
        outcome=loss(p.sum((1, 2)), np.where(yes, hit % 3, 3)),
        win=(model["derived"] - win) ** 2,
        direct_win=(model["win"] - win) ** 2,
        death=tasks[:, 0],
        damage=tasks[:, 1],
        shot=tasks[:, 2],
        approach=tasks[:, 3],
        away=tasks[:, 4],
    )


def panels(z, i):
    r, t = z["r"][i], z["tick"][i]
    k = np.flatnonzero(z["active"][i])
    first_k = k[first(r[k], t[k], -k)]
    return dict(
        kill=k,
        first=first_k,
        multiple=k[z["live"][i[k], 5:].sum(1) > 1],
        late=k[z["age"][i[k]] >= 25 * 64],
        regular=np.flatnonzero(z["idx"][i] < 0),
    )


def compare(d, z, i, s, pool, tests, rows):
    for label, j in panels(z, i).items():
        stat = bootstrap(d, z["r"][i[j]])
        for model, ref in tests:
            for task, x in pool[model].items():
                if label != "kill" and task not in ("full", "person", "hold", "win"):
                    continue
                old = pool[ref][task][j]
                new = x[j]
                rows.append(
                    dict(
                        split=s,
                        scope=label,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(j),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
                if label == "kill" and task == "full":
                    print(s, model, ref, old.mean(), new.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z = data()
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        tests = TEST if s == "strict" else ()
        for key in MAIN + tests:
            i, p = read(z, s, key)
            pool[key] = rate(z, i, p)
        compare(d, z, i, s, pool, [("linked", ref) for ref in ("direct", "kills") + tests], rows)
    pd.DataFrame(rows).to_csv(OUT / "kalmiascore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
