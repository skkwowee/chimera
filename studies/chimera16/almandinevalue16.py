"""Almandine. Second tactical revision of round probability.

Primary on strict development. Start from Zeolite Moderate at kill +32.
At +64 with unchanged roster add 75 percent of the new damage surprise
and 75 percent of the repriced change between two Pivot forecasts.
The latter describe each live player's unique first opposing firearm
exchange in a rolling two-second window, with directions and attacker
outcomes. Counts by side can overlap. Reprice in each permitted
training fold using observed future outcomes in that fold only.
Apply held probabilities only at inference.

Compare damage alone, projected changes alone and direct logistic
winner fits trained on this same +64 risk set with observations from
+32 or +64 or both. Direct_shift adds 75 percent of the change in
direct logits. From_kill bypasses +32 via the original forecast and
accumulated damage. Half and Full change both weights. Other forecast
variants replace only the +64 projected probabilities. New_only and
Old_only center both forecasts on a common projection from +32
controls fitted on training rows. Swap reverses team roles in the
projected shift only.

No +96 turn labels or actual future fights enter inference. Remaining
round duration defines current eligibility only. All three prices use
the same event subset, excluding kills followed by a quick trade or
ending. Series intervals keep models fixed. Refits overlap.
"""

import numpy as np
import pandas as pd
from almandinebank16 import load
from almandinenet16 import MAIN, TEST, path
from scipy.special import expit, logit
from yarrowscore16 import read
from zeolitevalue16 import (
    OUT,
    SPLITS,
    dataset,
    design,
    evaluate,
    evidence,
    first,
    fit,
    fresh,
    intercept,
    pack,
    predictors,
    targets,
    update,
)
from zeolitevalue16 import load as previous_load
from zeolitevalue16 import previous as atkill


def held(z, s):
    return np.flatnonzero(z["active"] & z["test"][s].any(0))


def projected(z, s, i, key):
    ref, p, head = read(z, s, key, source=path)
    np.testing.assert_array_equal(ref, i)
    q = p[:, :, :70] + p[:, :, 70:].reshape(len(i), 10, 3, 71)[:, :, :, :70].sum(2)
    return pack(q, z["i"][i]), head


def price(x, y, observed, floor):
    spread = observed.std(0).clip(floor)
    return fit(np.c_[x, (observed - observed.mean(0)) / spread], y, 180)[-len(spread) :] / spread


def expected(x, v, observed):
    ridge = np.eye(x.shape[1]) * 180
    ridge[0, 0] = 0
    return v @ np.linalg.solve(x.T @ x + ridge, x.T @ observed)


def solve(s, z, old, a, states, truth, hp, total):
    i = held(z, s)
    j = held(old, s)
    where = np.searchsorted(j, i)
    np.testing.assert_array_equal(j[where], i)
    with np.load(OUT / f"zeolitevalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], j)
        np.testing.assert_array_equal(f["kills"], z["kills"][j])
        base = f["base"][where]
        previous = f["moderate"][where]
    before = fresh(old, s, "pivot", j)[where]
    j0 = np.flatnonzero(a["active"] & z["test"][s].any(0))
    valid = z["active"][j0]
    np.testing.assert_array_equal(j0[valid], i)
    orig = atkill(z, s, "react", j0, valid)
    keys = MAIN + TEST if s == "strict" else MAIN
    now, head = projected(z, s, i, "pivot")
    diff = {k: projected(z, s, i, k)[0] - before for k in keys if k != "pivot"}
    diff.update(
        tactical=now - before,
        all_change=now - orig,
        swap=(now - before).reshape(len(i), 2, -1)[:, ::-1].reshape(len(i), -1),
    )
    d = {
        k: np.zeros(len(i))
        for k in [*diff, "damage", "new_only", "old_only", "all_damage", "standing", "latest", "both_states"]
    }
    sign = a["sign"]
    win = z["frame"].win.to_numpy(float)
    won = np.where(sign > 0, win, 1 - win)
    marked = np.zeros(len(i))
    for tr, te in zip(z["train"][s], z["test"][s], strict=True):
        use = tr & z["active"]
        keep = te[i]
        if not keep.any():
            continue
        v = i[keep]
        marked[keep] += 1
        assert not np.intersect1d(z["r"][tr], z["r"][v]).size
        start, earlier, later, both = [intercept(design(u, use)) for u in states]
        b = earlier[use]
        x = later[use]
        y = won[use]
        beta = price(x, y, truth[use], 0.08)
        for k, m in diff.items():
            d[k][keep] = m[keep] @ beta
        ref = expected(b, earlier[v], truth[use])
        d["new_only"][keep] = (now[keep] - ref) @ beta
        d["old_only"][keep] = (before[keep] - ref) @ beta
        for key, model, t in [("damage", earlier, hp), ("all_damage", start, total)]:
            b = model[use]
            d[key][keep] = (t[v] - expected(b, model[v], t[use])) @ price(b, y, t[use], 0.06)
        for key, model in [("standing", earlier), ("latest", later), ("both_states", both)]:
            d[key][keep] = model[v] @ fit(model[use], y, 180)
    np.testing.assert_array_equal(marked, 1)
    np.testing.assert_allclose(d["new_only"] - d["old_only"], d["tactical"], atol=1e-7)
    p = dict(base=base, previous=previous, neural=head)

    def revise(v, scale=0.75, prior=previous):
        return expit(logit(prior) + scale * sign[i] * v)

    for k in ("standing", "latest", "both_states"):
        p[k] = expit(d[k] * sign[i])
    p["direct_shift"] = revise(d["latest"] - d["standing"])
    p["from_kill"] = revise(d["all_change"] + d["all_damage"], prior=base)
    p["damage"] = revise(d["damage"])
    p["tactical"] = revise(d["tactical"])
    for k in ["swap", "new_only", "old_only", *[k for k in keys if k != "pivot"]]:
        p[k] = revise(d["damage"] + d[k])
    shift = d["damage"] + d["tactical"]
    for k, scale in [("half", 0.5), ("revised", 0.75), ("full", 1)]:
        p[k] = revise(shift, scale)
    assert all(x.shape == i.shape and np.isfinite(x).all() for x in p.values())
    np.savez(OUT / f"almandinevalue-{s}-local.npz", idx=i, kills=z["kills"][i], **p)
    print("cached", s, len(i), flush=True)
    return i, p


def score(rows, s, z, a, hp, i, p):
    frame = z["frame"].iloc[i].reset_index(drop=True)
    change = hp[i, 0] + hp[i, 5] > 0
    scopes = dict(
        all=np.arange(len(i)),
        first=first(z["r"][i], z["tick"][i], -i),
        tied=np.flatnonzero(a["left"][i] == a["right"][i]),
    )
    if s == "strict":
        scopes.update(
            damaged=np.flatnonzero(change), untouched=np.flatnonzero(~change), postplant=np.flatnonzero(z["plant"][i])
        )
    for name, g in scopes.items():
        tests = [
            (k, "revised") for k in ("previous", "damage", "tactical", "latest", "both_states", "direct_shift", "base")
        ]
        if name == "all":
            tests += [(k, "revised") for k in p if k != "revised" and (k, "revised") not in tests]
            tests += [("previous", k) for k in ("damage", "tactical", "latest", "direct_shift", "half", "full")]
        b = len(rows)
        evaluate(
            rows,
            s,
            "kill",
            name,
            frame.iloc[g].reset_index(drop=True),
            frame.win.to_numpy(float)[g],
            {k: x[g] for k, x in p.items()},
            tests,
            np.ones(len(g)),
        )
        if name == "all":
            for row in rows[b : b + 2]:
                print(s, row["ref"], *[round(row[k], 8) for k in ["base", "score", "gain", "low", "high"]], flush=True)
    if s == "strict":
        for k in np.argsort(-abs(p["revised"] - p["damage"]))[:3]:
            print(
                "case",
                z["kills"][i[k]],
                frame["map"].iat[k],
                frame["round"].iat[k],
                hp[i[k], [0, 5]],
                p["previous"][k],
                p["damage"][k],
                p["revised"][k],
                frame.win.iat[k],
                flush=True,
            )


def main():
    z, _ = load()
    old, _ = previous_load()
    a = dataset()
    for earlier in [old, a]:
        np.testing.assert_array_equal(earlier["kills"], z["kills"])
        assert not (z["active"] & ~earlier["active"]).any()
    np.testing.assert_array_equal(z["tick"], z["kills"][:, 1] + 64)
    np.testing.assert_array_equal(old["tick"], z["tick"] - 32)
    _, ctrl = predictors(a)
    hp = evidence(z, old)
    total = evidence(dict(z, hits=z["hits"] + old["hits"]), a)
    u, v = update(old), update(z)
    states = [ctrl, np.c_[ctrl, u], np.c_[ctrl, v], np.c_[ctrl, u, v, hp]]
    t = targets(z)
    truth = pack(np.eye(141, dtype="f")[t["code"]][:, :, :140].reshape(len(t["code"]), 10, 2, 70).sum(2), z["i"])
    rows = []
    for s in SPLITS:
        for key in ("train", "test"):
            for data in [a, old] if key == "train" else [old]:
                np.testing.assert_array_equal(data[key][s], z[key][s])
        i, p = solve(s, z, old, a, states, truth, hp, total)
        score(rows, s, z, a, hp, i, p)
    pd.DataFrame(rows).to_csv(OUT / "almandinevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
