"""Heather. Joint identities, counts and return risk at the kill.

Primary comparison strict Graph vs Independent on the exact set of
casualties by +128 ticks. Use summed multiclass Brier including no
casualty, equal weight per clock. Separate panels for first qualifying
pauses and closeouts (either side down to one). Removing dependence
holds individual death marginals fixed, including across-seed averaging.
A double here means losses on both teams, regardless of order.
The first directed label identifies the first victim and opposing gun
source or unknown. Killer concerns the killer of the original pause. No chronology implied by a loss set.
"""

import numpy as np
import pandas as pd
from gentianprice16 import development, first, law
from gentianscore16 import read as gentian
from heatherchain16 import MAIN as SEQ
from heatherchain16 import TEST as MORE
from heatherchain16 import labels
from heatherchain16 import path as chain
from heathernet16 import CODE, COUNTS, MAIN, OUT, SPLITS, STATES, TEST, WEIGHTS, load, path
from rotateroute16 import bootstrap


def truth(z, v):
    live = z["live"]
    dead = (z["lost"] <= 128) & live
    ix, source, killer = labels(z, v)
    b = np.arange(len(live))
    lag = z["lost"][b, ix % 10]
    comeback = (killer < 10) & (z["lost"][b, killer % 10] > lag) & dead[b, killer % 10]
    code = dead @ WEIGHTS
    return dict(code=code, first=ix, src=source, killer=killer, back=comeback, lag=lag)


def read(z, s, key):
    seq = key in SEQ or key.startswith("seq_")
    with np.load((chain if seq else path)(s, key.removeprefix("seq_"))) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    state = p[:, 1024:1184].reshape(-1, 10, 16)
    dist = p[:, :1024].astype(float)
    dist /= dist.sum(1, keepdims=True)
    extra = p[:, 1185:].reshape(-1, 2, 10, 6) if seq else None
    if seq:
        np.testing.assert_allclose(extra.sum((1, 2, 3)) + dist[:, 0], 1, atol=2.0e-6)
    return i, dict(dist=dist, gun=state[:, :, :11], fate=state[:, :, 11:], win=p[:, 1184], extra=extra)


def brier(p, y):
    return 1 + (p * p).sum(1) - 2 * p[np.arange(len(y)), y]


def count_law(dist):
    return dist @ np.eye(36)[CODE]


def grade(z, v, t, i, p):
    b = np.arange(len(i))
    hit = t["code"][i]
    y = STATES[hit]
    hero = z["i"][i]
    live = z["live"][i]
    m = p["dist"]
    c = count_law(m)
    actual = CODE[hit]
    risk = m @ STATES
    error = (risk - y) ** 2
    other = live & (np.arange(10) != hero[:, None])
    count = COUNTS[hit]
    wipe = count == live.reshape(-1, 2, 5).sum(2)
    u = c.reshape(-1, 6, 6)
    loss_t = live[:, :5].sum(1)
    loss_c = live[:, 5:].sum(1)
    out = dict(
        full=brier(m, hit),
        nll=-np.log(m[b, hit].clip(1.0e-15)),
        counts=brier(c, actual),
        empty=(m[:, 0] - (hit == 0)) ** 2,
        double=(u[:, 1:, 1:].sum((1, 2)) - (count.min(1) > 0)) ** 2,
        multiple=(m[:, COUNTS.sum(1) > 1].sum(1) - (count.sum(1) > 1)) ** 2,
        actor=(error * live).sum(1) / live.sum(1),
        other=(error * other).sum(1) / other.sum(1),
        killer=error[b, hero],
        t_out=(u.sum(2)[b, loss_t] - wipe[:, 0]) ** 2,
        ct_out=(u.sum(1)[b, loss_c] - wipe[:, 1]) ** 2,
        both=(u[b, loss_t, loss_c] - wipe.all(1)) ** 2,
    )
    if "win" in p:
        out["win"] = (p["win"] - z["frame"].win.to_numpy(float)[i]) ** 2
        out["traded"] = (((p["fate"][:, :, 4] - (v["fate"][i] == 4)) ** 2) * live).sum(1) / live.sum(1)
    if p.get("extra") is not None:
        weight = p["extra"].reshape(-1, 20, 6)
        ix = t["first"][i]
        who = t["src"][i]
        out["first"] = brier(np.c_[weight.sum(2), m[:, 0]], ix)
        out["directed"] = brier(np.c_[weight.reshape(-1, 120), m[:, 0]], np.minimum(ix * 6 + who, 120))
    return out


def main():
    d = development()[0]
    z, v = load()
    t = truth(z, v)
    rows = []
    for s in SPLITS:
        i = np.flatnonzero(z["active"] & z["test"][s].any(0))
        b = np.arange(len(i))
        r = z["r"][i]
        groups = dict(
            all=b,
            first=b[first(r, z["tick"][i], -i)],
            post=b[z["plant"][i]],
            last=b[z["live"][i].reshape(-1, 2, 5).sum(2).min(1) == 1],
        )
        stats = {k: bootstrap(d, r[j]) for k, j in groups.items()}
        pool = {}
        _, prev = gentian(z, s, "direct")
        pool["gentian"] = grade(z, v, t, i, dict(dist=law(prev["fate"][:, :, [1, 3, 4]].sum(2).clip(0, 1))))
        for key in MAIN + SEQ + (TEST + tuple("seq_" + q for q in MORE) if s == "strict" else ()):
            _, p = read(z, s, key)
            pool[key] = grade(z, v, t, i, p)
            if key in ("graph", "sequence", "independent"):
                flat = law((p["dist"] @ STATES).clip(0, 1))
                pool[key + "_product"] = grade(z, v, t, i, dict(dist=flat))
        for model, refs in [
            ("graph", ("independent", "counts", "graph_product", "gentian") + (TEST if s == "strict" else ())),
            ("counts", ("independent",)),
            (
                "sequence",
                ("graph", "independent", "sequence_product", "neutral", "untimed", "gentian")
                + (tuple("seq_" + q for q in MORE) if s == "strict" else ()),
            ),
            ("independent", ("independent_product",)),
        ]:
            for ref in refs:
                for group, j in groups.items():
                    for task, x in pool[model].items():
                        if task not in pool[ref] or (
                            group != "all" and task not in ("full", "counts", "double", "actor")
                        ):
                            continue
                        base = pool[ref][task][j]
                        loss = x[j]
                        rows.append(
                            dict(
                                split=s,
                                scope=group,
                                model=model,
                                ref=ref,
                                task=task,
                                n=len(j),
                                base=base.mean(),
                                score=loss.mean(),
                                **stats[group](base - loss),
                            )
                        )
                        if group == "all" and task == "full":
                            print(
                                s, model, ref, base.mean(), loss.mean(), rows[-1]["low"], rows[-1]["high"], flush=True
                            )
    pd.DataFrame(rows).to_csv(OUT / "heatherscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
