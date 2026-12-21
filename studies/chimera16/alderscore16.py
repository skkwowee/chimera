"""Development forecasts of exposure order, trades and the round.

Outcomes follow Beech through 128 ticks from teammate death or round end.
No personal fire and no estimated visual contact at any of three samples
define blind. First takes one blind helper at the earliest eligible clock
per round, ties by Cedar forward line and distance, never future outcome.
Hit-first is gun damage taken strictly before firing. Link requires gun HP
with the killer, including unilateral damage. Lost is a linked death without
trade even if another opponent finishes the helper. Whole-series intervals
condition on predictions. Mean pools GPU and linear estimates on strict.
"""

import numpy as np
import pandas as pd
from aldernet16 import ARC, MAIN, PROBES, SPLITS, TEST, labels, path
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap


def predict(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("i", "r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    if p.shape[1] == 1:
        return dict(won=p[:, 0])
    st = p[:, :5]
    q = p[:, 5:11]
    return dict(
        onset=st,
        ending=q,
        won=p[:, -1],
        link=q[:, 2:].sum(1),
        lost=q[:, 3],
        survive=q[:, 4],
        contact=1 - q[:, 0],
        early=st[:, 1:3].sum(1),
        hurt=st[:, 2] + st[:, 4],
        first_shot=st[:, 1] + st[:, 3],
        trade=q[:, 4:].sum(1),
        signed=q[:, 4] - q[:, 3],
    )


def observed(t):
    a, b, y = labels(t)
    np.testing.assert_array_equal(t["link"], b >= 2)
    np.testing.assert_array_equal(t["lost"], b == 3)
    np.testing.assert_array_equal(t["survive"], b == 4)
    return dict(
        onset=np.eye(5)[a],
        ending=np.eye(6)[b],
        won=y,
        early=np.isin(a, [1, 2]),
        hurt=np.isin(a, [2, 4]),
        first_shot=np.isin(a, [1, 3]),
        signed=(b == 4).astype(int) - (b == 3),
        **{k: t[k] for k in ["trade", "contact", "link", "lost", "survive"]},
    )


def review(t, s):
    models = {k: predict(t, s, k) for k in MAIN + ARC + (TEST + PROBES if s == "strict" else ())}
    if s == "strict":
        for tag in ["p", "path", "fire", "double"]:
            models[tag] = {
                k: t[tag + "_" + k] for k in ("lost", "survive", "link", "contact", "won") if tag + "_" + k in t
            }
            models[tag]["signed"] = models[tag]["survive"] - models[tag]["lost"]
        models["hybrid"] = {
            k: 0.5 * (models["context"][k] + models["double" if k in ("survive", "lost", "signed") else "fire"][k])
            for k in ("survive", "lost", "signed", "link")
        }
    return models


def evaluate(rows, d, t):
    y = observed(t)
    b = t["blind"]
    k = np.flatnonzero(b)
    j = k[first(t["r"][k], t["clock"][k], t["forward"][k] - t["gap"][k] / 10000)]
    groups = dict(all=np.arange(len(b)), blind=k, first=j)
    for s in SPLITS:
        p = review(t, s)
        pairs = [("winner", "tree"), ("direct", "tree"), ("raw", "context"), ("value", "context"), ("tree", "context")]
        if s == "strict":
            pairs.extend((k, "tree") for k in TEST)
            pairs.extend((k, "context") for k in PROBES + ("kit", "path", "p", "fire", "double"))
            pairs.extend((k, "hybrid") for k in ("fire", "double", "context", "p"))
        for scope, ix in groups.items():
            boot = bootstrap(d, t["r"][ix])
            for ref, model in pairs:
                for k, truth in y.items():
                    if k not in p[model] or k not in p[ref]:
                        continue

                    def cost(m, ix=ix, k=k, truth=truth, p=p):
                        return ((p[m][k][ix] - truth[ix]) ** 2).reshape(len(ix), -1).sum(1)

                    u, v = cost(ref), cost(model)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=k,
                            ref=ref,
                            model=model,
                            n=len(ix),
                            base=u.mean(),
                            score=v.mean(),
                            **boot(u - v),
                        )
                    )
        if s == "strict":
            k = groups["blind"]
            for tag in ("context", "raw", "tree", "value", "hybrid", "fire", "double", "kit"):
                for key in ("survive", "link", "lost", "hurt", "first_shot", "won"):
                    if key not in p[tag]:
                        continue
                    q = p[tag][key][k]
                    x = y[key][k]
                    e = np.bincount((q * 10).astype(int).clip(0, 9), q - x)
                    rows.append(
                        dict(
                            split=s,
                            scope="calibration",
                            model=tag,
                            task=key,
                            n=len(k),
                            base=x.mean(),
                            score=q.mean(),
                            ece=abs(e).sum() / len(k),
                        )
                    )
            observe(rows, d, t, y, p, k)


def observe(rows, d, t, y, p, ix):
    for a, name in enumerate(("quiet", "shot_early", "hurt_early", "shot_late", "hurt_late")):
        k = ix[y["onset"][ix, a] == 1]
        boot = bootstrap(d, t["r"][k])
        for key in ("link", "survive", "lost", "trade", "won", "signed"):
            rows.append(
                dict(
                    split="strict",
                    scope="reveal",
                    task=key,
                    model=name,
                    n=len(k),
                    base=p["context"][key][k].mean(),
                    score=y[key][k].mean(),
                    hits=y[key][k].sum(),
                    **boot(y[key][k] - p["context"][key][k]),
                )
            )
    for name, flag in dict(
        survive=t["survive"], lost=t["lost"], link=t["link"], other=t["unlinked"], bystander=t["bystander"]
    ).items():
        for order, choice in dict(any=ix >= 0, hit=y["hurt"][ix], fire=y["first_shot"][ix]).items():
            k = ix[flag[ix] & choice]
            if not len(k):
                continue
            boot = bootstrap(d, t["r"][k])
            rows.append(
                dict(
                    split="strict",
                    scope="outcome_" + order,
                    task="won",
                    model=name,
                    n=len(k),
                    base=p["context"]["won"][k].mean(),
                    score=t["won"][k].mean(),
                    hits=t["won"][k].sum(),
                    **boot(t["won"][k] - p["context"]["won"][k]),
                )
            )


if __name__ == "__main__":
    rows = []
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    evaluate(rows, development()[0], t)
    pd.DataFrame(rows).to_csv(OUT / "alderscore.csv", index=False, float_format="%.9f")
