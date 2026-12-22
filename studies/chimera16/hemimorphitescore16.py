"""Hemimorphite. Joint forecasts and fixed-price impacts.

Primary at +16, longer Scorodite tree vs matched direct. With the
established 50/50 long-tree and Rhodonite pair, compare a GPU model
of additional losses conditional on the duel against a four-way
model unconditional on duel outcomes. Every score integrates over
held survival probabilities. The conditional fits only see realized
duel states during training. For reraked variants maintain the pair
marginal and match both teams' additional death risk to the logistic
baselines, changing only dependence among the four death indicators.
Exploratory forecasts combine the smoothed direct model and Rhodonite.
All prices, refits and scores use development matches. Equal wounds
or first qualifying wound per round. Clocks overlap. Series intervals
hold fits fixed. No causal comparisons.
"""

import numpy as np
import pandas as pd
from hemimorphitebank16 import AGES, OUT, read
from hemimorphitebase16 import BITS
from hemimorphitebase16 import FILE as BASE
from hemimorphitefire16 import FILE as FIRE
from hemimorphiteother16 import FILE as OTHER
from history16 import development
from tidetail16 import intervals

FILE = OUT / "hemimorphitescore-review-local.npz"
SIDES = np.array([1, 2])
DIFF = BITS[:, 1] - BITS[:, 0]
BALANCE = np.eye(5)[DIFF[:, None] + DIFF[None, :] + 2]


def load(z, path, split):
    with np.load(path) as f:
        for key in ("r", "tick", "age", "idx"):
            np.testing.assert_array_equal(z[key], f[key])
        return {k[len(split) + 1 :]: f[k].astype(float) for k in f.files if k.startswith(split + "_")}


def norm(p):
    return p / p.sum(-1, keepdims=True).clip(1.0e-30)


def multiply(p):
    a, b = np.moveaxis(p, -1, 0)
    return np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1)


def match(law, risk, valid):
    # Smooth only allowed cells. Alternate exact row and binary margins.
    row = law.sum(2)
    q = law + 1.0e-7 * valid[:, None]
    for _ in range(16):
        for t in (0, 1):
            mask = BITS[:, t] > 0
            now = q[:, :, mask].sum((1, 2))
            den = q.sum((1, 2)) - now
            low = (1 - risk[:, t]) / den.clip(1.0e-30)
            high = risk[:, t] / now.clip(1.0e-30)
            q *= np.where(mask, high[:, None], low[:, None])[:, None]
        q = norm(q) * row[:, :, None]
    np.testing.assert_allclose(q.sum(2), row, atol=1e-9)
    np.testing.assert_allclose(q.sum(1) @ BITS, risk, atol=1e-6)
    return q


def laws(z, s):
    base = load(z, BASE, s)
    net = load(z, FIRE, s)
    aux = load(z, OTHER, s)
    pa = {k: norm(v[:, 4:] if k in ("direct", "single") else v[:, :4]) for k, v in net.items()}
    pa.update(cpu=base["pair"], head=norm(net["average"][:, 4:]))
    pa["previous"] = (pa["cpu"] + pa["long"]) / 2
    pa["blend"] = (pa["cpu"] + pa["single"]) / 2
    pa["ensemble"] = (pa["blend"] + pa["average"]) / 2
    q = pa["previous"][:, :, None]
    b = pa["blend"][:, :, None]
    valid = ((z["size"] > 1)[:, None, :] >= BITS[None]).all(-1)
    independent = multiply(base["full"])[:, None, :]
    joint = {k: q * norm(v) for k, v in aux.items()}
    joint.update(
        previous=q * independent,
        cpu=pa["cpu"][:, :, None] * independent,
        logistic=q * multiply(base["joint"]),
        static_cpu=q * multiply(base["static"])[:, None, :],
        blend=b * independent,
        single=pa["single"][:, :, None] * independent,
    )
    joint["raked"] = match(joint["linked"], base["full"], valid)
    joint["cpu_raked"] = match(joint["logistic"], base["full"], valid)
    joint["both"] = b * norm(joint["raked"])
    # A missing pair category receives zero from the previous law only if
    # both component fits are zero. CPU probabilities have full support.
    joint["mix"] = (joint["both"] + b * norm(aux["linked"])) / 2
    for v in joint.values():
        np.testing.assert_allclose(v.sum((1, 2)), 1, atol=1e-6)
        assert v.min() >= 0 and not v.transpose(0, 2, 1)[~valid].any()
    win = {k: (v * base["prices"]).sum((1, 2)) for k, v in joint.items()}
    win["assets"] = base["asset"]
    win["impact"] = win["mix"][z["idx"]]
    win["impact_pair"] = (pa["blend"][z["idx"], :, None] * norm(joint["mix"]) * base["prices"]).sum((1, 2))
    if s == "strict":
        h = z["age"] == 16
        np.testing.assert_allclose(((win["previous"][h] - z["win"][h]) ** 2).mean(), 0.147923295, atol=1e-8)
    return pa, joint, win, base


def targets(z):
    p = np.eye(4)[(z["pair"] <= 128) @ SIDES]
    o = np.eye(4)[z["lost"] @ SIDES]
    return p, p[:, :, None] * o[:, None, :]


def compare(rows, z, frame, s, label, values, y, comparisons):
    names = list(values)
    scores = np.stack([((v - y) ** 2).reshape(len(y), -1).sum(1) for v in values.values()], 1)
    pairs = [(k, m) for k, alt in comparisons.items() if k in values for m in alt if m in values and k != m]
    a, b = np.array([(names.index(k), names.index(m)) for k, m in pairs]).T
    for age in AGES:
        h = np.flatnonzero(z["age"] == age)
        first = h[np.unique(z["r"][h], return_index=True)[1]]
        for group, ix in [("all", h), ("first", first)]:
            sub = scores[ix]
            mean = sub.mean(0)
            report = intervals(frame.iloc[ix], np.ones(len(ix)), sub[:, b] - sub[:, a])
            for j, (model, ref) in enumerate(pairs):
                score = mean[a[j]]
                base = mean[b[j]]
                rows.append(
                    dict(
                        split=s,
                        age=age,
                        scope=group,
                        task=label,
                        model=model,
                        ref=ref,
                        n=len(ix),
                        score=score,
                        base=base,
                        gain=base - score,
                        **{k: v[j] for k, v in report.items()},
                    )
                )


def balance(a):
    return a.reshape(-1, 16) @ BALANCE.reshape(16, 5)


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    y, joint = targets(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        pa, p, w, base = laws(z, s)
        compare(
            rows,
            z,
            frame,
            s,
            "duel",
            pa,
            y,
            dict(
                long=("direct", "cpu"),
                average=(
                    "long",
                    "single",
                    "head",
                    "wrong",
                    "static",
                    "event",
                    "early",
                    "older",
                    "solo",
                    "back",
                    "stale",
                    "price",
                ),
                single=("direct", "long", "cpu", "previous"),
                blend=("previous", "single", "average", "cpu", "ensemble"),
            ),
        )
        variants = dict(
            linked=(
                "free",
                "product",
                "prior",
                "wrong",
                "ago",
                "noeye",
                "passive",
                "frozen",
                "static",
                "add",
                "previous",
            ),
            raked=("previous", "cpu_raked", "linked"),
            logistic=("previous",),
            mix=("linked", "both", "previous", "blend", "cpu", "assets", "static_cpu", "impact", "impact_pair"),
            blend=("previous", "cpu", "single"),
            previous=("assets",),
        )
        compare(rows, z, frame, s, "joint", p, joint, variants)
        compare(rows, z, frame, s, "outside", {k: q.sum(1) for k, q in p.items()}, joint.sum(1), variants)
        compare(rows, z, frame, s, "balance", {k: balance(q) for k, q in p.items()}, balance(joint), variants)
        compare(rows, z, frame, s, "win", w, z["win"], variants)
        if s == "strict":
            np.savez_compressed(
                FILE,
                **{k: z[k] for k in ("r", "tick", "age", "idx")},
                law=p["mix"],
                old=p["previous"],
                win=w["mix"],
                previous=w["previous"],
                assets=w["assets"],
                free=p["free"],
                linked=p["linked"],
                prices=base["prices"],
            )
        print(s, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hemimorphitescore.csv", index=False, float_format="%.9f")
    print(
        df.query(
            "split=='strict' and scope=='all' and age==16 and "
            "((model=='linked' and ref=='free') or (model in ('mix','blend') and ref=='previous'))"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
