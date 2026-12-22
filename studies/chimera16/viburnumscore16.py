"""Viburnum held development scores.

Use the same 13,875 Salal episodes. Clean comparisons at +16 cover
only live rounds and omit every shared-player training demo. Set is
the summed Brier over all ten-bit casualty masks. Same is the independent
product reconstructed from the joint model's exact marginals. Unary
is a separately fitted control without interaction terms. Pairs scores
the 25 cross-team double deaths. A link is a gun kill followed by the
killer's death to the victim's surviving ally, both after the pause and
by injury +128. Timing refers to the second kill. Each direction is
scored separately. Personal and pair losses first average within each
episode. Invalid slots cannot become casualties. A delayed death from
+80 is scored over all actors live at impact, at either clock. An early
death therefore remains in this score. Intervals resample whole series,
holding forecasts fixed and omitting search uncertainty.
"""

import sys

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from ulmusscore16 import laws as oldlaws
from ulmusscore16 import read as oldread
from viburnumnet16 import BANK, EARLY, FILE, REV, SETS, SPLITS, STATS, TEST, K, V, path, targets, truth
from viburnumstart16 import START, align
from viburnumstart16 import path as path0


def product(d):
    out = np.ones((len(d), 1))
    for p in d.T:
        out = np.concatenate([out * (1 - p[:, None]), out * p[:, None]], 1)
    return out


def read(t, s, key, start=False):
    with np.load((path0 if start else path)(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        return f["pred"]


def laws(p):
    mass = p[:, :1024].astype(float)
    mass /= mass.sum(1, keepdims=True)
    v = mass @ STATS.astype(float)
    death = v[:, :10]
    cause = p[:, 1024:1144].reshape(-1, 10, 2, 6).astype(float)
    cause *= np.divide(death, cause.sum((2, 3)), out=np.zeros_like(death), where=death > 0)[:, :, None, None]
    onset = p[:, 1144:1174].reshape(-1, 10, 3)
    damage, link, direct = p[:, 1174:1474].reshape(-1, 3, 50, 2).transpose(1, 0, 2, 3)
    return dict(
        mass=mass,
        death=death,
        both=v[:, 10:35],
        same=v[:, 35:],
        cause=cause,
        late=cause[:, :, 1].sum(-1),
        onset=onset,
        damage=damage,
        link=link,
        direct=direct,
        win=p[:, -1],
    )


def scoring(t, u, h, s, start=False):
    v = truth(t, u)
    ready = t["alive"][:, :, 2].any(1)
    r = t["r"]
    rows = np.arange(len(r))
    original = t["alive"][:, :, 0]
    live = t["alive"][:, :, 2]
    duel = live[:, V] & live[:, K]
    who = v["who"]
    turn = targets(t, h, start)[..., 0]
    index = v["index"]
    won = t["won"]
    loss = {}
    if not start:
        with np.load(OUT / f"viburnumvalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            price = f["price"]
            base = f["objective"]
            for k in ("half", "objective", "blend"):
                loss[k] = dict(win=(f[k] - won) ** 2)

    def avg(x, m):
        return (x * m).sum(1) / m.sum(1).clip(1)

    def brier(p, y):
        return ((np.eye(p.shape[-1])[y] - p) ** 2).sum(-1)

    def grade(mass):
        chosen = mass[rows, index]
        margin = SETS @ np.repeat([-1.0, 1.0], 5)
        dp = mass @ np.eye(11)[margin.astype(int) + 5]
        left = SETS[:, :5].sum(1).astype(int)
        right = SETS[:, 5:].sum(1).astype(int)
        counts = mass @ np.eye(36)[left * 6 + right]
        desc = dict(
            sets=1 + np.einsum("ij,ij->i", mass, mass) - 2 * chosen,
            log=-np.log(chosen.clip(1.0e-14)),
            net=(mass @ margin - margin[index]) ** 2,
            distribution=brier(dp, margin[index].astype(int) + 5),
            counts=brier(counts, (left * 6 + right)[index]),
        )
        if not start:
            val = np.einsum("ij,ij->i", mass, price)
            desc["win"] = (np.where(ready, 0.5 * (val + base), base) - won) ** 2
        return desc

    details = ("joint", "unary", "still") if (not start or s == "strict") else ("joint",)
    if s == "strict" and not start:
        details += TEST
    for key in details:
        a = laws(read(t, s, key, start))
        risk = a["death"]
        pair = a["both"]
        d = grade(a["mass"])
        outcome = np.concatenate([a["cause"].reshape(-1, 10, 12), 1 - risk[..., None]], -1)
        d.update(
            death=avg((risk - v["death"]) ** 2, live),
            late=avg((a["late"] - ((t["dt"] >= 80) & (t["dt"] <= 128))) ** 2, original),
            who=avg(brier(outcome, who), live),
            turn=avg(brier(a["onset"], turn), live),
            both=avg((pair - v["both"][:, :25]) ** 2, duel[:, :25]),
            link=avg((a["link"].sum(2) - v["returned"]) ** 2, duel),
            linklate=avg((a["link"][:, :, 1] - (v["lag"] == 1)) ** 2, duel),
            hurt=avg((a["damage"].sum(2) - (u["duel"][:, REV] <= 128)) ** 2, duel),
        )
        loss[key] = d
        if key == "joint":
            prop = product(risk)
            np.testing.assert_allclose(prop @ SETS.astype(float), risk, atol=2.0e-6)
            loss["same"] = grade(prop)
            independent = risk[:, V[:25]] * risk[:, K[:25]]
            loss["same"]["both"] = avg((independent - v["both"][:, :25]) ** 2, duel[:, :25])
            loss["binary"] = dict(
                link=avg((a["direct"].sum(2) - v["returned"]) ** 2, duel),
                linklate=avg((a["direct"][:, :, 1] - (v["lag"] == 1)) ** 2, duel),
            )
    if not start:
        old = oldlaws(t, oldread(t, s, "graph"))
        loss["ulmus"] = grade(product(old["death"]))
        loss["ulmus"]["death"] = avg((old["death"] - v["death"]) ** 2, live)
    return loss


def main():
    start = "--impact" in sys.argv
    with np.load(FILE) as f:
        t = dict(f)
    if start:
        t = align(t)
    with np.load(START if start else BANK) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    d = development()[0]
    r = t["r"]
    k = np.arange(len(r))
    rows = []
    for s in (*SPLITS, "clean"):
        losses = scoring(t, u, h, s, start)
        if start:
            later = laws(read(t, s, "joint"))
            present = t["alive"][:, :, 0]
            dead = (t["dt"] >= 80) & (t["dt"] <= 128)
            a = ((later["late"] - dead) ** 2 * present).sum(1) / present.sum(1).clip(1)
            losses["update"] = dict(late=a)
        ready = t["alive"][:, :, 2].any(1)
        for scope, ids in dict(all=k, first=first(r, t["clock"], -k)).items():
            if s == "clean":
                ids = ids[ready[ids]]
            active = ids[ready[ids]]
            stats = {b: bootstrap(d, r[ix]) for b, ix in [(True, active), (False, ids)]}
            for ref, terms in losses.items():
                if ref == "joint":
                    continue
                if scope == "first" and ref not in ("same", "unary", "binary", "half", "update"):
                    continue
                for task, b in terms.items():
                    a = losses["joint"][task]
                    personal = task in ("death", "who", "turn", "both", "link", "linklate", "hurt")
                    ix = active if personal else ids
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            target=task,
                            model="impact" if start else "joint",
                            ref=ref,
                            n=len(ix),
                            score=a[ix].mean(),
                            base=b[ix].mean(),
                            **stats[personal]((b - a)[ix]),
                        )
                    )
        print(s, losses["joint"]["sets"].mean(), losses["same"]["sets"].mean(), flush=True)
    name = "viburnumimpact" if start else "viburnumscore"
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
