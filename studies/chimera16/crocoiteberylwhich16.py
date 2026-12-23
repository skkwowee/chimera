"""Evaluate a prospective exact rapid trader chain with one extra
category for no rapid return. Conditional ranks only diagnose identity."""

import numpy as np
import pandas as pd
from crocoiteberylrank16 import FILE, development, edges, sample
from crocoiteopalpeek16 import FILE as PEEK
from crocoitepinchscore16 import OUT, score, units


def reverse(edge, i, e, ok):
    p, w = edges()
    other = (w[e, None] // 5 * 5 + np.arange(5)) * 5 + p[e, None] % 5
    q = edge[i[:, None], other] * ok
    return q / q.sum(1, keepdims=True).clip(1e-20)


def branches(raw):
    q = raw[:, 52:].reshape(-1, 50, 6)
    return q.sum(2), q[:, :, 1]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PEEK) as b:
        s, i, e, ok, slot = [f[k] for k in ("s", "i", "e", "ok", "slot")]
        np.testing.assert_array_equal(s, b["s"])
        first = b["firstedge"]
        rapid = b["branch"] == 1
        slow = b["branch"] == 2
        pos = np.zeros(len(s), int)
        match = e == first[i]
        pos[i[match]] = np.where(match)[0]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        choice = ok[pos].sum(1) > 1
        plans = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2)), rapid=rapid & choice, slow=slow & choice),
        )
        board = {k: plans[k] for k in ("all", "clear")}
        cond = {k: plans[k] for k in ("rapid", "slow")}
        idx = np.arange(len(s))
        p, w = edges()
        who = (1 - p[first.clip(max=49)] // 5) * 5 + slot
        target = np.eye(10)[who] * rapid[:, None]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            edge, mass = branches(b[key + "split"].astype(float))
            lookup = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            lookup.update(transfer=reverse(edge, i, e, ok), uniform=ok / ok.sum(1, keepdims=True).clip(1))
            lookup["blend"] = (lookup["project"] + lookup["transfer"]) / 2
            costs = {}
            test = {}
            for mode, prob in lookup.items():
                pred = prob[pos]
                test[mode] = np.c_[
                    ((pred - np.eye(5)[slot]) ** 2).sum(1), pred.argmax(1) != slot, -np.log(pred[idx, slot].clip(1e-10))
                ]
                law = np.zeros((len(s), 50, 5))
                law[i, e] = prob * mass[i, e, None]
                miss = 1 - law.sum((1, 2))
                actor = law.reshape(len(s), 2, 5, 5, 5).sum((2, 3))[:, ::-1].reshape(len(s), 10)
                exact = law[idx, first.clip(max=49), slot]
                costs[mode] = np.c_[
                    ((actor - target) ** 2).sum(1) + (miss - (~rapid)) ** 2,
                    (law**2).sum((1, 2)) + rapid - 2 * rapid * exact + (miss - (~rapid)) ** 2,
                ]
            for ref in ("project", "transfer"):
                score(rows, d, cond, split, "conditional", test, ["rank", "error", "log"], ref)
                score(rows, d, board, split, "prospective", costs, ["actor", "chain"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteberylwhich.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
