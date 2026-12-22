"""Sapphire. Which side goes ahead given a projected second change?

At each one-player advantage, hypothesize each opposing gun kill.
Mask the potential victim and separately measure the response
against that attacker and remaining opposing players. Train only
on named initial pairs with a next change at training clocks.
At inference integrate every possible name, preserve all Relay
probabilities of no drop, no further change, and unnamed outcomes.
Only the conditional direction of a subsequent lead changes.
Compare held predictions on every clock and, diagnostically, on
actual decisive continuations. Exploratory, development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from inletrole16 import fit
from rubybank16 import BANK
from sapphirescore16 import OUT, SPLITS, bootstrap, collapse, development, load, read, targets, truth, unpack
from scipy.special import expit


def features(z, j):
    n = len(j)
    h = z["i"][j] // 5
    v = h[:, None] * 5 + np.arange(5)
    k = (1 - h[:, None]) * 5 + np.arange(5)
    r = np.arange(n)
    x = z["x"][j, 1]
    m = z["live"][j]

    def aggregate(slot, f):
        return f[r[:, None], slot] * m[r[:, None], slot]

    parts = []
    for f in (x[:, :, 5] / 100, x[:, :, 7] / 5000, (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0), m):
        a, b = aggregate(v, f), aggregate(k, f)
        diff = a.sum(1, keepdims=True) - a - b.sum(1, keepdims=True)
        parts.extend([np.broadcast_to(diff[:, :, None], (n, 5, 5)), np.broadcast_to(b[:, None], (n, 5, 5))])
    stock = np.stack(parts, -1)
    with np.load(BANK) as file:
        np.testing.assert_array_equal(file["kills"], z["kills"])
        rays = file["edges"][j]

    def summaries(keys):
        q = rays[:, :, keys].max(2)
        left = q[r[:, None, None], v[:, :, None] * 5 + k[:, None, :] % 5]
        right = q[r[:, None, None], k[:, None, :] * 5 + v[:, :, None] % 5]
        safe = []
        for a in (left, right, left - right):
            other = a.sum(1, keepdims=True) - a
            safe.extend([other, np.broadcast_to(other.sum(2, keepdims=True), other.shape)])
        return np.concatenate(safe, -1)

    static = summaries([0])
    motion = summaries([1, 2, 3, 4])
    alt = rotate(m)[r[:, None], k] % 5
    shifted = motion[r[:, None, None], np.arange(5)[None, :, None], alt[:, None, :]]
    return dict(
        stock=stock,
        static=np.concatenate((stock, static), -1),
        motion=np.concatenate((stock, static, motion), -1),
        wrong=np.concatenate((stock, static, shifted), -1),
        reverse=np.concatenate((stock, static, summaries([5, 6, 7, 8])), -1),
    )


def main():
    z, _ = load()
    t = targets(z)
    j = np.flatnonzero(t["ahead"])
    x = features(z, j)
    y = truth(z, t, j)
    ok = y["through"] | y["back"]
    known = ok & (t["source"][j] < 10)
    d = development()[0]
    rows = []
    for s in SPLITS:
        i, q, _ = read(z, s, "relay")
        keep = z["test"][s][:, j].any(0)
        ix = j[keep]
        g = np.flatnonzero(t["ahead"][i])
        np.testing.assert_array_equal(i[g], ix)
        p = collapse(z, ix, unpack(q[g])).sum(1).astype(float)
        back = p[..., 1:3].sum(3)
        active = back + p[..., 3]
        base = back.sum((1, 2))
        change = active.sum((1, 2))
        law = {"relay": base}
        for name, mat in x.items():
            cond = np.zeros((len(j), 5, 5))
            for tr, te in zip(z["train"][s], z["test"][s], strict=True):
                train = np.flatnonzero(tr[j] & known)
                held = te[j]
                if not held.any():
                    continue
                a = mat[train, t["victim"][j[train]] % 5, t["source"][j[train]] % 5]
                mu, sd = a.mean(0), a.std(0).clip(0.08)
                b = fit(np.c_[np.ones(len(a)), (a - mu) / sd], y["back"][train].astype(float), 80)
                cond[held] = expit(b[0] + ((mat[held] - mu) / sd).clip(-6, 6) @ b[1:])
            val = (cond[keep] * active[:, :, :5]).sum((1, 2)) + back[:, :, 5].sum(1)
            law[name] = val
            law["mix_" + name] = (base + val) / 2
        true = y["back"][keep]
        for task, where in dict(direction=ok[keep], path=np.ones_like(true)).items():
            stat = bootstrap(d, z["r"][ix[where]])

            def score(q, task=task, change=change, true=true, keep=keep):
                if task == "direction":
                    return (q / change - true) ** 2
                return (q - true) ** 2 + (change - q - y["through"][keep]) ** 2

            for name, q in law.items():
                if name == "relay":
                    continue
                for ref in ["relay", "static", "wrong", "reverse"] if name == "motion" else ["relay"]:
                    a = score(law[ref])[where]
                    b = score(q)[where]
                    rows.append(
                        dict(
                            split=s,
                            task=task,
                            ref=ref,
                            model=name,
                            n=len(b),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sapphireside.csv", index=False, float_format="%.10f")
    print(df.query("task=='direction' and model=='motion' and ref=='relay'").to_string(index=False))


if __name__ == "__main__":
    main()
