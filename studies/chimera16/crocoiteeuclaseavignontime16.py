"""Split the nonzero Arles count distribution by predicted window and reweight with the new clock."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesbridge16 import bank, branch, empirical, losses
from crocoiteeuclasearlesfit16 import path
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclaseavignonnet16 import cache, data, folds, read, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    size = len(src)
    r = n["r"]
    dt = a["dt"][:size]
    clock = read("hazard", cache)
    pack = bank()
    z = shares()
    parts = correction()
    price = read("price", wane)
    bridge = read("bridge", path)
    y = read("price", path)["y"]
    count = f["live"].reshape(-1, 2, 5).sum(2)
    obs = losses(f, 128) @ np.array([3, 1])
    category = np.where(a["yes"], 1 + 4 * (a["dt"] > 32) + 2 * (a["victim"] >= 5) + (a["reply"] <= 128), 0)[:size]
    rows = []
    for k, tr, te in folds(b, src):
        t = empirical(tr, te, r, count, obs, category)
        _, q, p, rate = next(v for v in scenarios(a, k, pack, z) if v[0] == "diagonal")
        probs = branch(a, q, p, rate, size)
        old = bridge[k + "diagonal"]
        direct = bridge[k + "cant"]
        np.testing.assert_allclose((probs[:, :, None] * t).sum(1), old, atol=1e-8)
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        early = probs[:, 1:5].sum(1)
        later = probs[:, 5:].sum(1)
        event = early + later
        earlyfrac = early / event
        fixed = probs[:, 0, None] * t[:, 0]

        def blend(freq, ratio, fixed=fixed, t=t, probs=probs, later=later, early=early, event=event):
            part = (probs[:, 1:5, None] * t[:, 1:5]).sum(1) * (ratio / early)[:, None] + (
                probs[:, 5:, None] * t[:, 5:]
            ).sum(1) * ((1 - ratio) / later)[:, None]
            x = fixed + part * event[:, None]
            x[:, 1:] *= (freq / x[:, 1:].sum(1))[:, None]
            x[:, 0] = 1 - freq
            np.testing.assert_allclose(x.sum(1), 1, atol=1e-7)
            return x

        vals = {}
        time = {}
        for tag, idx in [("two", 1), ("four", 2), ("even", 3)]:
            net = clock[k + tag][:size].astype(float)
            freq = (1 - old[:, 0] + net[:, 0]) / 2
            ratio = net[:, idx] / np.maximum(1e-9, net[:, 0])
            for suffix, x in [
                ("mass", blend(freq, earlyfrac)),
                ("time", blend(freq, (earlyfrac + ratio) / 2)),
                ("raw", blend(freq, ratio)),
                ("flip", blend(freq, 1 - ratio)),
            ]:
                vals[tag + suffix] = x
            time[tag] = np.c_[
                (net[:, idx] - (dt <= 32)) ** 2, (net[:, 0] - net[:, idx] - ((dt > 32) & (dt <= 128))) ** 2
            ]
        vals["arles"] = old
        vals["cant"] = direct
        score = {}
        for tag, x in vals.items():
            diff = x - np.eye(9)[obs]
            value = ((x - direct) * cost).sum(1)
            score[tag] = np.c_[(diff**2).sum(1), (apply(delta + value) - y) ** 2, (apply(delta + value / 2) - y) ** 2]
        tests = [
            (tag + "time", ref)
            for tag in ["two", "four", "even"]
            for ref in ["arles", "cant", tag + "flip", tag + "mass", tag + "raw"]
        ]
        compare(rows, d, r, y >= 0, 0, "all", k[:-1], score, tests, ["counts", "round", "half"])
        compare(rows, d, r, y >= 0, 0, "clock", k[:-1], time, [("four", "two"), ("four", "even")], ["early", "late"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseavignontime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
