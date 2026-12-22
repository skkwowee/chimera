"""Beryl. Summed Brier on the integrated quiet opening and exchange.

Same requires the opening to lead to the same opponent at +33..128.
Score estimated screen direction as well as the opponent. Reverse
only changes projected motion and is compared against Pivot.
"""

import numpy as np
import pandas as pd
from berylopen16 import BANK as WINDOW
from berylscore16 import OUT, SPLITS, development, load, read, targets
from berylwindow16 import path
from yarrowcompare16 import compact
from yarrowcompare16 import unpack as base
from yarrowscore16 import bootstrap, groups, truth
from yarrowscore16 import read as earlier

MAIN = ("pivot", "static", "direct")


def unpack(p):
    result = base(p)
    result["any"] = result["late"] + result["early"]
    return result


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        look = f["clean"]
    rows = []
    for s in SPLITS:
        bank = {}
        for k in MAIN:
            i, p, _ = read(z, s, k)
            bank[k] = unpack(compact(p))
        if s == "strict":
            u, v, _ = earlier(z, s, "reverse", path)
            np.testing.assert_array_equal(u, i)
            bank["reverse"] = unpack(compact(v))
        for k in ("window", "separate"):
            with np.load(path(s, k)) as f:
                np.testing.assert_array_equal(i, f["idx"])
                np.testing.assert_array_equal(z["kills"][i], f["kills"])
                raw = f["pred"][:, :1620].reshape(-1, 10, 162)
            bank[k] = unpack(raw)
            assert np.all(bank[k]["same"] <= bank[k]["seen"] + 1.0e-6)
            assert np.all(bank[k]["same"].sum(2) <= bank[k]["late"].sum(2) + 1.0e-6)
        y = compact(np.eye(283, dtype="f")[truth(z, t, i)])
        eye = np.eye(11)[look[i]] * (1 - y[:, :, :70].sum(2, keepdims=True))
        same = eye[:, :, :10] * np.tile(unpack(y)["opponent"], (1, 1, 2))
        actual = unpack(np.concatenate([y, eye, same], 2))
        for scope, live in groups(z, i).items():
            if scope not in ("all", "visible", "hidden", "still"):
                continue
            g = np.flatnonzero(live.any(1))
            weights = live[g] / live[g].sum(1)[:, None]
            stat = bootstrap(d, z["r"][i[g]])
            for ref in bank:
                if ref == "window":
                    continue
                model = "pivot" if ref == "reverse" else "window"
                for task in bank[ref]:

                    def score(name, task=task, g=g, weights=weights, bank=bank, actual=actual):
                        delta = (bank[name][task][g] - actual[task][g]).reshape(len(g), 10, -1)
                        return (weights * ((delta**2).sum(2) + delta.sum(2) ** 2)).sum(1)

                    a, b = score(ref), score(model)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(g),
                            players=live.sum(),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "berylcompare.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='separate' and task in ['same','eye','late']").to_string(index=False))


if __name__ == "__main__":
    main()
