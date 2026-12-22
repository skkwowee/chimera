"""Yarrow. Score the predicted visual opening and resulting contact.
Early injury has priority over a later screen. Same requires late HP
involving the same opponent on a predicted screen at the intermediate
tick. Include the orientation of that screen in scoring. Compare the
full late contact marginal with turn mediation and direct forecasts.
"""

import numpy as np
import pandas as pd
from yarrowscore16 import MAIN, OUT, SPLITS, bootstrap, development, groups, load, read, split, targets, truth
from yarrowwindow16 import WINDOW, path


def compact(p):
    a, b, c = split(p)
    late = b.sum(2)
    return np.concatenate([a.reshape(len(a), 10, 70), late.reshape(len(a), 10, 70), c.sum(2, keepdims=True)], 2)


def unpack(p):
    tail = p[:, :, 70:140].reshape(-1, 10, 2, 5, 7)
    out = dict(
        late=p[:, :, 70:140],
        early=p[:, :, :70],
        convert=tail[..., 2:].sum(4),
        safe=tail[..., 4],
        trade=tail[..., 6],
        direction=tail.sum((3, 4)),
        opponent=tail.sum((2, 4)),
    )
    if p.shape[-1] > 141:
        out.update(eye=p[:, :, 141:152], same=p[:, :, 152:], seen=p[:, :, 141:151])
    return out


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        look = f["target"]
    rows = []
    for s in SPLITS:
        bank = {}
        for k in MAIN:
            i, p, _ = read(z, s, k)
            bank[k] = unpack(compact(p))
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
            for ref in (*MAIN, "separate"):
                for task in bank[ref]:

                    def score(name, task=task, g=g, weights=weights, bank=bank, actual=actual):
                        delta = (bank[name][task][g] - actual[task][g]).reshape(len(g), 10, -1)
                        return (weights * ((delta**2).sum(2) + delta.sum(2) ** 2)).sum(1)

                    a, b = score(ref), score("window")
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=len(g),
                            players=live.sum(),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "yarrowcompare.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='separate' and task in ['same','eye','late']").to_string(index=False))


if __name__ == "__main__":
    main()
