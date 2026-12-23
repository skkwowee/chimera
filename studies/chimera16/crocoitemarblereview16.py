"""One defender call per opening, based only on available inputs.
Lead is to the sampled outcome, not the time the player started moving."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitemarbleface16 import FILE, GRID, development, sample


def masks(z, a, b):
    s = a["s"]
    q, w = a["q"], a["w"]
    x = z["x"][s[q], 8, w, :3]
    speed = np.linalg.norm(x - z["x"][s[q], 6, w, :3], axis=1)
    d = b["dist"][q, :, w]
    far = d[:, 3].argmax(1)
    step = np.take_along_axis(d[:, 1] - d[:, 3], far[:, None], axis=1)[:, 0]
    ct = w >= 5
    return dict(
        defense=ct,
        stationary=ct & (speed < 15),
        running=ct & (speed >= 40),
        flat=ct & (step <= 0),
        remote=ct & (a["seen"] == 0) & (z["p"][s[q]] != w) & (a["near"][:, 0] < 900),
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    tests = []
    with np.load(FILE) as a, np.load(GRID) as b:
        s = a["s"]
        np.testing.assert_array_equal(s, b["s"])
        conditions = masks(z, a, b)
        q, w = a["q"], a["w"]
        groups = units(dict(r=z["r"][s]), q, conditions)
        for split in ("strict", "teams", "maps"):
            preds = {k: a[split + "_" + k] for k in ("face", "base", "line", "walk", "view", "wrongview")}
            costs = {k: (p[:, :4].astype(float) - a["y"][:, :4]) ** 2 for k, p in preds.items()}
            score(tests, d, groups, split, "heading", costs, ["two", "three", "five", "cross"], "face")
            for name, mask in conditions.items():
                for k in ("face", "base"):
                    for h, sec in ((0, 2), (2, 5)):
                        p = preds[k][:, h]
                        ids = np.flatnonzero(mask)
                        order = ids[np.lexsort((-p[ids], q[ids]))]
                        top = order[np.unique(q[order], return_index=True)[1]]
                        for cut in (0.35, 0.5, 0.65, 0.8):
                            j = top[p[top] >= cut]
                            if not len(j):
                                continue
                            hit = a["y"][j, h] > 0
                            rows.append(
                                dict(
                                    split=split,
                                    scope=name,
                                    model=k,
                                    seconds=sec,
                                    cut=cut,
                                    eligible=len(top),
                                    alerts=len(j),
                                    coverage=len(j) / len(s),
                                    precision=hit.mean(),
                                    forecast=p[j].mean(),
                                    false_alarms=(~hit).sum(),
                                    cross_by_five=a["y"][j, 3].mean(),
                                    death_by_five=a["y"][j, 4].mean(),
                                )
                            )
                            if (name, split, sec, cut, k) == ("defense", "strict", 5, 0.65, "face"):
                                for subset in (j[hit], j[~hit]):
                                    if len(subset):
                                        i = subset[0]
                                        u = s[q[i]]
                                        print(
                                            d.iloc[z["r"][u]][["map", "round"]].to_dict(),
                                            z["t"][u] + 32,
                                            w[i],
                                            p[i],
                                            a["y"][i],
                                            a["near"][i],
                                        )
    for rows_, suffix in ((rows, "review"), (tests, "slice")):
        pd.DataFrame(rows_).to_csv(OUT / ("crocoitemarble" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
