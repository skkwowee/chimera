"""Dahlia. Summed Brier at two development landmarks.

Strict comparison of Chain vs Parallel after a kill and Fresh vs Stale
16 ticks later on the 101-state next kill forecast. Each comparison
uses the same examples. Equal mass per clock. Secondary panels use the
first eligible clock in each round, planted status and transfer to Aster
clocks. On the late panel the clock restarts at the update for damage.
A qualifying trade or repeat for the original killer may follow other
kills. Remaining tasks focus on the first opposing gun death anywhere.
Series bootstrap intervals use the fixed forecasts.
"""

import numpy as np
import pandas as pd
from camelliacue16 import data, match, opportunity
from cedarview16 import first
from dahlianet16 import MAIN, OUT, SPLITS, TEST, K, V, load, path
from dahliaupdate16 import MAIN as REFRESH
from dahliaupdate16 import TEST as ALT
from dahliaupdate16 import path as later
from dahliaupdate16 import update
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, key, source=path):
    with np.load(source(s, key)) as f:
        idx = f["idx"]
        np.testing.assert_array_equal(z["kills"][idx], f["kills"])
        np.testing.assert_array_equal(idx, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        q = f["pred"].astype(float)
    return idx, dict(
        hp=q[:, :101], kill=q[:, 101:202], personal=q[:, 202:303], units=q[:, 303:333].reshape(-1, 10, 3), win=q[:, -1]
    )


def grade(z, idx, q):
    def brier(x, y):
        return 1 + np.einsum("ij,ij->i", x, x) - 2 * x[np.arange(len(x)), y]

    def reduce(x, y):
        return brier(np.c_[x, 1 - x.sum(1)], y)

    hp, k, u = z["marks"][idx].T
    hero = z["i"][idx]
    first = q["kill"][:, :100].reshape(-1, 2, 50)
    e = first.sum(1)
    own = q["personal"][:, :100].reshape(-1, 2, 50).sum(1)
    by = own.reshape(-1, 10, 5).sum(2)
    on = own.reshape(-1, 2, 5, 5).sum(2)[:, ::-1].reshape(-1, 10)
    victim = (k < 100) & (K[k % 50] == hero)
    scorer = (k < 100) & (V[k % 50] == hero)
    name = V[k % 50]
    enemy = K[k % 50]
    paid = (u < 100) & (K[u % 50] == hero)
    again = (u < 100) & (V[u % 50] == hero)
    alive = z["live"][idx]

    def person(a, j):
        return ((q["units"][:, :, j] - (z[a][idx] <= 128)) ** 2 * alive).sum(1) / alive.sum(1)

    here = np.arange(len(idx))
    return dict(
        full=brier(q["kill"], k),
        hp=brier(q["hp"], hp),
        personal=brier(q["personal"], u),
        directed=reduce(e, np.where(k < 100, k % 50, 50)),
        late=reduce(first[:, 1], np.where((k >= 50) & (k < 100), k - 50, 50)),
        source=reduce(e.reshape(-1, 10, 5).sum(2), np.where(k < 100, name, 10)),
        target=reduce(e.reshape(-1, 2, 5, 5).sum(2)[:, ::-1].reshape(-1, 10), np.where(k < 100, enemy, 10)),
        side=reduce(e.reshape(-1, 2, 25).sum(2), np.where(k < 100, name // 5, 2)),
        contact=(e.sum(1) - (k < 100)) ** 2,
        elsewhere=((e * ((hero[:, None] != V) & (hero[:, None] != K))).sum(1) - ((k < 100) & ~victim & ~scorer)) ** 2,
        next_trade=((e * (hero[:, None] == K)).sum(1) - victim) ** 2,
        next_repeat=((e * (hero[:, None] == V)).sum(1) - scorer) ** 2,
        trade=(on[here, hero] - paid) ** 2,
        repeat=(by[here, hero] - again) ** 2,
        delayed=reduce(q["personal"][:, 50:100], np.where((u >= 50) & (u < 100), u - 50, 50)),
        injured=person("first", 0),
        frag=person("frag", 1),
        lost=person("lost", 2),
        win=(q["win"] - z["frame"].win.to_numpy()[idx]) ** 2,
    )


def panels(z, late, rows):
    d = development()[0]
    if late:
        keys, extra, source = REFRESH, ALT, later
    else:
        keys, extra, source = MAIN, TEST, path
        t = data()
        ix = match(z, t, opportunity(t, 0))
        anchor = np.zeros(len(z["r"]), bool)
        anchor[ix] = True
    for s in SPLITS:
        idx, p = read(z, s, keys[0], source)
        a = grade(z, idx, p)
        r = z["r"][idx]
        j = np.arange(len(idx))
        group = dict(all=j, first=first(r, z["tick"][idx], -idx), plant=j[z["plant"][idx]], pre=j[~z["plant"][idx]])
        if not late:
            group["aster"] = j[anchor[idx]]
        total = group.get("aster", [])
        if not late and s == "strict":
            assert len(total) == 2209
        stats = {k: bootstrap(d, r[i]) for k, i in group.items()}
        for key in keys[1:] + (extra if s == "strict" else ()):
            b = grade(z, idx, read(z, s, key, source)[1])
            for name, i in group.items():
                if name != "all" and key not in keys[1:]:
                    continue
                for task, value in a.items():
                    if name != "all" and task not in (
                        "full",
                        "personal",
                        "directed",
                        "hp",
                        "late",
                        "trade",
                        "repeat",
                        "win",
                        "delayed",
                    ):
                        continue
                    base = b[task][i]
                    score = value[i]
                    rows.append(
                        dict(
                            age=int(late) * 16,
                            split=s,
                            scope=name,
                            ref=key,
                            task=task,
                            n=len(i),
                            base=base.mean(),
                            score=score.mean(),
                            **stats[name](base - score),
                        )
                    )
                    if name == "all" and task == "full":
                        print(late, s, key, score.mean(), base.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    rows = []
    panels(load(), False, rows)
    panels(update(), True, rows)
    pd.DataFrame(rows).to_csv(OUT / "dahliascore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
