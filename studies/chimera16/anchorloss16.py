"""Preplant roster at an upcoming plant or at the live +15s checkpoint.

Pool living players in separate branch-specific linear probability
regressions. Accumulate normal equations within each series and map,
then take only training blocks per split. Clamp death probabilities
and disallow loss of the last player in a nonterminal branch. Reassign
motion and targeting cues among living teammates. The prior control
uses one-second-old movement and cue histories. The new features use
no future observations. Observed branch selects only which label to
fit and which conditional task to score. Retain both predictions.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from volleyfirst16 import folds


def features(g):
    l = g["live"]
    n = len(l)
    j = np.arange(n)[:, None]
    side = np.broadcast_to(np.arange(10) // 5, l.shape)

    def pool(x):
        return group(l * x)[j, side]

    def best(x):
        return x.reshape(n, 10, 5).max(2)

    def block(*vals):
        return np.stack(np.broadcast_arrays(*vals), axis=2).astype("f")

    count = pool(l)
    hp = g["health"]
    gear = g["gear"]
    carrier = g["carrier"]
    other = 1 - side
    totals = group(l)
    ct = totals[j, other]
    size = block(
        l,
        side,
        count,
        ct,
        hp,
        gear,
        pool(hp),
        pool(gear),
        group(l * hp)[j, other],
        group(l * gear)[j, other],
        carrier,
        carrier.any(1)[:, None],
        g["clock"][:, None] / 100,
        np.exp((g["clock"][:, None] - 115) / 20),
    )
    with np.load(OUT / "edgeboard-local.npz") as z:
        np.testing.assert_array_equal(g["r"], z["r"])
        x = z["state"]
        f = z["forward"]
        a = z["side"]
        visible = best(x[:, :, 10] * x[:, :, 17])
        risk = best(x[:, :, 10] * x[:, :, 17] * x[:, :, 3])
        proximity = best(x[:, :, 0])
        rich = block(
            best(x[:, :, 16]),
            best(x[:, :, 24]),
            best(x[:, :, 9]),
            visible,
            risk,
            best(x[:, :, 13]),
            best(x[:, :, 3] * x[:, :, 0]),
            best(x[:, :, 2] * x[:, :, 0]),
            best(f[:, :, 0]),
            best(f[:, :, 4]),
            best(a[:, :, 0]),
            best(a[:, :, 1]),
            risk * (1 - hp),
            pool(risk),
            pool(visible),
        )
    dist = g["route"][:, 0]
    reach = np.exp(-dist / 900)
    bomb = (dist * carrier).sum(1)[:, None]
    geo = block(
        reach,
        reach * side,
        np.exp(-g["route"][:, 1] / 900),
        pool(reach),
        group(l * reach)[j, other],
        proximity,
        proximity**2,
        proximity * hp,
        pool(proximity),
        np.exp(-bomb / 700),
        np.exp(-bomb / 700) * side,
        proximity * np.exp(-bomb / 700),
        g["confidence"].reshape(n, 1),
    )

    def motion(i):
        step = g["step"][:, 0, i]
        stride = g["stride"][:, 2 * i : 2 * i + 2].mean(1)
        return block(
            step,
            stride,
            step * proximity,
            stride * proximity,
            pool(step),
            step * reach,
            g["align"][:, 0, :, 0 if i else 2],
        )

    def cues(i):
        return g["signals"][:, i].astype("f")

    move = motion(1)
    curr = cues(1)
    blocks = [
        size,
        geo,
        move,
        rich,
        curr,
        motion(0),
        cues(0),
        move[j, g["peer"]],
        rich[j, g["peer"]],
        curr[j, g["peer"]],
    ]
    loc = np.cumsum([0] + [x.shape[2] for x in blocks])

    def idx(*k):
        return np.concatenate([np.arange(loc[i], loc[i + 1]) for i in k])

    keys = dict(
        roster=idx(0),
        place=idx(0, 1),
        move=idx(0, 1, 2),
        view=idx(0, 1, 2, 3),
        full=idx(0, 1, 2, 3, 4),
        old=idx(0, 1, 5, 3, 6),
        wrong=idx(0, 1, 7, 8, 9),
        peer=idx(0, 1, 2, 3, 9),
    )
    return np.concatenate(blocks, axis=2), keys, count


def grams(d, x, z):
    # A block must be wholly inside or outside training in every split.
    code = d.iloc[z["r"]].groupby(["series", "map"]).ngroup().to_numpy()
    first = np.unique(code, return_index=True)[1]
    gram = np.zeros((len(first), 2, x.shape[2] + 1, x.shape[2] + 1))
    for j in range(len(first)):
        for k in range(2):
            valid = (code == j) & z["valid"] & (z["plant"] == k)
            m = z["before"] & valid[:, None]
            v = np.c_[x[m].astype(float), ~z["alive"][m]]
            gram[j, k] = v.T @ v
    return code, first, gram


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = labels()
    r = z["r"]
    g, _ = data()
    np.testing.assert_array_equal(r, g["r"])
    x, keys, size = features(g)
    assert np.isfinite(x).all()
    eligible = z["before"] & (size > 1)
    code, first, gram = grams(d, x, z)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        keep = list(keys) if split == "strict" else ["roster", "place", "full", "wrong"]
        pred = {k: np.zeros((use.sum(), 2, 10)) for k in keep}
        for a, b in groups:
            np.testing.assert_array_equal(a, a[first][code])
            m = gram[a[first]].sum(0)
            beta = np.zeros((x.shape[2], 2 * len(keep)))
            for j, k in enumerate(keep):
                ix = keys[k]
                mat = m[:, ix][:, :, ix] + np.eye(len(ix)) * 20
                beta[ix, 2 * j : 2 * j + 2] = np.linalg.solve(mat, m[:, ix, -1:]).squeeze(2).T
            p = (x[b] @ beta).clip(0.001, 0.98) * eligible[b, :, None]
            for j, k in enumerate(keep):
                pred[k][b[use]] = p[:, :, 2 * j : 2 * j + 2].transpose(0, 2, 1)
        np.savez(OUT / f"anchorloss-{split}-local.npz", r=r[use], **pred)
        for j, scope in enumerate(["continue", "plant"]):
            mask = use & z["valid"] & (z["plant"] == j)
            live = z["before"][mask]
            w = live.sum(1) / live.sum()
            loss = z["alive"][mask] ^ live
            bank = {k: v[mask[use], j] for k, v in pred.items()}
            for k in keep:
                if k == "full":
                    continue

                def err(p, loss=loss, live=live):
                    return ((p - loss) ** 2).sum(1) / live.sum(1)

                base = err(bank[k])
                out = err(bank["full"])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=k,
                        n=mask.sum(),
                        players=live.sum(),
                        rate=loss.sum() / live.sum(),
                        forecast=bank["full"].sum() / live.sum(),
                        base=w @ base,
                        brier=w @ out,
                        gain=w @ (base - out),
                        **compare(d.iloc[r[mask]], base - out, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorloss.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :10].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
