"""Pair the C4 state and player formation without changing their forecasts.

At each pause enumerate the 56 victim sets of the first two gun kills.
For each set use the existing four-state C4 law and per-player chance
of reaching or staying near the current focus site. Share a threshold
within either team with the held weights from bayzone. Treat all other
players as surviving. Collapse recorded numbers to T 0/1/2+ and CT 0/1+.
Use the archive convention of no recorded formation after a team wipe
or after the nominal deadline without a predicted plant.

Fit conditional C4 log odds relative to no access on sampled training
endpoints only, adjusting for clock, formation at cutoff and identities
of the hypothetical victims. Use the fitted formation coefficients as
an association kernel. Balance it on the two forecast distributions
separately for each victim set. A product control breaks only this
association, preserving both marginals even at the deadline. A reversed
control swaps the association for guarded and open access. Development
only. C4 can be at either site. A recorded local count does not imply
a clear line, shared plan or actual perception.
"""

import argparse

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import MASK, grid
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from replymix16 import load
from strandfit16 import SPLITS
from tidepace16 import common
from tideroster16 import LOSS, L, R, table
from volleyfirst16 import folds

GROUP = 2 * L.clip(max=2) + (R > 0)
BITS = (MASK.reshape(56, 2, 5) @ (2 ** np.arange(5))).astype(int)
np.testing.assert_array_equal(LOSS[BITS].reshape(56, 10), MASK)
STACK = np.arange(6) == 4
ATTACK = np.arange(6) >= 4
FREE = np.arange(6) % 2 == 0


def path(s):
    return OUT / f"covejoint-{s}-local.npz"


def get(name, s, r, key):
    with np.load(OUT / f"{name}-{s}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        return z[key].astype(float)


def odds(f, b, form, has, groups, use):
    i = np.arange(len(form))
    code = b["code"]
    x = np.c_[
        f["state"],
        f["route"],
        f["face"],
        f["velocity"],
        f["lane"],
        f["count"][i, code],
        f["names"][i, code],
        2 * np.eye(6)[form],
    ]
    raw = np.full((use.sum(), 4, 6), np.nan)
    y = b["state"]
    for a, v in groups:
        assert not (a & v).any()
        k = np.zeros((4, 6))
        for j in range(1, 4):
            sel = a & has & ((y == 0) | (y == j))
            beta = fitlog(x[sel], (y[sel] == j).astype(float), 1 / 12).coef_[0]
            k[j] = 2 * beta[-6:]
        raw[v[use]] = np.exp(k.clip(-2.5, 2.5))
    assert np.isfinite(raw).all()
    return raw


def couple(bomb, area, kernel, late):
    # Small batches of 56 separate 4 x 6 transportation problems.
    # Matrix scaling plus rounding of the residual to preserve margins.
    u = area
    kt = kernel.swapaxes(1, 2)
    for _ in range(7):
        v = bomb / (u @ kt)
        u = area / (v @ kernel)
    v = bomb / (u @ kt)
    p = kernel[:, None] * u[:, :, None, :] * v[:, :, :, None]
    p *= np.minimum(1, area / p.sum(2).clip(min=1e-60))[:, :, None, :]
    row = (bomb - p.sum(3)).clip(min=0)
    col = (area - p.sum(2)).clip(min=0)
    p += row[:, :, :, None] * (col / col.sum(2, keepdims=True).clip(min=1e-60))[:, :, None, :]
    np.testing.assert_allclose(p.sum(3), bomb, atol=1e-8)
    np.testing.assert_allclose(p.sum(2), area, atol=1e-8)
    if late.any():
        p[late, :, :3] = 0
        p[late, :, :3, 0] = bomb[late, :, :3]
        p[late, :, 3] = area[late] * bomb[late, :, 3, None]
    return p


def formation(x, w, live):
    def side(j):
        v = x[:, 5 * j : 5 * j + 5]
        a = table(v)
        p = a + w[:, j, None, None] * (common(v) - a)
        return p[:, BITS[:, j]]

    a, b = side(0), side(1)
    t = np.stack([a[:, :, 0], a[:, :, 1], a[:, :, 2:].sum(2)], 2)
    ct = np.stack([b[:, :, 0], b[:, :, 1:].sum(2)], 2)
    p = (t[:, :, :, None] * ct[:, :, None, :]).reshape(len(x), 56, 6)
    gone = (live.reshape(-1, 2, 5).sum(2)[:, None, :] <= MASK.reshape(56, 2, 5).sum(2)).any(2)
    p[gone] = np.eye(6)[0]
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-8)
    return p


def summarize(h, p):
    return np.einsum("ij,ijkm->ikm", h, p)


def build(s):
    d = development()[0]
    g, t = data()
    b = grid()
    f = fields()
    r = g["r"]
    for z in (b, t, f):
        np.testing.assert_array_equal(r, z["r"])
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    loc = r[use]
    form = GROUP[get("baymix", "strict", r, "y").astype(int)]
    k = odds(f, b, form, t["after"] >= 0, groups, use)
    del f
    player = load("bayzone", s, loc)
    h = get("breachgrid", s, loc, "pressure")
    bomb = get("breachflow", s, loc, "table")
    bomb /= bomb.sum(2, keepdims=True)
    live = g["live"][use]
    late = g["clock"][use] >= 110
    out = {}
    local = np.empty((len(loc), 56, 6), dtype="f")
    for start in range(0, len(loc), 420):
        j = slice(start, start + 420)
        kernel = k[j]
        own = player["full"][j]
        wrong = np.take_along_axis(own, g["peer"][use][j], axis=1)

        def save(name, p, j=j):
            out.setdefault(name, np.empty((len(loc), 4, 6)))[j] = summarize(h[j], p)

        for name, x in dict(full=own, rotate=wrong, stale=player["stale"][j], solo=player["own"][j]).items():
            a = formation(x, player["learn"][j], live[j])
            p = couple(bomb[j], a, kernel, late[j])
            save(name, p)
            if name == "full":
                local[j] = a
                size = p.sum(2)
                save("product", bomb[j, :, :, None] * size[:, :, None, :])
                save("reverse", couple(bomb[j], a, kernel[:, [0, 2, 1, 3]], late[j]))
    for name, q in out.items():
        np.testing.assert_allclose(q.sum(2), out["full"].sum(2), atol=1e-8)
        assert q.min() > -1e-8
        if name in ["reverse", "product"]:
            np.testing.assert_allclose(q.sum(1), out["full"].sum(1), atol=1e-8)
    out["separate"] = out["full"].sum(2)[:, :, None] * out["full"].sum(1)[:, None, :]
    out["bay"] = out["full"].sum(2)[:, :, None] * (get("baymix", s, loc, "learn") @ np.eye(6)[GROUP])[:, None, :]
    np.savez(path(s), r=loc, local=local, kernel=k, **out)


def score():
    d = development()[0]
    g, t = data()
    b = grid()
    y = GROUP[get("baymix", "strict", g["r"], "y").astype(int)]
    near = np.arange(4) > 0
    open_ = np.arange(4) >= 2
    tasks = dict(
        joint=np.eye(24),
        formation=np.tile(np.eye(6), (4, 1)),
        stack=np.tile(STACK, (4, 1)).reshape(24, 1),
        guarded=((np.arange(4) == 1)[:, None] & ATTACK).reshape(24, 1),
        support=(near[:, None] & ATTACK).reshape(24, 1),
        clear=(open_[:, None] & STACK).reshape(24, 1),
    )
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as z:
            r = z["r"]
            bank = {k: z[k].reshape(len(r), 24) for k in z.files if k not in ["r", "local", "kernel"]}
        ix = np.searchsorted(g["r"], r)
        truth = np.eye(24)[6 * b["state"][ix] + y[ix]]
        for scope, m in dict(
            all=r >= 0, observed=t["after"][ix] >= 0, late=g["clock"][ix] >= 75, near=b["already"][ix]
        ).items():
            if s != "strict" and scope != "all":
                continue
            frame = d.iloc[r[m]]
            w = np.ones(len(frame)) / len(frame)
            for task, F in tasks.items():
                if scope != "all" and task not in ["joint", "clear"]:
                    continue
                true = truth[m] @ F
                pred = {k: p[m] @ F for k, p in bank.items()}
                err = {k: ((p - true) ** 2).sum(1) for k, p in pred.items()}
                for ref, v in err.items():
                    if ref == "full" or (task in ["formation", "stack"] and ref in ["reverse", "product", "separate"]):
                        continue
                    if scope != "all" and ref not in ["product", "bay", "rotate"]:
                        continue
                    diff = v - err["full"]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=len(frame),
                            base=w @ v,
                            brier=w @ err["full"],
                            gain=w @ diff,
                            actual=true[:, 0].mean(),
                            forecast=pred["full"][:, 0].mean(),
                            prior=pred[ref][:, 0].mean(),
                            **compare(frame, diff, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "covejoint.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all' and (task=='joint' or ref=='product')")[
            ["task", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
