"""Camellia. Summed Brier, averaged over eligible players at each pause.

Primary measures first firearm injury direction and opponent at +64..192
and six fates by +192, plus null, for live players outside the opening
pair. Compare Chain vs Direct. Flat keeps auxiliary conditional timing.
Secondary tests include first per round and team, map and clean refits.
The conditional scores use actual delayed contacts for diagnosis only.
No validation or confirmation data. Bootstrap over development series
with all estimates fixed.
"""

import numpy as np
import pandas as pd
from asterlife16 import path as life
from camellianet16 import MAIN, SPLITS, TEST, outcomes, path
from camelliapair16 import MAIN as PAIR
from camelliapair16 import TEST as EXTRA
from camelliapair16 import path as second
from gapfresh16 import rotate
from willowfinscore16 import BANK, FILE, OUT, bootstrap, development, first, outside
from xyliascore16 import read as prior


def load():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    return t, b, outcomes(t, b)


def read(t, s, key):
    src = second if key in PAIR + EXTRA else path
    with np.load(src(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(t[k], f[k])
        p = f["pred"]
    q = p[:, 541:].reshape(-1, 10, 3, 10, 6)
    aux = p[:, :540].reshape(-1, 10, 54)
    return dict(
        late=q[:, :, :2].sum(2, dtype=float),
        bands=q[:, :, :2],
        total=q[:, :, 2],
        turn=aux[:, :, 42],
        fall=aux[:, :, 53],
        win=p[:, 540],
    )


def modify(t, s, p, key):
    x = p["late"]
    if key == "opponent":
        rot = np.where(t["live"], rotate(t["live"]), np.arange(10))
        other = (1 - np.arange(10) // 5)[:, None] * 5 + np.arange(10) % 5
        idx = rot[:, other] % 5 + (np.arange(10) // 5) * 5
        return np.take_along_axis(x, idx[..., None], axis=2)
    if key == "separate":
        return x.sum(-2, keepdims=True) * x.sum(-1, keepdims=True) / x.sum((-2, -1), keepdims=True).clip(1e-22)
    if key == "xylia":
        mass = prior(t, s, "both")["hp"][..., 10:20]
        return x / x.sum(-1, keepdims=True).clip(1e-22) * mass[..., None]
    with np.load(life(s, "end")) as f:
        np.testing.assert_array_equal(t["e"], f["e"])
        deaths = f["pred"][:, 541:].reshape(-1, 10, 71)[:, :, :20].reshape(-1, 10, 5, 4)
    opp = (1 - np.arange(10) // 5)[:, None] * 5 + np.arange(10) % 5
    a = deaths[:, opp]
    risk = a.sum(-2) - np.take_along_axis(a, (np.arange(10) % 5)[None, :, None, None, None], 3).squeeze(3)
    before = risk.cumsum(-1)[..., 1:3].transpose(0, 1, 3, 2)
    keep = (1 - before).clip(0.01, 1)
    if key == "partial":
        keep = np.sqrt(keep)
    z = (p["bands"] * keep[..., None]).sum(2, dtype=float)
    if key == "redirect":
        z *= x.sum((2, 3), keepdims=True) / z.sum((2, 3), keepdims=True).clip(1e-22)
    return z


def scores(v, p):
    a, f, ok = v["actor"], v["fate"], v["late"]
    n = len(ok)

    def brier(x, y):
        q = x.reshape(n, 10, -1)
        ix = np.where(ok, y, q.shape[2])
        mass = 1 - q.sum(-1)
        true = np.take_along_axis(q, ix.clip(max=q.shape[2] - 1)[..., None], 2).squeeze(-1)
        return 1 + np.einsum("ijk,ijk->ij", q, q) + mass**2 - 2 * np.where(ok, true, mass)

    def norm(x):
        return x / x.sum(-1, keepdims=True).clip(1e-18)

    actor = p.sum(-1)
    player = actor.reshape(n, 10, 2, 5)
    fate = p.sum(-2)
    return dict(
        full=brier(p, a * 6 + f),
        named=brier(actor, a),
        opp=brier(player.sum(-2), a % 5),
        gives=brier(player.sum(-1), a // 5),
        fate=brier(fate, f),
        secure=(fate[:, :, 0] - (ok & (f == 0))) ** 2,
        trade=(fate[:, :, 2:4].sum(-1) - (ok & ((f == 2) | (f == 3)))) ** 2,
        contact=(actor.sum(-1) - ok) ** 2,
        loss=(fate[:, :, 1] - (ok & (f == 1))) ** 2,
        given=brier(norm(p.reshape(n, 10, -1)), a * 6 + f),
        fate_given=brier(norm(fate), f),
        who_given=brier(norm(player.sum(-2)), a % 5),
        side_given=brier(norm(player.sum(-1)), a // 5),
    )


def main():
    d = development()[0]
    t, b, v = load()
    r = t["r"]
    n = len(r)
    allidx = np.arange(n)
    start = first(r, t["clock"], -allidx)
    masks = {}
    for name, mask in [("outside", outside(t)), ("all", t["live"])]:
        for scope, idx in (("all", allidx), ("first", start)):
            for given in (True, False):
                keep = mask & v["late"] if given else mask
                i = idx[keep[idx].any(1)]
                w = keep[i] / keep[i].sum(1, keepdims=True)
                masks[scope, name, given] = i, w, bootstrap(d, r[i])
    rows = []
    for s in (*SPLITS, "clean"):
        p = read(t, s, "chain")
        a = scores(v, p["late"])
        controls = ("opponent", "separate", "xylia", "prior", "partial", "redirect")
        for key in MAIN[1:] + controls + (TEST if s == "strict" else ()) + PAIR + (EXTRA if s == "strict" else ()):
            alt = modify(t, s, p, key) if key in controls else read(t, s, key)["late"]
            assert np.isfinite(alt).all() and alt.min() >= 0 and alt.sum((-1, -2)).max() <= 1.000002
            q = scores(v, alt)
            for (scope, group, given), (i, w, stat) in masks.items():
                for task, val in a.items():
                    if task.endswith("given") != given:
                        continue
                    if (scope == "first" or group == "all") and task not in (
                        "full",
                        "named",
                        "fate",
                        "contact",
                        "given",
                        "secure",
                        "trade",
                    ):
                        continue
                    if group == "all" and scope == "first":
                        continue
                    score = (val[i] * w).sum(1)
                    base = (q[task][i] * w).sum(1)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            group=group,
                            ref=key,
                            task=task,
                            n=len(i),
                            actors=int((w > 0).sum()),
                            score=score.mean(),
                            base=base.mean(),
                            **stat(base - score),
                        )
                    )
                    if group == "outside" and scope == "all" and task == "full":
                        print(s, key, score.mean(), base.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "camelliascore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
