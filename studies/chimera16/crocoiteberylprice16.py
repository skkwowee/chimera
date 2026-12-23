"""Propagate projected engagement forecasts to roster and round."""

import numpy as np
import pandas as pd
from crocoiteberylfollow16 import FILE as TRACK
from crocoiteberylfollow16 import NET
from crocoiteberylfollow16 import candidates as paths
from crocoiteopalpeek16 import FILE, development, sample
from crocoitepinchedges16 import edges


def legalize(raw, live):
    p, w = edges()
    count = live.reshape(-1, 2, 5).sum(2)
    reply = count[:, w // 5] > 1
    helper = count[:, p // 5] > 1
    allowed = np.stack([np.ones_like(reply), reply, reply, reply & helper, reply, reply & helper], 2)
    out = raw.copy()
    q = out[:, 52:].reshape(-1, 50, 6)
    q[:, :, 0] += (q * (~allowed)).sum(2)
    q *= allowed
    np.testing.assert_allclose(q.sum(2), raw[:, 52:].reshape(-1, 50, 6).sum(2), atol=1e-7)
    return out


from crocoitegarnetassign16 import BITS, FREQ, assign, fuse
from crocoiteopalvalue16 import LAW, MASK, OUT, TABLE, price, project, score, units
from crocoitepinchscore16 import truth


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(TRACK) as track,
        np.load(NET) as old,
        np.load(MASK) as b,
        np.load(TABLE) as bank,
        np.load(LAW) as model,
    ):
        s = f["s"]
        v = f
        np.testing.assert_array_equal(s, old["s"])
        ix = np.searchsorted(bank["s"], s)
        for other in (v["s"], track["s"], b["s"], bank["s"][ix], model["s"]):
            np.testing.assert_array_equal(s, other)
        y = truth(f)
        win = bank["y"][ix]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        seen = z["view"][s, 7].any((1, 2))
        plan = units(dict(r=ids), r, dict(all=s >= 0, clear=seen, hidden=~seen))
        live = b["live"]
        actual = b["y"][:, :, 0]
        hit = (actual @ 2 ** np.arange(10)).astype(int)
        invalid = live.sum(1)[:, None] == BITS.sum(1)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            q = paths(track, f, old, split)
            candidates = {k: q[k] for k in ("opal", "field", "hybrid", "mix", "shared")}
            candidates["legal"] = legalize(q["hybrid"], live)
            candidates["base"] = legalize(q["opal"], live)
            law = model[key + "fresh"].astype(float)
            law[invalid] = 0
            law /= law.sum(1, keepdims=True)
            costs = {}
            for name, edge in candidates.items():
                p = project(edge, v["feed"])
                illegal = bank["illegal"][ix]
                prob = price(bank[split][ix], p["path"], illegal)
                roster = assign(fuse(law, p["path"], v["feed"], illegal), edge, live, "single")
                risk = roster @ BITS
                joint = roster[np.arange(len(s)), hit]
                costs[name] = np.c_[
                    ((p["edge"] - y["edge"]) ** 2).sum(1),
                    (p["fast"] - y["fast"]) ** 2,
                    (p["trade"] - y["trade"]) ** 2,
                    ((p["path"] - y["path"]) ** 2).sum(1),
                    1 - 2 * joint + (roster**2).sum(1),
                    ((roster @ FREQ - FREQ[hit]) ** 2).sum(1),
                    ((risk - actual) ** 2).sum(1) / live.sum(1),
                    (prob - win) ** 2,
                    -np.log(np.where(win, prob, 1 - prob).clip(1e-8)),
                ]
            for ref in ("hybrid", "legal"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "pool",
                    costs,
                    ["edge", "fast", "trade", "path", "exact", "counts", "player", "win", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteberylprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
