"""Exact kill-tick roster, shared directed features and fold indices.
Future gun events are labels only. Inactive pairs have zero input."""

import numpy as np
from crocoitecontestvalue16 import m
from crocoiteeuclaseflankprice16 import context, g
from crocoiteeuclaseflankten16 import DATA, ROOT, development, expand, labels, make, sample
from crocoiteeuclaseflankten16 import FILE as TEN

FILE = ROOT / "crocoiteeuclasegarnetdata-local.npz"
SIDE = np.where(np.arange(10) < 5, -1.0, 1.0)


def main():
    z = sample()
    d = development()[0]
    with np.load(DATA) as f:
        b = dict(f)
    s = b["s"]
    r, q, focus = expand(z, b)
    p = r["p"]
    y, lag, give, take = labels(z, r["s"], p, r["v"], r["live"])
    np.testing.assert_array_equal(y, r["y"])
    team = make(r)
    flag = np.stack([np.broadcast_to(focus[:, None], r["live"].shape), r["v"] == b["p"][q, None]], 2)

    def pack(a):
        out = np.zeros((len(s), 10, *a.shape[1:]), dtype=a.dtype)
        out[q, p] = a
        return out

    x = np.dstack([team["cue"], flag]).astype("f")
    x[~r["live"]] = 0
    with np.load(TEN) as f:
        for k, v in dict(q=q, p=p, focus=focus, y=y.any(1)).items():
            np.testing.assert_array_equal(f[k], v)
    alive = pack(q >= 0)
    assert (alive == pack(r["live"]).any(2)).all()
    state, _, _ = context(z, d, 0, s)
    win = b["win"]
    out = dict(
        s=s,
        q=q,
        p=p,
        x=pack(x),
        mask=pack(r["live"]),
        alive=alive,
        y=pack(y),
        lag=pack(lag),
        give=pack(give),
        take=pack(take),
        state=state,
        win=win,
        killer=b["p"],
    )
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        tr, te = tr[:, s], te[:, s]
        assert (te.sum(0) == 1).all() and not (tr & te).any()
        # Generate each offset for all rows with that fold's training data only.
        offset = []
        for train in tr:
            xx, st = m.transform(state, train)
            offset.append(st(state) @ m.logistic(xx, win[train], penalty=120))
        out.update({split + "_tr": tr, split + "_te": te, split + "_offset": np.stack(offset)})
    print(out["x"].shape, alive.sum(), y.sum(), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
