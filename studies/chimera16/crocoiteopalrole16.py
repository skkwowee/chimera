"""Reprice assigned masks using who dies. All held-out prices
integrate predicted identities over forecast loss patterns."""

import numpy as np
import omphacitecue16 as m
from crocoitebondscore16 import context
from crocoitegarnetassign16 import assign, fuse
from crocoitegarnetfocus16 import FILE as FOCUS
from crocoitegarnetjoint16 import BITS, ROOT
from crocoitegarnetjoint16 import FILE as MASK
from crocoiteopalchain16 import FILE as CHAIN
from crocoiteopalvalue16 import reweight
from crocoitepursesite16 import build, g, objective, rotate
from crocoiteripostecompare16 import FILE as STEP
from crocoiteripostecompare16 import TABLE, get, price, project

FILE = ROOT / "crocoiteopalrole-win-local.npz"


def terms(z, s, live, actual):
    x = z["x"][s, 8]
    t = live[:, :5].sum(1)
    c = live[:, 5:].sum(1)
    sign = np.where(np.arange(10) < 5, -1, 1)
    feed = np.arange(10) == z["p"][s, None]
    role = np.stack([x[:, :, 5] / 100, x[:, :, 6] / 100, x[:, :, 7] / 4500, feed], 2)

    def feats(loss):
        rt = t[:, None] - loss[:, :, :5].sum(2)
        rc = c[:, None] - loss[:, :, 5:].sum(2)
        gap = np.log((rt.clip(0) + 0.5) / (rc.clip(0) + 0.5)) - np.log((t + 0.5) / (c + 0.5))[:, None]
        margin = loss @ sign
        return np.stack(np.broadcast_arrays(4 * margin, 4 * gap, 2 * (margin == 0), 2 * (loss.sum(2) >= 2)), 2), rt, rc

    obs, ot, oc = feats(actual[:, None])
    assert not ((ot == 0) & (oc == 0)).any()
    bank, t1, c1 = feats(BITS[None])
    return obs[:, 0], bank, t1, c1, role * sign[None, :, None]


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    with (
        np.load(STEP) as f,
        np.load(TABLE) as bank,
        np.load(MASK) as b,
        np.load(CHAIN) as chain,
        np.load(FOCUS) as focus,
    ):
        v = get(f, 32)
        s = v["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        np.testing.assert_array_equal(s, b["s"])
        np.testing.assert_array_equal(s, chain["s"])
        np.testing.assert_array_equal(s, focus["s"])
        _, pressure, _ = context(z, d, 32, s)
        feed = np.c_[x["both"][ix], make("full")[ix]]
        state = np.c_[pressure, x["both"][ix, x["pressure"].shape[1] :], make("full")[ix]]
        y = a["win"][ix]
        actual = b["y"][:, :, 0]
        live = b["live"]
        obs, delta, t, c, role = terms(z, s, live, actual)
        wrong = role[np.arange(len(s))[:, None], rotate(live)]
        out = dict(s=s, y=y, first=a["init"][ix], late=a["thin"][ix] <= 2)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            law = focus[key + "fresh"].astype(float)
            path = project(v[key + "full"].astype(float), v["feed"])["path"]
            out[key + "pair"] = price(bank[split][ix], path, bank["illegal"][ix])
            bad = (t == 0) & (c == 0)
            print(split, "ambiguous", law[bad].sum() / len(y), flush=True)
            law[bad] = 0
            law /= law.sum(1, keepdims=True)
            edge = v[key + "full"].astype(float)
            garnet = fuse(law, path, v["feed"], bank["illegal"][ix])
            assigned = assign(garnet, edge, live, "single")
            corrected = assign(reweight(law, chain[key + "fresh"]), edge, live, "single")
            for mode in ("feed", "role", "wrong", "refresh"):
                table = np.zeros_like(law)
                features = state if mode == "refresh" else feed
                extra = wrong if mode == "wrong" else role
                extra = extra * (mode != "feed") * 2
                added = (extra * actual[:, :, None]).sum(1)
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    i = np.flatnonzero(train)
                    j = np.flatnonzero(test)
                    xx, st = m.transform(features, i)
                    xt = st(features[j])
                    beta = m.logistic(np.c_[xx, obs[i], added[i]], y[i], penalty=120)
                    logits = (xt @ beta[:-8])[:, None] + delta[j] @ beta[-8:-4] + (extra[j] @ beta[-4:]) @ BITS.T
                    table[j] = np.where((t[j] > 0) & (c[j] > 0), m.expit(logits), (c[j] == 0).astype(float))
                    if mode == "feed":
                        name = key + "direct"
                        if name not in out:
                            out[name] = np.zeros(len(y))
                        out[name][j] = m.expit(xt @ m.logistic(xx, y[i], penalty=120))
                out[key + mode] = (table * assigned).sum(1)
                out[key + mode + "chain"] = (table * corrected).sum(1)
                out[key + mode + "base"] = (table * garnet).sum(1)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
