"""Price each live player's loss with their pre-read resources. Integrate independent slot risks exactly."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftslot16 import ledger, markers, rotate
from crocoiteeuclaseembersequence16 import OUT, drift, load_data, losses, m, score, shift, units
from crocoiteeuclasefoampath16 import SPLITS, V, ember, load, store


def integrate(logits, risks):
    bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    out = {k: np.empty(len(v)) for k, v in risks.items()}
    for start in range(0, len(logits), 256):
        ix = slice(start, start + 256)
        values = m.expit(logits[ix, :1] + logits[ix, 1:] @ bits.T)
        for name, v in risks.items():
            law = np.ones((len(values), 1))
            for p in v[ix].T:
                a = law * p[:, None]
                law = np.hstack([law - a, a])
            np.testing.assert_allclose(law.sum(1), 1)
            out[name][ix] = (values * law).sum(1)
    return out


def price(b, s, split, keep, y, x):
    out = np.zeros((len(y), 11))
    z = np.einsum("ijk,ij->ik", x, y)
    k = z.shape[1]
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        train = tr & keep
        state, st = m.transform(s, train)
        w = m.logistic(np.c_[state, 4 * z[train]], b["win"][train], penalty=120)
        out[te, 0] = st(s[te]) @ w[:-k]
        out[te, 1:] = 4 * (x[te] @ w[-k:])
    return out


def main():
    b, z, d, _ = load()
    f, designs = load_data()
    s = designs["flags"][0]
    keep = f["keep"]
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    groups = units(dict(r=ids), r, dict(all=keep))
    with np.load(drift("clock")) as c:
        i, j, x, _ = markers(b, z, dict(c), 192, ledger(b, z))
    live = np.zeros((len(r), 10), bool)
    live[i, j] = True
    perm = rotate(live)

    def slots(q):
        a = np.zeros_like(live, float)
        a[i, j] = q
        return a

    sign = np.where(np.arange(10) < 5, -1, 1) * live
    resources = np.dstack([sign, sign * slots(x[:, 3] - 0.5), sign * slots(x[:, 4] - 0.5), sign * slots(x[:, 5] - 0.5)])
    rows = []
    with (
        np.load(store("path")) as net,
        np.load(ember("volume")) as vol,
        np.load(drift("slot")) as bank,
        np.load(drift("ablate")) as anchor,
    ):
        y = slots(bank["192_y"][:, 2])
        np.testing.assert_array_equal(i, bank["192_row"])
        np.testing.assert_array_equal(j, bank["192_slot"])
        for split in SPLITS:
            key = split + "_joint_"
            total = slots(vol["192_" + split + "_total"][:, 2])
            pair = (net[key + "first"] + net[key + "second"]) @ np.eye(10)[V]
            risks = {
                "total": total,
                "pair": pair,
                "half": 0.5 * (pair + total),
                "ridge": slots(bank["192_" + split + "_response"][:, 2]),
            }
            risks.update(
                {
                    k + "Rot": p[np.arange(len(r))[:, None], perm]
                    for k, p in list(risks.items())
                    if k in ("total", "pair")
                }
            )
            for name in ("total", "pair"):
                np.testing.assert_allclose(
                    risks[name].reshape(-1, 2, 5).sum(2), risks[name + "Rot"].reshape(-1, 2, 5).sum(2)
                )
            base = anchor["192_" + split + "_flags"]
            vals = {}
            for kind, features in (("count", resources[:, :, :1]), ("gear", resources)):
                table = price(b, s, split, keep, y, features)
                predictions = integrate(table, risks)
                if kind == "count":
                    ref = predictions["ridge"]
                for name, p in predictions.items():
                    q = shift(base, p, ref, 1)
                    vals[kind + name] = np.c_[losses(b["win"], p), losses(b["win"], q)]
            for refname in ("countridge", "counttotal", "geartotal", "gearpair"):
                score(rows, d, groups, split, "winner", vals, ["raw", "rawlog", "win", "log"], refname)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
