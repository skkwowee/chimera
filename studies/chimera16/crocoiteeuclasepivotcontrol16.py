"""Match the direct head's training subset and penalty. Remove trade and side information."""

import numpy as np
from crocoiteeuclaseorbitnet16 import predict
from crocoiteeuclasepivotbranch16 import SPLITS, fit, north, orbit, panel, store
from crocoiteeuclasepivotvalue16 import combine
from scipy.special import expit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(store("event")) as e,
        np.load(orbit("field")) as f,
        np.load(north("net")) as net,
        np.load(store("branch")) as branch,
    ):
        state = e["state"]
        valid = keep & (state >= 0) & (state < 5)
        ix = np.flatnonzero(valid)
        y = b["win"][q]
        out = {}
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, q]
            te = b[k + "te"][:, q].argmax(0)
            w = net[k + "guard"][:, 2]
            weights = np.c_[w, 1 - w]
            event, ct, reply = branch[k + "stock"][:, :3].T
            law = combine(np.c_[event * (1 - ct), event * ct], reply[:, None])
            for name in ("role", "stock", "roster"):
                x = f[name]
                for pen in (20, 60, 120):
                    out[k + name + str(pen)] = predict(x, y, valid, tr, te, site, weights, pen)[0]
            x = f["role"]
            enc = np.array([[0, 0, 0, 0], [1, 0, -1, 0], [1, 1, 0, -1], [1, 0, 1, 0], [1, 1, 0, 1]])
            for name, col in [("event", [0]), ("side", [0, 3]), ("full", [0, 1, 2, 3])]:
                features = enc[:, col]
                train = np.c_[x[ix, site[ix] - 1], features[state[ix]]]
                w = fit(train, y[ix], tr[:, ix], 60)[te]
                offset = w[:, 0, None] + np.einsum("ijk,ik->ij", x, w[:, 1 : 1 + x.shape[2]])
                values = (
                    weights[:, :, None] * expit(offset[:, :, None] + (w[:, -len(col) :] @ features.T)[:, None])
                ).sum(1)
                out[k + name] = (values * law).sum(1)
                if name == "full":
                    np.testing.assert_allclose(values, branch[k + "role"][:, 4:])
                    # Compare to an uninformative distribution fitted within each training fold.
                    freq = tr[:, ix] @ np.eye(5)[state[ix]] / tr[:, ix].sum(1, keepdims=True)
                    out[k + "constant"] = (values * freq[te]).sum(1)
                    out[k + "noTrade"] = (
                        (values * law).sum(1)
                        + (values[:, 1] - values[:, 2]) * law[:, 2]
                        + (values[:, 3] - values[:, 4]) * law[:, 4]
                    )
            print(split)
        np.savez(store("control"), **out)


if __name__ == "__main__":
    main()
