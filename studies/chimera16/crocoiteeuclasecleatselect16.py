"""Is equalizing round contributions merely correcting the training win prior?"""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, folds, predict, read, store, wane
from scipy.special import expit, logit


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    y = b["win"][src].astype(int)
    age = n["age"] // 320
    raw = read("matched", wane)
    out = {}
    for k, tr, te in folds(b, src):
        w = balance(tr, r)

        def group(code, tr=tr, w=w):
            z = np.eye(code.max() + 1)[code]
            num = w @ z
            den = tr.astype(float) @ z
            return (num / den.clip(1))[:, code] * tr

        for name, weights in [
            ("label", group(y)),
            ("time", group(age)),
            ("both", group(2 * age + y)),
            ("man", group((count[:, 0] - count[:, 1] + 4) * 2 + y)),
        ]:
            np.testing.assert_allclose(weights.sum(1), tr.sum(1))
            out[k + name] = predict(route, y, weights, te, 100)
        old = (tr @ y) / tr.sum(1)
        new = (w @ y) / w.sum(1)
        shift = logit(new) - logit(old)
        out[k + "intercept"] = expit(logit(raw[k + "route"]) + shift[te])
        print(k, old.mean(), new.mean())
    np.savez(store("select"), **out)


if __name__ == "__main__":
    main()
