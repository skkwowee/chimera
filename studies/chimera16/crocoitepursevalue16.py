"""Value predicted casualty paths by resources at risk. Fit only on
training identities. Marginalize held-out victims via within-side
risk weights. Use a plug-in expected loss for nonlinear odds."""

import numpy as np
import omphacitecue16 as m
from crocoitebondscore16 import integrate
from crocoitecostnet16 import rotate
from crocoiteglanceend16 import values
from crocoitepurserisk16 import FILE as RISK
from crocoitepursestate16 import ROOT, build, g

FILE = ROOT / "crocoitepursevalue-win-local.npz"


def resource(a, v, prob):
    live = a["live"]
    # Independent Bernoulli deaths conditioned on zero, one or two losses
    # on each side. Path logits provide counts, never actual casualties.
    odds = prob.clip(0.0001, 0.9999) / (1 - prob.clip(0.0001, 0.9999)) * live

    def side(sl, count):
        u = odds[:, sl]
        total = u.sum(1, keepdims=True)
        one = u / total
        pair = u * (total - u)
        two = pair * 2 / pair.sum(1, keepdims=True).clip(1.0e-15)
        # Baseline is the mean loadout of the living side.
        power = v[:, sl]
        avg = power.sum(1) / live[:, sl].sum(1)[:, None]
        e1 = (power * one[:, :, None]).sum(1) - avg
        e2 = (power * two[:, :, None]).sum(1) - 2 * avg
        return (count == 1)[:, :, None] * e1[:, None] + (count == 2)[:, :, None] * e2[:, None]

    return side(slice(5, 10), a["c"][:, :1] - a["c"]) - side(slice(5), a["t"][:, :1] - a["t"])


def truth(a, y):
    v = a["power"]
    live = a["live"]

    def side(sl):
        mean = v[:, sl].sum(1) / live[:, sl].sum(1)[:, None]
        return ((v[:, sl] - mean[:, None]) * y[:, sl, None]).sum(1)

    return side(slice(5, 10)) - side(slice(5))


def main():
    z, d, a, designs, preds = build()
    s = a["s"]
    t, c, path, margin, win, thin = [a[k] for k in ("t", "c", "path", "margin", "win", "thin")]
    i = np.arange(len(s))
    with np.load(RISK) as f:
        np.testing.assert_array_equal(f["s"], s)
        q, w = f["q"], f["w"]

        def expand(v):
            out = np.zeros(a["live"].shape)
            out[q, w] = v
            return out

        y = expand(f["y"][:, 0])
        assert (y[:, :5].sum(1) == t[:, 0] - t[i, path]).all()
        assert (y[:, 5:].sum(1) == c[:, 0] - c[i, path]).all()
        actual = truth(a, y)
        bank = dict(s=s, actual=actual)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            prob = preds[split + "_both"]
            clean = prob * (~a["illegal"])
            clean /= clean.sum(1, keepdims=True)
            risk = expand(f[split + "_full"][:, 0])
            resources = dict(
                full=resource(a, a["power"], risk),
                swap=resource(a, a["power"], risk[i[:, None], rotate(a["live"])]),
                base=resource(a, a["power"], expand(f[split + "_base"][:, 0])),
            )
            bank[split + "_loss"] = (resources["full"] * clean[:, :, None]).sum(1)
            val = {}
            for key in ("pressure", "both", "compact"):
                x = designs[key]
                _, table = integrate(x, win, cv, 5 + margin[i, path], 11)
                base = table[i[:, None], 5 + margin]
                cont = values(x, win, cv, path, t, c, margin, "continuation")
                cont = np.where(t <= 0, 0.0, np.where(c <= 0, 1.0, cont))
                val[key] = np.where(thin <= 2, (cont * clean).sum(1), (base * prob).sum(1))
            x = designs["both"]
            for train, test in zip(*cv, strict=True):
                for late in (False, True):
                    use = np.flatnonzero(train)
                    j = np.flatnonzero(test & ((thin <= 2) == late))
                    delta = 4 * margin[:, :, None]
                    if late:
                        use = use[(t[use, path[use]] > 0) & (c[use, path[use]] > 0)]
                        gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
                        delta = np.stack(
                            [4 * margin, 4 * (gap - gap[:, :1]), 2 * np.broadcast_to(gap[:, :1], gap.shape)], 2
                        )
                    xx, transform = m.transform(x, use)
                    xt = transform(x[j])
                    n = xx.shape[1]
                    target = delta[use, path[use]]
                    for field, idx in (("all", [0, 1, 2, 3]), ("strength", [3])):
                        beta = m.logistic(np.c_[xx, target, 4 * actual[use][:, idx]], win[use], penalty=120)
                        fixed = (xt @ beta[:n])[:, None] + delta[j] @ beta[n : n + delta.shape[2]]
                        for mode, load in resources.items():
                            v = m.expit(fixed + 4 * load[j][:, :, idx] @ beta[-len(idx) :])
                            if late:
                                v = np.where(t[j] <= 0, 0.0, np.where(c[j] <= 0, 1.0, v))
                            val.setdefault(field + mode, np.zeros_like(win))[j] = (
                                v * (clean if late else prob)[j]
                            ).sum(1)
            bank.update({split + "_" + k: v for k, v in val.items()})
            print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
