"""Compare batched GPU regression with independent CPU Newton fits.
Verify one high-coverage fold of each split and both main designs."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitejasperprice16 import FILE, PRIOR, ROUTE, development, fields, g, inputs, sample
from crocoitepinchvalue16 import m


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PRIOR) as bank:
        s = f["s"]
        delta, term = fields(f)
        y = f["y"][:, 4]
        plant = f["y"][:, 3].astype(bool)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            k = te[:, s].sum(1).argmax()
            i = np.flatnonzero(tr[k, s])
            j = np.flatnonzero(te[k, s])
            assert not np.intersect1d(z["r"][s[i]], z["r"][s[j]]).size
            for mode in ("base", "race"):
                state = np.c_[f["state"], inputs(z, f, mode)]
                x, transform = m.transform(state, i)
                xt = transform(state[j])
                obs = np.c_[x, delta[i, f["path"][i]]]
                design = np.concatenate([np.broadcast_to(xt[:, None], (len(j), 8, xt.shape[1])), delta[j]], 2)
                weights = bank[split][j]
                terminal = term[j]

                def price(v, weights=weights, terminal=terminal):
                    return (weights * np.where(terminal < 0, v, terminal)).sum(1)

                direct = m.expit(xt @ m.logistic(x, y[i], penalty=120))
                path = price(m.expit(design @ m.logistic(obs, y[i], penalty=120)))
                p = m.expit(design @ m.logistic(obs, plant[i], penalty=120))
                pre, post = [
                    m.expit(design @ m.logistic(obs[mask], y[i][mask], penalty=120)) for mask in (~plant[i], plant[i])
                ]
                joint = price(pre * (1 - p) + post * p)
                for suffix, value in (
                    ("direct", direct),
                    ("", path),
                    ("joint", joint),
                    ("plant", (p * weights * (terminal < 0)).sum(1)),
                ):
                    diff = np.abs(value - a[split + "_" + mode + suffix][j])
                    print(split, mode, suffix, diff.max(), flush=True)
                    assert diff.max() < 0.0003
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            endpoint=suffix or "path",
                            n=len(j),
                            mean=diff.mean(),
                            maximum=diff.max(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitejasperverify.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
