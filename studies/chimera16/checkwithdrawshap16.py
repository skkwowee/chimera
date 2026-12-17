"""Exact slot Shapley contributions and seed agreement on postplant withdrawal forecasts."""

import math

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def shap(p):
    phi = np.zeros((*p.shape[:-1], 5))
    for k in range(5):
        bit = 1 << k
        for m in range(32):
            if not m & bit:
                phi[..., k] += (p[..., m | bit] - p[..., m]) / (5 * math.comb(4, m.bit_count()))
    np.testing.assert_allclose(phi.sum(-1), p[..., 31] - p[..., 0], atol=1e-10)
    return phi


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    ix = np.flatnonzero(h[: len(dev), -1, 0, 13] > 0)
    frame = dev.iloc[ix]
    w = weights(frame)
    y = frame.win.to_numpy(float)
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"withdrawshap-{split}-local.npy")[:, ix].astype(float)
        assert p.shape == (3, len(ix), 34) and ((p >= 0) & (p <= 1)).all()
        phi = shap(p)
        mean = phi.mean(0)
        np.testing.assert_allclose(mean, shap(p.mean(0)), atol=1e-10)
        agree = (np.sign(phi) == np.sign(mean)).all(0)
        size = np.abs(mean)
        mass = w @ size.sum(1)
        assert mass > 0
        joint = w @ ((size * agree).sum(1)) / mass
        eligible = size.max(1) > 1e-6
        top = (np.abs(phi).argmax(2) == size.argmax(1)).all(0)
        same = w[eligible] @ top[eligible] / w[eligible].sum()
        np.savez(OUT / f"withdraw-attribution-{split}-local.npz", ix=ix, phi=phi)
        for seed, q in enumerate([*p, p.mean(0)]):
            full = q[:, 31]
            for k, label in [(0, "removed"), (32, "rotated"), (33, "no_equipment_cross")]:
                old = (q[:, k] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        seed=[314, 414, 514, "mean"][seed],
                        control=label,
                        reference=w @ old,
                        mean_total_absolute=mass,
                        sign_agreement_mass=joint,
                        top_agreement=same,
                        nonzero=int(eligible.sum()),
                        **score(full, y, w),
                        **interval(frame, w, old - (full - y) ** 2),
                    )
                )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.gain, out.reference - out.brier, atol=1e-12)
    print(out[out.seed == "mean"].round(7).to_string(index=False))
    out.to_csv(OUT / "withdrawshap.csv", index=False)


if __name__ == "__main__":
    main()
