"""Price changes in two-second survival from the same gunfire onset.
First observed shot per five-second bin while ten alive. Evaluate
after 32 ticks only if round still preplant and both sides alive."""

import numpy as np
import pandas as pd
from crocoitebuysite16 import approach
from crocoiteflashvalue16 import predict, score, units
from crocoiteonairten16 import FILE, board, degrees, development, g, m, sample


def design(d, z, s, h, a, live, rays):
    side = np.where(np.arange(10) < 5, 1.0, -1.0)
    t = (z["t"][s] + h - z["start"][s]) / 6400
    lane = approach(d, dict(x=np.repeat(a[:, None], 2, axis=1), r=z["r"][s], live=live))[:, :, :, 0]
    view = rays[:, :, :, 0]
    aim = view * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
    parts = [t, t * t, h / 64, side[z["i"][s]]]
    for value in (
        live,
        a[:, :, 5] / 100,
        a[:, :, 6] / 100,
        a[:, :, 7] / 4500,
        a[:, :, 14] > 0,
        aim.max(1),
        aim.max(2),
        view.any(1),
        view.any(2),
    ):
        v = value * live
        parts.extend([v[:, :5].sum(1), v[:, 5:].sum(1)])
    for section in (slice(0, 5), slice(5, 10)):
        v = lane[:, section] * live[:, section, None]
        parts.extend([v.max(1), v.sum(1), v.sum(1) * t[:, None]])
    return np.column_stack(parts)


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    x = design(d, z, s, h, a, live, rays)
    rr, r = np.unique(z["r"][s], return_inverse=True)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    start = np.searchsorted(s, s)
    assert (h[start] == 0).all()
    idx = np.flatnonzero(h == 32)
    first = np.zeros(len(s), bool)
    first[idx[np.unique(r[idx], return_index=True)[1]]] = True
    later = h == 32
    plan = units(dict(r=rr), r, dict(all=later, first=first, intact=later & live.all(1), loss=later & ~live.all(1)))
    rows = []
    with np.load(FILE) as f:
        for key, v in dict(s=s, h=h).items():
            np.testing.assert_array_equal(f[key], v)
        q, u = f["q"], f["u"]
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def fill(v):
            p = np.ones_like(live, dtype=float)
            p[q, u] = v
            return p

        truth = fill(f["y"][:, 0])
        np.testing.assert_array_equal(truth, truth[start])
        actual = truth @ sign
        shooter = np.arange(10) == z["i"][s, None]
        same = np.arange(10) // 5 == z["i"][s, None] // 5
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            current = predict(x, y, cv)
            base = current[start]
            slope = np.zeros(len(s))
            for train, test in zip(*cv, strict=True):
                mat, _ = m.transform(x, train)
                remain = (truth * live) @ sign
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * remain[train]], y[train], penalty=120)[-1]
            pred = dict(direct=current, frozen=base, half=(current + base) / 2)
            bank = {k.removeprefix(split + "_"): fill(f[k][:, 0]) for k in f.files if k.startswith(split + "_")}
            full = bank["full"]
            known = np.where(live, full[start], 1.0)
            risk = {name: (v, v[start]) for name, v in bank.items()}
            risk.update(
                known=(known, full[start]),
                source=(np.where(shooter, full, known), full[start]),
                friends=(np.where(same, full, known), full[start]),
                opponents=(np.where(~same, full, known), full[start]),
            )
            errors = {}
            for name, (v, old) in risk.items():
                diff = (v - old) @ sign
                odds = np.exp(slope * diff)
                p = base * odds / (1 - base + base * odds)
                pred["only_" + name] = p
                pred["blend_" + name] = (p + current) / 2
                err = (v - truth) ** 2
                errors[name] = np.c_[err.mean(1), (v @ sign - actual) ** 2, ((err * ~shooter).sum(1) / 9)]
            score(rows, d, plan, split, "future", errors, ["player", "margin", "others"], "full")
            for p in pred.values():
                np.testing.assert_allclose(p[start], base[start], atol=1e-8)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("direct", "blend_full"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonairprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
